"""Private host owner service; no public socket, mount or model RPC surface.

Runtime owns a framed stream for RPC and a seqpacket health endpoint. Health is read independently
of slow lifecycle RPCs. EOF revokes the guardian immediately, but this process
retains the engine flock until pending operations and exact removal settle.
"""

from __future__ import annotations

import asyncio
import json
import math
import socket
import struct
import sys
import time
from dataclasses import asdict
from pathlib import Path

from contractor_runtime.sandbox.contracts import (
    ExecutionRequest,
    SandboxContractError,
    SandboxErrorCode,
)
from contractor_runtime.sandbox.podman.lifecycle_backend import LifecycleBackend
from contractor_runtime.sandbox.podman.settings import PodmanSettings

MAX_PACKET = 8192
MAX_RPC_BYTES = 16 << 20


async def send_rpc(channel: socket.socket, message: dict) -> None:
    raw = json.dumps(message, allow_nan=False, separators=(",", ":")).encode("ascii")
    if len(raw) > MAX_RPC_BYTES:
        raise ValueError("owner RPC exceeds bound")
    await asyncio.get_running_loop().sock_sendall(channel, struct.pack("!I", len(raw)) + raw)


async def receive_rpc(channel: socket.socket) -> dict:
    async def exact(size):
        raw = bytearray()
        while len(raw) < size:
            chunk = await asyncio.get_running_loop().sock_recv(channel, min(65536, size - len(raw)))
            if not chunk:
                raise ValueError("owner channel unavailable")
            raw.extend(chunk)
        return raw

    size = struct.unpack("!I", await exact(4))[0]
    if not 0 < size <= MAX_RPC_BYTES:
        raise ValueError("owner RPC exceeds bound")
    message = json.loads(await exact(size))
    if not isinstance(message, dict):
        raise ValueError("invalid owner RPC")
    return message


def encode(message: dict) -> bytes:
    raw = json.dumps(message, allow_nan=False, separators=(",", ":")).encode("ascii")
    if len(raw) > MAX_PACKET:
        raise ValueError("invalid owner packet")
    return raw


async def receive(channel: socket.socket) -> dict:
    raw = await asyncio.get_running_loop().sock_recv(channel, MAX_PACKET + 1)
    if not raw or len(raw) > MAX_PACKET:
        raise ValueError("owner channel unavailable")
    message = json.loads(raw)
    if not isinstance(message, dict):
        raise ValueError("invalid owner packet")
    return message


def deadline_value(value: object) -> float:
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError("invalid owner deadline")
    return float(value)


async def serve_owner(
    control: socket.socket,
    health: socket.socket,
    backend: LifecycleBackend,
    lanes: tuple[socket.socket, ...],
) -> None:
    lost = asyncio.Event()
    in_flight: set[asyncio.Task] = set()

    async def watch_health() -> None:
        try:
            while True:
                message = await receive(health)
                if set(message) == {"lease"}:
                    value = message["lease"]
                    backend.pulse(None if value is None else deadline_value(value))
                elif set(message) == {"reject"} and isinstance(message["reject"], str):
                    backend.reject(message["reject"])
                else:
                    raise ValueError("invalid health packet")
        finally:
            backend.disconnect()
            lost.set()

    async def renew() -> None:
        while not lost.is_set():
            await backend.renew()
            await asyncio.sleep(0.25)

    async def dispatch(message: dict) -> dict:
        op = message.get("op")
        fields = {"op", "deadline"}
        if op in {"prepare", "stop", "remove", "execute", "start"}:
            fields.add("allocation")
            if not isinstance(message.get("allocation"), str):
                raise ValueError("invalid allocation")
        if op == "prepare":
            fields.update({"root", "lease", "network"})
        if op in {"execute", "start"}:
            fields.update({"request", "lease"})
        if op == "start":
            fields.add("session")
        if op == "session_io":
            fields.update({"target", "request"})
        if op == "verify_image" or (op == "prepare" and "pin" in message):
            fields.add("pin")
            if not isinstance(message.get("pin"), str):
                raise ValueError("invalid image selection")
        if op in {"probe", "verify_image"}:
            if not isinstance(message.get("root"), str) or len(message["root"]) > 4096:
                raise ValueError("invalid probe root")
            fields.update({"root", "network"})
        if set(message) != fields:
            raise ValueError("invalid owner operation")
        deadline = deadline_value(message["deadline"])
        result = None
        if op == "recover":
            await backend.recover(deadline=deadline)
        elif op == "prepare":
            if not isinstance(message["root"], str):
                raise ValueError("invalid content root")
            # Cross-channel scheduling must not make the initial pulse race
            # preparation. This is still a Runtime-confirmed absolute lease.
            backend.pulse(deadline_value(message["lease"]))
            result = asdict(
                await backend.prepare(
                    message["allocation"],
                    Path(message["root"]),
                    deadline=deadline,
                    network=message["network"],
                    **({"pin": message["pin"]} if "pin" in message else {}),
                )
            )
        elif op == "stop":
            await backend.stop(message["allocation"], deadline=deadline)
        elif op == "remove":
            await backend.remove(message["allocation"], deadline=deadline)
        elif op == "session_io":
            if not isinstance(message["target"], str) or not isinstance(message["request"], dict):
                raise ValueError("invalid session request")
            request = ExecutionRequest(**message["request"])
            if time.monotonic() >= deadline:
                raise SandboxContractError(SandboxErrorCode.TIMEOUT)
            update = backend.interact(message["target"], request)
            if update is not None:
                result = asdict(update)
        elif op in {"execute", "start"}:
            if not isinstance(message["request"], dict):
                raise ValueError("invalid execution request")
            request = ExecutionRequest(**message["request"])
            if request.action != ("start" if op == "start" else "run"):
                raise SandboxContractError(SandboxErrorCode.INVALID_COMMAND)
            backend.pulse(deadline_value(message["lease"]))
            result = asdict(
                await backend.execute(
                    message["allocation"],
                    request,
                    deadline=deadline,
                    session_id=message.get("session", ""),
                )
            )
        elif op == "verify_image":
            result = await backend.verify_image(
                Path(message["root"]), message["pin"], deadline=deadline, network=message["network"]
            )
        elif op == "probe":
            result = await backend.probe(
                Path(message["root"]), deadline=deadline, network=message["network"]
            )
        elif op == "close":
            backend.disconnect()
            await asyncio.gather(
                *(task for task in tuple(in_flight) if task is not asyncio.current_task()),
                return_exceptions=True,
            )
            await backend.close(deadline=deadline)
        else:
            raise ValueError("invalid owner operation")
        return {"result": result}

    async def serve_channel(channel):
        reader = None
        try:
            while not lost.is_set() and not backend.closed:
                reader = asyncio.create_task(receive_rpc(channel))
                done, _ = await asyncio.wait({reader, loss}, return_when=asyncio.FIRST_COMPLETED)
                if loss in done:
                    break
                message = await reader
                try:
                    operation = asyncio.create_task(dispatch(message))
                    in_flight.add(operation)
                    operation.add_done_callback(in_flight.discard)
                    response = await asyncio.shield(operation)
                except SandboxContractError as error:
                    response = {"error": error.code.value}
                except Exception:
                    # An unexpected backend error invalidates this channel. Never
                    # send exception text, paths, image names or CLI diagnostics.
                    lost.set()
                    break
                await send_rpc(channel, response)
        except (OSError, ValueError):
            lost.set()
        finally:
            if reader is not None:
                reader.cancel()
                await asyncio.gather(reader, return_exceptions=True)
            lost.set()

    watcher = asyncio.create_task(watch_health(), name="podman-owner-health")
    renewer = asyncio.create_task(renew(), name="podman-owner-renew")
    loss = asyncio.create_task(lost.wait())
    workers = [asyncio.create_task(serve_channel(channel)) for channel in (control, *lanes)]
    try:
        await loss
    except (OSError, ValueError):
        pass
    finally:
        backend.disconnect()
        lost.set()
        for task in (watcher, renewer, loss, *workers):
            if task is not None:
                task.cancel()
        await asyncio.gather(
            *(task for task in (watcher, renewer, loss, *workers) if task is not None),
            return_exceptions=True,
        )
        await asyncio.gather(*tuple(in_flight), return_exceptions=True)
        control.close()
        health.close()
        for channel in lanes:
            channel.close()
        # No mutation is issued before a successful open. Otherwise keep the
        # owner alive even for an indefinitely uncertain create; a successor
        # must fail startup, never infer that bind deletion is safe from EOF.
        while backend.opened and not backend.closed:
            try:
                await backend.close(deadline=time.monotonic() + 30)
            except Exception:
                await asyncio.sleep(1)


async def _main(control_fd: int, health_fd: int, lane_fds: tuple[int, ...]) -> None:
    lanes = tuple(socket.socket(fileno=fd) for fd in lane_fds)
    for channel in lanes:
        channel.setblocking(False)
        channel.set_inheritable(False)
    control = socket.socket(fileno=control_fd)
    health = socket.socket(fileno=health_fd)
    control.setblocking(False)
    health.setblocking(False)
    control.set_inheritable(False)
    health.set_inheritable(False)
    try:
        async with asyncio.timeout(3):
            initial = await receive_rpc(control)
        if set(initial) != {"settings"} or not isinstance(initial["settings"], dict):
            raise ValueError("invalid owner configuration")
        backend = LifecycleBackend(PodmanSettings(**initial["settings"]))
        await serve_owner(control, health, backend, lanes)
    finally:
        control.close()
        health.close()


def main() -> None:
    try:
        asyncio.run(
            _main(int(sys.argv[1]), int(sys.argv[2]), tuple(int(value) for value in sys.argv[3:]))
        )
    except Exception:
        raise SystemExit(70) from None


if __name__ == "__main__":
    main()
