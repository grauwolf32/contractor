"""Runtime-side allocation handles for the private, surviving Podman owner."""

from __future__ import annotations

import asyncio
import logging
import socket
import subprocess
import sys
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from contractor_runtime.contracts.registration import MAX_ALLOCATION_SLOTS
from contractor_runtime.projectfs import DirectWorkspaceSession
from contractor_runtime.projectfs.operation_guard import WorkspaceOperationGuard
from contractor_runtime.sandbox.contracts import (
    PODMAN_NETWORK_PROFILE,
    PODMAN_PROFILE,
    SandboxContractError,
    SandboxErrorCode,
    SandboxIdentity,
)
from contractor_runtime.sandbox.podman.executor import PodmanExecutor
from contractor_runtime.sandbox.podman.io import (
    OwnedOperations,
    local_engine_environment,
    remaining,
)
from contractor_runtime.sandbox.podman.owner import encode, receive_rpc, send_rpc
from contractor_runtime.sandbox.podman.probe import PROBE_FAILURES
from contractor_runtime.sandbox.podman.settings import NETWORKED_MODE, PodmanSettings
from contractor_runtime.sandbox.podman.workroots import check_root_policy

# Popen intentionally has no asyncio transport whose close/destructor could
# kill an owner that must survive Runtime shutdown. Reap with poll, never an
# unbounded executor-thread wait that would block asyncio.run shutdown.
_OWNERS: list[subprocess.Popen] = []


class OwnerClient:
    def __init__(
        self,
        control: socket.socket,
        health: socket.socket,
        process: subprocess.Popen,
        lanes: tuple[socket.socket, ...],
    ):
        self.control = control
        self.health = health
        self.process = process
        self.operations = OwnedOperations()
        self.lanes = lanes
        self._free_lanes = list(lanes)
        self._allocation_lanes: dict[str, tuple[socket.socket, OwnedOperations]] = {}
        self.disconnected = asyncio.Event()

    @classmethod
    async def start(cls, settings: PodmanSettings) -> OwnerClient:
        control, child_control = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        health, child_health = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        pairs = [
            socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
            for _ in range(MAX_ALLOCATION_SLOTS)
        ]
        lanes, child_lanes = tuple(zip(*pairs, strict=True))
        for channel in (*lanes, *child_lanes):
            channel.setblocking(False)
        control.setblocking(False)
        health.setblocking(False)

        def spawn():
            try:
                process = subprocess.Popen(
                    [
                        sys.executable,
                        "-I",
                        "-B",
                        "-m",
                        "contractor_runtime.sandbox.podman.owner",
                        str(child_control.fileno()),
                        str(child_health.fileno()),
                        *(str(channel.fileno()) for channel in child_lanes),
                    ],
                    pass_fds=(
                        child_control.fileno(),
                        child_health.fileno(),
                        *(channel.fileno() for channel in child_lanes),
                    ),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                    env=local_engine_environment(),
                    cwd="/",
                )
                _OWNERS[:] = [item for item in _OWNERS if item.poll() is None]
                _OWNERS.append(process)
                return process
            finally:
                child_control.close()
                child_health.close()
                for channel in child_lanes:
                    channel.close()

        try:
            process = await asyncio.to_thread(spawn)
            await send_rpc(control, {"settings": asdict(settings)})
            return cls(control, health, process, lanes)
        except BaseException:
            control.close()
            health.close()
            for channel in (*lanes, *child_lanes):
                channel.close()
            raise

    def signal(self, message: dict) -> None:
        try:
            raw = encode(message)
            if self.health.send(raw) != len(raw):
                raise OSError("partial health packet")
        except (OSError, ValueError):
            self.disconnect()
            raise SandboxContractError(SandboxErrorCode.UNAVAILABLE) from None

    def disconnect(self) -> None:
        self.disconnected.set()
        self.health.close()
        self.control.close()
        for channel in self.lanes:
            channel.close()

    async def request(self, op: str, *, deadline: float, **fields):
        channel, operations = self.control, self.operations
        allocation_id = fields.get("allocation")
        if allocation_id is not None:
            lane = self._allocation_lanes.get(allocation_id)
            if lane is None:
                if not self._free_lanes:
                    raise SandboxContractError(SandboxErrorCode.UNAVAILABLE)
                lane = self._free_lanes.pop(), OwnedOperations()
                self._allocation_lanes[allocation_id] = lane
            channel, operations = lane

        async def exchange():
            await send_rpc(channel, {"op": op, "deadline": deadline, **fields})
            return await receive_rpc(channel)

        async def operation():
            if self.disconnected.is_set():
                raise SandboxContractError(SandboxErrorCode.UNAVAILABLE)
            response_task = asyncio.create_task(exchange())
            disconnected = asyncio.create_task(self.disconnected.wait())
            try:
                # Retain response ownership on caller cancellation/timeout.
                # A later cleanup cannot consume a late prepare acknowledgement.
                done, _ = await asyncio.wait(
                    {response_task, disconnected}, return_when=asyncio.FIRST_COMPLETED
                )
                if disconnected in done:
                    raise SandboxContractError(SandboxErrorCode.OUTCOME_UNKNOWN)
                response = await response_task
                if set(response) == {"error"}:
                    raise SandboxContractError(SandboxErrorCode(response["error"]))
                if set(response) != {"result"}:
                    raise ValueError("invalid owner response")
                return response["result"]
            except (ValueError, OSError) as error:
                if isinstance(error, SandboxContractError):
                    raise
                self.disconnect()
                raise SandboxContractError(SandboxErrorCode.OUTCOME_UNKNOWN) from None
            finally:
                response_task.cancel()
                disconnected.cancel()
                await asyncio.gather(response_task, disconnected, return_exceptions=True)

        result = await operations.run(operation, deadline)
        if op == "remove" and allocation_id is not None:
            self._allocation_lanes.pop(allocation_id)
            self._free_lanes.append(channel)
        return result


class PodmanLifecycle:
    def __init__(self, settings: PodmanSettings, *, start=OwnerClient.start) -> None:
        self.settings = settings
        self._start = start
        self._client: OwnerClient | None = None
        self._operations = OwnedOperations()
        self._heartbeat: asyncio.Task | None = None
        self._lease_source: Callable[[], float | None] = lambda: None
        self._failure: Callable[[], None] = lambda: None
        self._entries: dict[str, PodmanAllocation] = {}
        self._recovered = False
        self._closed = False
        self._close_confirmed = False
        self._failed = False
        self._probe_result: dict | None = None
        self._network_probe_result: dict | None = None
        self._probe_storage_root: Path | None = None

    def reject_probe(self) -> None:
        self._failed = True

    @property
    def probe_available(self) -> bool:
        return (
            not self._closed
            and not self._failed
            and self._probe_result is not None
            and self._probe_result["available"] is True
        )

    @property
    def network_probe_available(self) -> bool:
        return (
            self.probe_available
            and self.settings.network_enabled
            and self._network_probe_result is not None
            and self._network_probe_result["available"] is True
        )

    @property
    def probe_diagnostics(self) -> dict:
        if not self.probe_available:
            return {}
        return {
            "podmanImageDigest": self.settings.image.rsplit("@", 1)[-1],
            "podmanCPUs": self.settings.cpus,
            "podmanMemoryBytes": self.settings.memory_bytes,
            "podmanSwapMaxBytes": self.settings.memory_bytes,
            "podmanPids": self.settings.pids,
            "podmanTmpfsBytes": self.settings.tmpfs_bytes,
            "podmanNetwork": "none",
            "podmanNetworkProfileAvailable": self.network_probe_available,
            "podmanBindDiskQuotaEnforced": self.settings.workspace_quota,
            **(
                {"podmanWorkspaceBytes": self.settings.workspace_limit}
                if self.settings.workspace_quota
                else {}
            ),
        }

    async def probe(self, root: Path, *, deadline: float) -> dict:
        async def operation():
            if self._closed or self._failed or not self._recovered or self._entries:
                raise SandboxContractError(SandboxErrorCode.UNAVAILABLE)
            if (
                self._probe_storage_root is not None
                and self._probe_storage_root != root.parent.parent
            ):
                raise SandboxContractError(SandboxErrorCode.INCOMPATIBLE)
            self._probe_storage_root = root.parent.parent
            if self._probe_result is None:
                self._probe_result = await self._probe_mode(root, deadline, "none")
            if (
                self._probe_result["available"]
                and self.settings.network_enabled
                and self._network_probe_result is None
            ):
                self._network_probe_result = await self._probe_mode(root, deadline, NETWORKED_MODE)
            return dict(self._probe_result)

        try:
            return await self._operations.run(operation, deadline)
        except BaseException:
            # A timed-out caller cannot treat a late positive receipt as readiness.
            self._failed = True
            raise

    async def _probe_mode(self, root: Path, deadline: float, network: str) -> dict:
        if self._client is None:
            raise SandboxContractError(SandboxErrorCode.UNAVAILABLE)
        result = await self._client.request(
            "probe", root=str(root), deadline=deadline, network=network
        )
        if (
            not isinstance(result, dict)
            or set(result) != {"available", "failure"}
            or type(result["available"]) is not bool
            or (result["available"] and result["failure"] is not None)
            or (not result["available"] and result["failure"] not in PROBE_FAILURES)
        ):
            raise SandboxContractError(SandboxErrorCode.OUTCOME_UNKNOWN)
        return result

    async def verify_image(self, root: Path, pin: str, network: str, deadline: float) -> bool:
        if self._client is None or not self.probe_available:
            raise SandboxContractError(SandboxErrorCode.UNAVAILABLE)
        try:
            result = await self._client.request(
                "verify_image", root=str(root), pin=pin, network=network, deadline=deadline
            )
            if type(result.get("available")) is not bool:
                raise SandboxContractError(SandboxErrorCode.OUTCOME_UNKNOWN)
            return result["available"]
        except BaseException:
            self._failed = True
            self._failure()
            raise

    def bind_health(self, lease_source: Callable[[], float | None], failure: Callable[[], None]):
        self._lease_source = lease_source
        self._failure = failure

    def _pulse(self) -> None:
        if not (self._client is not None):
            raise RuntimeError("Expected self._client is not None")
        self._client.signal({"lease": self._lease_source()})

    async def _keep_alive(self) -> None:
        try:
            while True:
                self._pulse()
                await asyncio.sleep(0.25)
        except Exception:
            self._failed = True
            for entry in self._entries.values():
                entry.reject()
            self._failure()

    async def recover(self, *, deadline: float) -> None:
        async def operation():
            if self._closed or self._failed:
                raise SandboxContractError(SandboxErrorCode.UNAVAILABLE)
            if self._recovered:
                return
            if self._client is None:
                self._client = await self._start(self.settings)
                if self._closed:
                    self._client.disconnect()
                    raise SandboxContractError(SandboxErrorCode.UNAVAILABLE)
                self._heartbeat = asyncio.create_task(
                    self._keep_alive(), name="podman-runtime-pulse"
                )
            await self._client.request("recover", deadline=deadline)
            self._recovered = True

        await self._operations.run(operation, deadline)

    def allocate(
        self,
        allocation_id: str,
        workspace: DirectWorkspaceSession,
        *,
        sandbox_profile: str = PODMAN_PROFILE,
        pin: str | None = None,
    ) -> PodmanAllocation:
        if not self._recovered or self._closed or self._failed:
            raise SandboxContractError(SandboxErrorCode.UNAVAILABLE)
        if workspace.mode != "direct" or workspace.storage.storage != "local":
            raise SandboxContractError(SandboxErrorCode.INCOMPATIBLE)
        if sandbox_profile == PODMAN_PROFILE:
            network = "none"
        elif sandbox_profile == PODMAN_NETWORK_PROFILE and self.network_probe_available:
            network = NETWORKED_MODE
        else:
            raise SandboxContractError(SandboxErrorCode.UNAVAILABLE)
        self.settings.image_for(pin)
        root = Path(workspace.storage.root) / "run_workdir"
        entry = self._entries.get(allocation_id)
        if entry is None:
            if len(self._entries) >= MAX_ALLOCATION_SLOTS:
                raise SandboxContractError(SandboxErrorCode.UNAVAILABLE)
            entry = PodmanAllocation(
                self, allocation_id, root, workspace.execution_guard, network=network, pin=pin
            )
            self._entries[allocation_id] = entry
        elif entry.root != root or entry.network != network or entry.pin != pin:
            raise SandboxContractError(SandboxErrorCode.INCOMPATIBLE)
        return entry

    async def prepare_root(self, root: Path) -> None:
        await self.recover(deadline=time.monotonic() + self.settings.prepare_max_seconds)
        await asyncio.to_thread(check_root_policy, root, self.settings.owner)

    async def close(self, *, deadline: float) -> None:
        if self._close_confirmed:
            return
        self._closed = True
        for entry in self._entries.values():
            entry.reject()
        # A successful owner close also closes its health socket. Join pulses
        # before requesting close so that EOF cannot make a concurrent pulse
        # disconnect the control socket before its close receipt is read.
        if self._heartbeat is not None:
            self._heartbeat.cancel()
            await asyncio.gather(self._heartbeat, return_exceptions=True)
        try:

            async def operation():
                if self._client is not None:
                    await self._client.request("close", deadline=deadline)
                    while self._client.process.poll() is None:
                        remaining(deadline)
                        await asyncio.sleep(0.01)

            await self._operations.run(operation, deadline)
            entries = tuple(self._entries.values())
            for entry in entries:
                entry.removed = True
                entry.stopped.set()
            for entry in entries:
                await entry.executor.join_session(deadline)
            self._entries.clear()
            self._close_confirmed = True
        finally:
            if self._heartbeat is not None:
                self._heartbeat.cancel()
                await asyncio.gather(self._heartbeat, return_exceptions=True)
            if self._client is not None:
                self._client.disconnect()


class PodmanAllocation:
    def __init__(
        self,
        owner: PodmanLifecycle,
        allocation_id: str,
        root: Path,
        guard: WorkspaceOperationGuard,
        *,
        network: str = "none",
        pin: str | None = None,
    ):
        self.pin = pin
        self.owner = owner
        self.allocation_id = allocation_id
        self.root = root
        self.network = network
        self.identity: SandboxIdentity | None = None
        self.rejected = False
        self.removed = False
        self.stopped = asyncio.Event()
        self.failure: Callable[[SandboxErrorCode], None] = lambda code: None
        self.executor = PodmanExecutor(self, guard)

    def bind_failure(self, callback: Callable[[SandboxErrorCode], None]) -> None:
        self.failure = callback

    def reject(self) -> None:
        self.rejected = True
        if self.owner._client is not None:
            # A closed channel also irrevocably rejects work.
            with suppress(SandboxContractError):
                self.owner._client.signal({"reject": self.allocation_id})

    async def prepare(self, *, deadline: datetime) -> None:
        if self.rejected or self.removed:
            raise SandboxContractError(SandboxErrorCode.UNAVAILABLE)
        if not (self.owner._client is not None):
            raise RuntimeError("Expected self.owner._client is not None")
        bounded = min(
            _monotonic(deadline), time.monotonic() + self.owner.settings.prepare_max_seconds
        )
        try:
            self.owner._pulse()
            result = await self.owner._client.request(
                "prepare",
                allocation=self.allocation_id,
                root=str(self.root),
                network=self.network,
                **({"pin": self.pin} if self.pin else {}),
                deadline=bounded,
                lease=self.owner._lease_source() or 0.0,
            )
            identity = SandboxIdentity(**result)
            if (
                identity.allocation_id != self.allocation_id
                or identity.owner != self.owner.settings.owner
            ):
                raise SandboxContractError(SandboxErrorCode.INCOMPATIBLE)
            self.identity = identity
            logging.getLogger(__name__).info(
                "Prepared Podman environment",
                extra={
                    "allocationId": self.allocation_id,
                    "podmanNetwork": self.network,
                    "podmanImageDigest": self.owner.settings.image_for(self.pin).split("@")[1],
                },
            )
        except BaseException:
            self.reject()
            raise

    async def stop(self, *, deadline: datetime) -> None:
        self.reject()
        if not self.removed:
            if not (self.owner._client is not None):
                raise RuntimeError("Expected self.owner._client is not None")
            await self.owner._client.request(
                "stop", allocation=self.allocation_id, deadline=_monotonic(deadline)
            )
            self.stopped.set()
            await self.executor.join_session(_monotonic(deadline))

    async def remove(self, *, deadline: datetime) -> None:
        self.reject()
        if not self.removed:
            if not (self.owner._client is not None):
                raise RuntimeError("Expected self.owner._client is not None")
            await self.owner._client.request(
                "remove", allocation=self.allocation_id, deadline=_monotonic(deadline)
            )
            self.stopped.set()
            await self.executor.join_session(_monotonic(deadline))
            self.removed = True
            if self.owner._entries.get(self.allocation_id) is self:
                del self.owner._entries[self.allocation_id]


def _monotonic(deadline: datetime) -> float:
    return time.monotonic() + (deadline - datetime.now(UTC)).total_seconds()
