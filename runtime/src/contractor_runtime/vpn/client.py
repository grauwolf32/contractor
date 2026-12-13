"""Allocation-private lease and process ownership for the sealed Linux helper."""

from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import json
import os
import time
import uuid
from contextlib import suppress
from pathlib import Path
from urllib.parse import urlsplit

from contractor_runtime.core.async_tasks import join_owned_task
from contractor_runtime.core.target_policy import TargetDenied, system_resolver
from contractor_runtime.threads import to_thread_until_done
from contractor_runtime.vpn.owner import (
    ENV,
    MAX_CONTROL_BYTES,
    STARTUP_SECONDS,
    Config,
    VPNError,
    decode,
)

HELPER_COMMAND = ("/usr/bin/sudo", "-n", "/usr/local/libexec/contractor-http-vpn")


def arguments(command, path, token, operation):
    return (
        *command,
        "--config",
        str(path),
        "--allocation",
        token,
        "--runtime-pid",
        str(os.getpid()),
        operation,
    )


async def control(command, path, token, operation):
    """Keep a passive probe or exact close owned through caller cancellation."""
    process = None

    async def run():
        nonlocal process
        process = await asyncio.create_subprocess_exec(
            *arguments(command, path, token, operation),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            env=ENV,
            limit=MAX_CONTROL_BYTES + 1,
        )
        total, closed = 0, False
        try:
            while line := await process.stdout.readline():
                total += len(line)
                if total > MAX_CONTROL_BYTES:
                    raise VPNError
                message = decode(line)
                if message == {"state": "closed"}:
                    closed = True
                elif message not in ({"state": "unavailable"}, {"state": "cleanup_failed"}):
                    raise VPNError
            code = await process.wait()
            if code != 0 or not closed:
                raise VPNError
        finally:
            if process.returncode is None:
                process.terminate()
                await process.wait()

    task = asyncio.create_task(run(), name="vpn-" + operation)
    cancelled = await join_owned_task(task)
    task.result()
    if cancelled:
        raise asyncio.CancelledError


class VPNEgressFactory:
    def __init__(self, path: Path, *, config=None, command=HELPER_COMMAND):
        self.path = path
        self.config = config
        self.command = command

    async def probe(self):
        if self.config is None:
            self.config = await to_thread_until_done(Config.read, self.path, name="vpn-config-read")
        if self.config.uid != os.getuid():
            raise VPNError
        await control(self.command, self.path, uuid.uuid4().hex, "probe")

    def create(self, allocation_id, routes):
        if self.config is None:
            raise VPNError
        if not any(route.origin in self.config.origins for route in routes):
            return None
        token = hashlib.sha256(allocation_id.encode()).hexdigest()[:32]
        return VPNEgress(self.path, self.config, token, command=self.command)


class VPNEgress:
    def __init__(self, path, config, token, *, command=HELPER_COMMAND):
        self.path, self.config, self.token, self.command = path, config, token, command
        self.process = self.address = None
        self.failed = self.closing = self.closed = False
        self._start = self._reader = self._renewal = self._close = None
        self._ready = None
        self._confirmed_close = False
        self._authority = lambda: None
        self._on_failure = None
        self._source_check = lambda _address: None
        self._proposed = None

    def configure(self, authority, on_failure, source_check=None):
        self._authority, self._on_failure = authority, on_failure
        if source_check is not None:
            self._source_check = source_check

    def deadline(self):
        value = self._authority()
        if value is None or value <= time.monotonic():
            raise VPNError
        return min(value, time.monotonic() + 59)

    async def ready(self):
        if self.failed or self.closing:
            raise VPNError
        if self._start is None:
            self._start = asyncio.create_task(self._startup(), name="vpn-startup")
        # A request cancellation does not cancel the shared allocation startup.
        await asyncio.shield(self._start)
        if self.failed or self.address is None:
            raise VPNError

    async def _startup(self):
        loop = asyncio.get_running_loop()
        self._ready = loop.create_future()
        self._ready.add_done_callback(
            lambda future: None if future.cancelled() else future.exception()
        )
        try:
            self.deadline()
            spawn = asyncio.create_task(
                asyncio.create_subprocess_exec(
                    *arguments(self.command, self.path, self.token, "serve"),
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL,
                    env=ENV,
                    limit=MAX_CONTROL_BYTES + 1,
                )
            )
            cancelled = await join_owned_task(spawn)
            self.process = spawn.result()  # Register before another cancellable operation.
            self._reader = asyncio.create_task(self._read(), name="vpn-control-reader")
            self._renewal = asyncio.create_task(self._renew(), name="vpn-control-lease")
            if cancelled or self.closing:
                raise asyncio.CancelledError
            async with asyncio.timeout_at(min(self.deadline(), loop.time() + STARTUP_SECONDS)):
                await asyncio.shield(self._ready)
        except asyncio.CancelledError:
            raise
        except Exception:
            self.failed = True
            raise VPNError from None

    async def _send(self, value):
        if self.process is None or self.process.stdin.is_closing():
            raise VPNError
        self.process.stdin.write((json.dumps(value) + "\n").encode())
        await self.process.stdin.drain()

    async def _renew(self):
        try:
            while not self.closing and not self.failed:
                await self._send({"leaseDeadline": self.deadline()})
                await asyncio.sleep(0.5)
        except asyncio.CancelledError:
            raise
        except Exception:
            await self._fail()

    async def _fail(self):
        first = not self.failed
        self.failed = True
        if self._ready is not None and not self._ready.done():
            self._ready.set_exception(VPNError())
        if first and not self.closing and self._on_failure is not None:
            # The root fence remains until this callback proves HTTP/scanner
            # work joined. A callback failure deliberately sends no retirement.
            await self._on_failure()
            await self._send({"stop": True})

    async def _read(self):
        total = 0
        try:
            while line := await self.process.stdout.readline():
                total += len(line)
                if total > MAX_CONTROL_BYTES:
                    raise VPNError
                message = decode(line)
                if (
                    isinstance(message, dict)
                    and set(message) == {"state", "address", "interface"}
                    and message["state"] == "address"
                ):
                    address = ipaddress.IPv4Address(message["address"])
                    if self._proposed is not None or message["interface"] != "cv" + self.token[:12]:
                        raise VPNError
                    self._source_check(address)
                    self._proposed = str(address)
                    if self.closing:
                        await self._send({"stop": True})
                    else:
                        await self._send({"acceptAddress": self._proposed})
                    continue
                if (
                    isinstance(message, dict)
                    and set(message) == {"state", "address", "interface"}
                    and message["state"] == "ready"
                ):
                    address = ipaddress.IPv4Address(message["address"])
                    if (
                        str(address) != self._proposed
                        or self.address is not None
                        or message["interface"] != "cv" + self.token[:12]
                        or address.is_loopback
                        or address.is_unspecified
                    ):
                        raise VPNError
                    self.address = str(address)
                    if not self._ready.done():
                        self._ready.set_result(None)
                elif message == {"state": "closed"}:
                    self._confirmed_close = True
                elif message in ({"state": "unavailable"}, {"state": "cleanup_failed"}):
                    await self._fail()
                else:
                    raise VPNError
            if not self.closing and not self.failed:
                await self._fail()
        except asyncio.CancelledError:
            raise
        except Exception:
            await self._fail()

    def bind(self, url, address):
        parsed = urlsplit(url)
        origin = parsed.scheme + "://" + parsed.netloc
        if self.failed or self.closing or self.address is None:
            raise TargetDenied
        if (
            origin not in self.config.origins
            or address.version != 4
            or not any(address in n for n in self.config.ranges)
        ):
            raise TargetDenied
        return self.address, 0

    def resolver(self, fallback, protected):
        fallback = fallback or system_resolver

        async def resolve(host, port):
            if (host, port) not in protected and host in self.config.aliases:
                return (ipaddress.IPv4Address(self.config.aliases[host]),)
            return await fallback(host, port)

        return resolve

    async def close(self):
        self.closing = True
        if self._close is None or self._close.done():
            self._close = asyncio.create_task(self._close_owned(), name="vpn-close")
        cancelled = await join_owned_task(self._close)
        self._close.result()
        if cancelled:
            raise asyncio.CancelledError

    async def _close_owned(self):
        if self.closed:
            return
        if self._start is not None:
            if not self._start.done():
                self._start.cancel()
            await join_owned_task(self._start)
            if not self._start.cancelled():
                self._start.exception()
        if self._renewal is not None:
            self._renewal.cancel()
            await join_owned_task(self._renewal)
            if not self._renewal.cancelled():
                self._renewal.exception()
        if self.process is not None:
            if not self.process.stdin.is_closing():
                with suppress(OSError, VPNError):
                    await self._send({"stop": True})
                self.process.stdin.close()
                with suppress(OSError):
                    await self.process.stdin.wait_closed()
            if self._reader is not None:
                await join_owned_task(self._reader)
                self._reader.result()
            await self.process.wait()
            if not self._confirmed_close:
                await control(self.command, self.path, self.token, "close")
            self.closed = True
        else:
            self.closed = True
        self.address = None
        self._authority = lambda: None
        self._on_failure = None
