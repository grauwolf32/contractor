"""Bounded foreground exec transport, used only by the surviving host owner.

CLI exit 125/126/127 is ambiguous and is never promoted to a program result.
All other candidate exit codes still require the independent completion gate.
No command output is interpreted as a status/guardian protocol.
"""

from __future__ import annotations

import asyncio
import codecs
import os
import time
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from contractor_runtime.sandbox.contracts import (
    MAX_STDIN_BYTES,
    ExecutionRequest,
    ExecutionResult,
    ExecutionStatus,
    SandboxContractError,
    SandboxErrorCode,
    SandboxIdentity,
)
from contractor_runtime.sandbox.podman.io import local_engine_environment, remaining
from contractor_runtime.sandbox.podman.settings import IMAGE_PATH, USER_BASE, PodmanSettings


@dataclass(frozen=True, repr=False)
class CommandCapture:
    exit_code: int | None
    stdout: bytes
    stderr: bytes
    stdout_bytes: int
    stderr_bytes: int
    error: SandboxErrorCode | None = None


class _Capture(asyncio.SubprocessProtocol):
    def __init__(self, settings: PodmanSettings):
        loop = asyncio.get_running_loop()
        self.exited = loop.create_future()
        self.finished = loop.create_future()
        self.transport = None
        self.settings = settings
        self.preview = {1: bytearray(), 2: bytearray()}
        self.count = {1: 0, 2: 0}
        self.delivered = {1: 0, 2: 0}
        self.input_bytes = 0
        self.pipes = {1, 2}
        self.error = None

    def connection_made(self, transport):
        self.transport = transport

    def pipe_data_received(self, fd, data):
        if self.error is not None:
            return
        self.count[fd] += len(data)
        take = max(0, self.settings.preview_bytes - len(self.preview[fd]))
        self.preview[fd].extend(data[:take])
        if sum(self.count.values()) > self.settings.output_max_bytes:
            self.abort(SandboxErrorCode.OUTPUT_LIMIT)

    def take_output(self, *, final: bool = True) -> tuple[bytes, bytes, int, int]:
        def take(fd: int) -> tuple[bytes, int]:
            buf = self.preview[fd]
            count = self.count[fd] - self.delivered[fd]
            end = len(buf)
            if not final and count == end:
                # A read may split a UTF-8 character. Keep the incomplete
                # suffix only when the next bytes will still be contiguous.
                _, end = codecs.utf_8_decode(buf, "replace", False)
            data = bytes(buf[:end])
            del buf[:end]
            count -= len(buf)
            self.delivered[fd] += count
            return data, count

        stdout, out_size = take(1)
        stderr, err_size = take(2)
        return stdout, stderr, out_size, err_size

    def pipe_connection_lost(self, fd, exc):
        if fd == 0:
            return
        self.pipes.discard(fd)
        if exc is not None:
            self.abort(SandboxErrorCode.OUTCOME_UNKNOWN)
        self._finish()

    def process_exited(self):
        if not self.exited.done():
            self.exited.set_result(None)
        self._finish()

    def _finish(self):
        if self.exited.done() and not self.pipes and not self.finished.done():
            self.finished.set_result(None)

    def abort(self, code):
        self.error = self.error or code
        if self.transport is not None:
            if self.transport.get_returncode() is None:
                with suppress(ProcessLookupError):
                    self.transport.kill()
            for fd in (1, 2):
                pipe = self.transport.get_pipe_transport(fd)
                if pipe is not None:
                    pipe.close()


class PodmanCommand:
    def __init__(
        self,
        settings: PodmanSettings,
        *,
        executable: Path = Path("/usr/bin/podman"),
        interactive: bool = False,
    ):
        if not executable.is_absolute():
            raise ValueError("absolute local executable required")
        self.settings = settings
        self.executable = executable
        self.interactive = _Capture(settings) if interactive else None
        self.stopping = False

    def interact(self, request: ExecutionRequest) -> ExecutionResult | None:
        """Only the owner event loop touches the pipes. Each write is queued once."""
        capture = self.interactive
        if capture is None or capture.transport is None or capture.exited.done() or capture.error:
            return None
        if request.action == "stop":
            self.stopping = True
            capture.abort(SandboxErrorCode.UNAVAILABLE)
        elif request.action in {"write", "eof"}:
            pipe = capture.transport.get_pipe_transport(0)
            data = request.stdin.encode("utf-8")
            if (
                pipe is None
                or pipe.is_closing()
                or capture.input_bytes + len(data) > MAX_STDIN_BYTES
            ):
                raise SandboxContractError(SandboxErrorCode.INVALID_COMMAND)
            if request.action == "eof":
                pipe.close()
            else:
                pipe.write(data)
                capture.input_bytes += len(data)
        elif request.action != "read":
            raise SandboxContractError(SandboxErrorCode.INVALID_COMMAND)
        if request.action != "read":
            return ExecutionResult(
                ExecutionStatus.RUNNING,
                None,
                "",
                "",
                False,
                False,
                0,
                session_id=request.session_id,
            )
        stdout, stderr, out_size, err_size = capture.take_output(final=False)
        return ExecutionResult(
            ExecutionStatus.RUNNING,
            None,
            stdout.decode("utf-8", "replace"),
            stderr.decode("utf-8", "replace"),
            out_size > len(stdout),
            err_size > len(stderr),
            0,
            stdout_bytes=out_size,
            stderr_bytes=err_size,
            session_id=request.session_id,
        )

    async def run(
        self,
        identity: SandboxIdentity,
        command: str,
        cwd: str,
        *,
        deadline: float,
        revoked: asyncio.Event | None = None,
    ) -> CommandCapture:
        """``revoked`` (lost lease, reject, Runtime EOF) aborts before ``deadline``."""
        remaining(deadline)
        capture = self.interactive or _Capture(self.settings)
        transport = None
        revocation = None
        try:
            transport, _ = await asyncio.get_running_loop().subprocess_exec(
                lambda: capture,
                str(self.executable),
                "--remote=false",
                "--log-level=error",
                "--events-backend=none",
                "exec",
                "--interactive=true" if self.interactive else "--interactive=false",
                "--tty=false",
                "--privileged=false",
                "--detach-keys=",
                f"--user={os.getuid()}:{os.getgid()}",
                # Only workloads search the allocation's writable bin, after image tools.
                f"--env=PATH={IMAGE_PATH}:{USER_BASE}/bin",
                "--env=HOME=/tmp",
                "--env=LANG=C.UTF-8",
                f"--env=PYTHONUSERBASE={USER_BASE}",
                "--env=PIP_NO_CACHE_DIR=1",
                "--env=PIP_DISABLE_PIP_VERSION_CHECK=1",
                "--workdir=/workspace" + ("/" + cwd if cwd else ""),
                identity.container_id,
                "/bin/sh",
                "-c",
                command,
                stdin=asyncio.subprocess.PIPE if self.interactive else asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=local_engine_environment(),
                cwd="/",
                start_new_session=True,
            )
            waiters: set[asyncio.Future] = {capture.finished}
            if revoked is not None:
                revocation = asyncio.ensure_future(revoked.wait())
                waiters.add(revocation)
            try:
                # asyncio.wait never cancels the futures it watches.
                await asyncio.wait(
                    waiters,
                    timeout=max(0, deadline - time.monotonic()),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if not capture.finished.done():
                    capture.abort(
                        SandboxErrorCode.UNAVAILABLE
                        if revoked is not None and revoked.is_set()
                        else SandboxErrorCode.TIMEOUT
                    )
            except asyncio.CancelledError:
                capture.abort(SandboxErrorCode.OUTCOME_UNKNOWN)
                raise
            finally:
                if revocation is not None:
                    revocation.cancel()
                # The owner process retains this task until the exact CLI is
                # reaped; this is not yet proof of container descendant cleanup.
                await asyncio.shield(capture.exited)
            code = transport.get_returncode()
            error = capture.error
            if error is None and (code is None or code < 0 or code in {125, 126, 127}):
                error = SandboxErrorCode.OUTCOME_UNKNOWN
            # Engine diagnostics are not authorized command observations.
            hide = error == SandboxErrorCode.OUTCOME_UNKNOWN
            stdout, stderr, out_size, err_size = capture.take_output()
            return CommandCapture(
                code if error is None else None,
                b"" if hide else stdout,
                b"" if hide else stderr,
                out_size,
                err_size,
                error,
            )
        except OSError:
            return CommandCapture(None, b"", b"", 0, 0, SandboxErrorCode.OUTCOME_UNKNOWN)
        finally:
            if transport is not None:
                transport.close()
