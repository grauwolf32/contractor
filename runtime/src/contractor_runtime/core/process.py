"""Bounded subprocess pipes with cancellation-safe process-group ownership."""

from __future__ import annotations

import asyncio
import errno
import os
import signal
import subprocess
import sys
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Protocol

from contractor_runtime.core.async_tasks import join_owned_task

_DARWIN_REAP_SECONDS = 1.0


class ProcessOutputLimitError(RuntimeError):
    def __init__(self, returncode: int | None, stdout: bytes, stderr: bytes) -> None:
        super().__init__("subprocess output limit exceeded")
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


class ProcessTimeoutError(subprocess.TimeoutExpired):
    def __init__(
        self,
        command: Sequence[str],
        timeout: float,
        returncode: int | None,
        stdout: bytes,
        stderr: bytes,
    ) -> None:
        super().__init__(command, timeout, output=stdout, stderr=stderr)
        self.returncode = returncode


class _OutputLimit(Exception):
    pass


async def _join_cleanup(task: asyncio.Task[None]) -> bool:
    """Repeated cancellation cannot detach the task which owns the child."""
    cancelled = await join_owned_task(task)
    task.result()
    return cancelled


async def _stop(process: asyncio.subprocess.Process) -> None:
    # Descendants can retain pipes after the leader exits. The complete process
    # group must stop even when the requested command has already returned.
    denied = None
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except PermissionError as error:
        # Darwin can report EPERM while the last member is exiting. Let
        # asyncio reap it, but never wait indefinitely after a denied signal.
        if sys.platform != "darwin" or error.errno != errno.EPERM:
            raise
        denied = error
    # A descendant that left the group (setsid, daemons) survives killpg and may
    # hold our pipes open indefinitely. Never wait for its EOF: close our ends,
    # which also lets wait() finish once the killed leader is reaped.
    transport = process._transport  # asyncio exposes no public pipe handle
    for fd in (0, 1, 2):
        pipe = transport.get_pipe_transport(fd)
        if pipe is not None:
            pipe.close()
    if denied is None:
        await process.wait()
        return
    try:
        async with asyncio.timeout(_DARWIN_REAP_SECONDS):
            await process.wait()
    except TimeoutError:
        raise denied from None
    # A reaped leader alone says nothing about surviving group members.
    try:
        os.killpg(process.pid, 0)
    except ProcessLookupError:
        return
    raise denied


async def _spawn(
    command: Sequence[str],
    *,
    cwd: Path | str | None,
    env: Mapping[str, str],
    stdin: int,
    output: int,
) -> asyncio.subprocess.Process:
    """Own the whole process group even when cancelled during creation."""
    spawning = asyncio.create_task(
        asyncio.create_subprocess_exec(
            *command,
            cwd=cwd,
            env=env,
            stdin=stdin,
            stdout=output,
            stderr=output,
            start_new_session=True,
        ),
        name="tool-subprocess-spawn",
    )
    try:
        return await asyncio.shield(spawning)
    except asyncio.CancelledError:

        async def finish_spawn() -> None:
            with suppress(OSError):
                await _stop(await spawning)

        await _join_cleanup(asyncio.create_task(finish_spawn(), name="tool-subprocess-cleanup"))
        raise


async def run_probe(command: Sequence[str], *, env: Mapping[str, str]) -> bool:
    """Discard all probe output. Discovery owns the deadline, we own the group."""
    process = await _spawn(
        command,
        cwd=None,
        env=env,
        stdin=asyncio.subprocess.DEVNULL,
        output=asyncio.subprocess.DEVNULL,
    )
    try:
        return await process.wait() == 0
    finally:
        cleanup = asyncio.create_task(_stop(process), name="probe-subprocess-cleanup")
        if await _join_cleanup(cleanup):
            raise asyncio.CancelledError


async def run_command(
    command: Sequence[str],
    *,
    cwd: Path | str | None = None,
    env: Mapping[str, str],
    input: bytes | None = None,
    timeout: float,
    max_output_bytes: int,
    stop_event: asyncio.Event | None = None,
) -> subprocess.CompletedProcess[bytes]:
    """Return bounded output only after the leader and its process group stop.

    An explicit stop retains received output; caller cancellation still raises.
    A descendant that detached into another session is not waited for.
    """
    stdout, stderr = bytearray(), bytearray()
    total = 0
    failure = None

    async def read(stream: asyncio.StreamReader, output: bytearray) -> None:
        nonlocal total
        while chunk := await stream.read(8192):
            remaining = max_output_bytes - total
            output.extend(chunk[:remaining])
            total += min(len(chunk), remaining)
            if len(chunk) > remaining:
                raise _OutputLimit

    process = await _spawn(
        command,
        cwd=cwd,
        env=env,
        stdin=asyncio.subprocess.PIPE if input is not None else asyncio.subprocess.DEVNULL,
        output=asyncio.subprocess.PIPE,
    )

    async def write() -> None:
        if not (process.stdin is not None and input is not None):
            raise RuntimeError("Expected process.stdin is not None and input is not None")
        try:
            process.stdin.write(input)
            await process.stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            process.stdin.close()

    if not (process.stdout is not None and process.stderr is not None):
        raise RuntimeError("Expected process.stdout is not None and process.stderr is not None")
    pipes = [
        asyncio.create_task(read(process.stdout, stdout)),
        asyncio.create_task(read(process.stderr, stderr)),
    ]
    if input is not None:
        pipes.append(asyncio.create_task(write()))

    async def collect() -> None:
        await asyncio.gather(*pipes)
        await process.wait()

    collected = asyncio.create_task(collect(), name="tool-subprocess-output")
    stopped = (
        asyncio.create_task(stop_event.wait(), name="tool-subprocess-stop")
        if stop_event is not None
        else None
    )
    try:
        async with asyncio.timeout(timeout):
            if stopped is not None:
                await asyncio.wait({collected, stopped}, return_when=asyncio.FIRST_COMPLETED)
            if stopped is not None and not collected.done():
                failure = "stopped"
            else:
                await collected
    except TimeoutError:
        failure = "timeout"
    except _OutputLimit:
        failure = "output_limit"
    finally:

        async def cleanup() -> None:
            nonlocal failure
            if stopped is not None:
                stopped.cancel()
                await asyncio.gather(stopped, return_exceptions=True)
            if failure == "stopped":
                # Closing the transports feeds EOF to their readers. Drain the
                # already received bytes under the same shared output bound;
                # never wait for a detached descendant to close its pipe.
                await _stop(process)
                outcomes = await asyncio.gather(collected, *pipes, return_exceptions=True)
                if any(isinstance(outcome, _OutputLimit) for outcome in outcomes):
                    failure = "output_limit"
            else:
                collected.cancel()
                for pipe in pipes:
                    pipe.cancel()
                await asyncio.gather(collected, *pipes, return_exceptions=True)
                await _stop(process)

        cancelled = await _join_cleanup(
            asyncio.create_task(cleanup(), name="tool-subprocess-cleanup")
        )
        if cancelled:
            raise asyncio.CancelledError
    if failure == "timeout":
        raise ProcessTimeoutError(
            command, timeout, process.returncode, bytes(stdout), bytes(stderr)
        )
    if failure == "output_limit":
        raise ProcessOutputLimitError(process.returncode, bytes(stdout), bytes(stderr))
    return subprocess.CompletedProcess(command, process.returncode, bytes(stdout), bytes(stderr))


class SubprocessLauncher(Protocol):
    async def run_async(
        self,
        command: Sequence[str],
        *,
        input: bytes | None = None,
        cwd: Path | str | None = None,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_output_bytes: int = ...,
    ) -> subprocess.CompletedProcess[bytes]: ...


async def run_tool_command(
    command: Sequence[str],
    *,
    launcher: SubprocessLauncher | None,
    cwd: Path | str | None = None,
    env: Mapping[str, str],
    input: bytes | None = None,
    timeout: float,
    max_output_bytes: int,
) -> subprocess.CompletedProcess[bytes]:
    """Run a validator CLI directly, or through the allocation's proxy launcher."""

    if launcher is None:
        return await run_command(
            command,
            cwd=cwd,
            env=env,
            input=input,
            timeout=timeout,
            max_output_bytes=max_output_bytes,
        )
    return await launcher.run_async(
        command,
        cwd=cwd,
        env=env,
        input=input,
        timeout=timeout,
        max_output_bytes=max_output_bytes,
    )
