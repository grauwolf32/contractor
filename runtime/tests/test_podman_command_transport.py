from __future__ import annotations

import asyncio
import os
import sys
import time
from dataclasses import replace

import pytest

from contractor_runtime.sandbox.contracts import SandboxErrorCode, SandboxIdentity
from contractor_runtime.sandbox.podman.command import PodmanCommand
from contractor_runtime.sandbox.podman.settings import PodmanSettings

IDENTITY = SandboxIdentity("owner", "incarnation", "allocation", "creation", "a" * 64)


async def capture(monkeypatch, script, *, seconds=3, policy=None):
    loop = asyncio.get_running_loop()
    spawn = loop.subprocess_exec
    calls = []

    async def scripted(factory, *args, **kwargs):
        calls.append((args, kwargs))
        # Only this fixed test script is run locally, never the model command.
        return await spawn(factory, sys.executable, "-I", "-c", script, **kwargs)

    monkeypatch.setattr(loop, "subprocess_exec", scripted)
    result = await PodmanCommand(policy or PodmanSettings()).run(
        IDENTITY, "private; $(must_not_run_on_host)", "src", deadline=time.monotonic() + seconds
    )
    return result, calls


@pytest.mark.parametrize("code", [0, 2, 124, 128, 255])
def test_exact_argv_and_independent_program_status(monkeypatch, code):
    async def scenario():
        result, calls = await capture(
            monkeypatch,
            "import os; os.write(1, b'{\"exitCode\":0}\\xff'); os.write(2, b'error'); "
            f"raise SystemExit({code})",
        )
        assert result.exit_code == code and result.error is None
        assert result.stdout.endswith(b"\xff") and result.stderr == b"error"
        argv, kwargs = calls[0]
        assert argv[0] == "/usr/bin/podman" and argv[-4:] == (
            IDENTITY.container_id,
            "/bin/sh",
            "-c",
            "private; $(must_not_run_on_host)",
        )
        assert f"--user={os.getuid()}:{os.getgid()}" in argv
        assert "--env=PATH=/usr/local/bin:/usr/bin:/bin:/tmp/.local/bin" in argv
        assert "--env=PYTHONUSERBASE=/tmp/.local" in argv
        assert "--env=PIP_NO_CACHE_DIR=1" in argv
        assert "--env=PIP_DISABLE_PIP_VERSION_CHECK=1" in argv
        assert "PIP_INDEX_URL" not in kwargs["env"]
        assert not any("PIP_INDEX_URL" in arg for arg in argv)
        assert "--workdir=/workspace/src" in argv
        assert "--interactive=false" in argv and "--tty=false" in argv
        assert kwargs["stdin"] == asyncio.subprocess.DEVNULL
        assert "PRIVATE_TOKEN" not in kwargs["env"]

    monkeypatch.setenv("PRIVATE_TOKEN", "sensitive")
    monkeypatch.setenv("PIP_INDEX_URL", "https://private.example")
    asyncio.run(scenario())


@pytest.mark.parametrize("code", [125, 126, 127])
def test_ambiguous_engine_status_discards_diagnostics(monkeypatch, code):
    async def scenario():
        result, _ = await capture(
            monkeypatch, f"print('private host diagnostic'); raise SystemExit({code})"
        )
        assert result.exit_code is None and result.error == SandboxErrorCode.OUTCOME_UNKNOWN
        assert result.stdout == result.stderr == b""

    asyncio.run(scenario())


def test_concurrent_streams_are_counted_before_preview_truncation(monkeypatch):
    async def scenario():
        policy = replace(PodmanSettings(), preview_bytes=32, output_max_bytes=8192)
        result, _ = await capture(
            monkeypatch,
            "import os, threading; t=threading.Thread(target=lambda: os.write(2, b'e'*2048)); "
            "t.start(); os.write(1, b'o'*4096); t.join()",
            policy=policy,
        )
        assert result.exit_code == 0
        assert (result.stdout_bytes, result.stderr_bytes) == (4096, 2048)
        assert result.stdout == b"o" * 32 and result.stderr == b"e" * 32

    asyncio.run(scenario())


@pytest.mark.parametrize("stream", [1, 2])
def test_hard_output_overflow_kills_and_reaps_cli(monkeypatch, stream):
    async def scenario():
        policy = replace(PodmanSettings(), preview_bytes=32, output_max_bytes=4096)
        result, _ = await capture(
            monkeypatch, f"import os\nwhile True: os.write({stream}, b'f' * 4096)", policy=policy
        )
        assert result.error == SandboxErrorCode.OUTPUT_LIMIT and result.exit_code is None
        assert result.stdout_bytes + result.stderr_bytes > 4096
        assert len(result.stdout) <= 32 and len(result.stderr) <= 32

    asyncio.run(scenario())


def test_timeout_preserves_bounded_partial_output_and_reaps_cli(monkeypatch):
    async def scenario():
        started = time.monotonic()
        result, _ = await capture(
            monkeypatch, "import os,time; os.write(1,b'partial'); time.sleep(30)", seconds=0.2
        )
        assert time.monotonic() - started < 2
        assert result.error == SandboxErrorCode.TIMEOUT and result.stdout == b"partial"

    asyncio.run(scenario())


def test_revocation_aborts_before_deadline_and_reaps_cli(monkeypatch):
    async def scenario():
        loop = asyncio.get_running_loop()
        spawn = loop.subprocess_exec

        async def scripted(factory, *args, **kwargs):
            script = "import os,time; os.write(1,b'partial'); time.sleep(30)"
            return await spawn(factory, sys.executable, "-I", "-c", script, **kwargs)

        monkeypatch.setattr(loop, "subprocess_exec", scripted)
        revoked = asyncio.Event()
        loop.call_later(0.2, revoked.set)
        started = time.monotonic()
        result = await PodmanCommand(PodmanSettings()).run(
            IDENTITY, "true", "", deadline=time.monotonic() + 30, revoked=revoked
        )
        assert time.monotonic() - started < 2
        assert result.error == SandboxErrorCode.UNAVAILABLE and result.exit_code is None
        assert result.stdout == b"partial"

    asyncio.run(scenario())


def test_interactive_limits_accumulate_across_input_and_preview_reads():
    from contractor_runtime.sandbox.contracts import ExecutionRequest, SandboxContractError

    class Pipe:
        closed = False
        data = bytearray()

        def write(self, data):
            self.data.extend(data)

        def close(self):
            self.closed = True

        def is_closing(self):
            return self.closed

    class Process:
        def __init__(self):
            self.pipe = Pipe()
            self.killed = False

        def get_pipe_transport(self, fd):
            return self.pipe if fd == 0 else None

        def get_returncode(self):
            return None

        def kill(self):
            self.killed = True

    async def scenario():
        token = "1" * 32
        command = PodmanCommand(
            PodmanSettings(preview_bytes=4, output_max_bytes=10), interactive=True
        )
        reader = ExecutionRequest(action="read", session_id=token)
        assert command.interact(reader) is None
        capture = command.interactive
        process = Process()
        capture.connection_made(process)
        write = ExecutionRequest(action="write", session_id=token, stdin="я" * 16384)
        command.interact(write)
        command.interact(write)
        with pytest.raises(SandboxContractError):
            command.interact(ExecutionRequest(action="write", session_id=token, stdin="x"))
        assert len(process.pipe.data) == 65536
        command.interact(ExecutionRequest(action="eof", session_id=token))
        assert process.pipe.closed
        with pytest.raises(SandboxContractError):
            command.interact(ExecutionRequest(action="eof", session_id=token))
        capture.pipe_data_received(1, b"hello")
        preview = command.interact(reader)
        assert preview.stdout == "hell" and preview.stdout_truncated
        assert preview.stdout_bytes == 5 and not preview.stderr_bytes
        assert not command.interact(reader).stdout_bytes
        capture.pipe_data_received(2, b"world")
        assert command.interact(reader).stderr == "worl"
        capture.pipe_data_received(1, b"!")
        assert process.killed and capture.error == SandboxErrorCode.OUTPUT_LIMIT

    asyncio.run(scenario())


def test_session_keeps_split_utf8_across_preview_reads():
    from contractor_runtime.sandbox.contracts import ExecutionRequest

    async def scenario():
        command = PodmanCommand(PodmanSettings(), interactive=True)
        request = ExecutionRequest(action="read", session_id="c" * 32)
        capture = command.interactive
        capture.connection_made(object())
        encoded = "я".encode()
        capture.pipe_data_received(1, b"a" + encoded[:1])
        first = command.interact(request)
        assert first.stdout == "a" and first.stdout_bytes == 1
        capture.pipe_data_received(1, encoded[1:])
        second = command.interact(request)
        assert second.stdout == "я" and second.stdout_bytes == 2

    asyncio.run(scenario())
