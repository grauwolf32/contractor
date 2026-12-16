"""Real rootless command gate using the preinstalled, digest-pinned image."""

from __future__ import annotations

import asyncio
import os
import time
import uuid
import zipfile
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta

import pytest
from test_projectfs_local_direct import workspace

from contractor_runtime.sandbox.contracts import (
    PODMAN_NETWORK_PROFILE,
    PODMAN_PROFILE,
    ExecutionRequest,
    SandboxErrorCode,
)
from contractor_runtime.sandbox.podman.lifecycle import PodmanLifecycle
from contractor_runtime.sandbox.podman.settings import PodmanSettings

pytestmark = pytest.mark.skipif(
    os.environ.get("CONTRACTOR_RUN_PODMAN_SUPERVISOR_GATE") != "1",
    reason="explicit real-rootless command execution gate",
)


def deadline():
    return datetime.now(UTC) + timedelta(seconds=30)


@asynccontextmanager
async def allocation(tmp_path, *, sandbox_profile=PODMAN_PROFILE, **limits):
    image = os.environ.get("CONTRACTOR_TEST_PODMAN_IMAGE")
    assert image, "preinstalled digest-pinned image required"
    policy = PodmanSettings(
        enabled=True,
        network_enabled=sandbox_profile == PODMAN_NETWORK_PROFILE,
        image=image,
        owner="exec-gate-" + uuid.uuid4().hex,
        **limits,
    )
    lifecycle = PodmanLifecycle(policy)
    lifecycle.bind_health(lambda: time.monotonic() + 60, lambda: None)
    async with workspace(tmp_path) as (session, root):
        try:
            await lifecycle.recover(deadline=time.monotonic() + 30)
            if sandbox_profile == PODMAN_NETWORK_PROFILE:
                probe_result = await lifecycle.probe(root, deadline=time.monotonic() + 60)
                assert lifecycle.network_probe_available, (
                    probe_result,
                    lifecycle._network_probe_result,
                )
            handle = lifecycle.allocate("command-gate", session, sandbox_profile=sandbox_profile)
            await handle.prepare(deadline=deadline())
            yield handle, session, root
        finally:
            if lifecycle._entries:
                await next(iter(lifecycle._entries.values())).remove(deadline=deadline())
            await lifecycle.close(deadline=time.monotonic() + 30)


def test_real_exec_uid_shell_cwd_utf8_large_command_and_disk_authority(tmp_path):
    async def scenario():
        async with allocation(tmp_path) as (handle, session, root):
            command = (
                "printf '%s' '; $(literal)' > generated.txt; "
                "id -u; printf '\\377'; printf error >&2; exit 7"
            )
            result = await handle.executor.execute(
                ExecutionRequest(command, "src"), deadline=deadline()
            )
            assert result.exit_code == 7, result.observation()
            assert result.stdout == f"{os.getuid()}\n\ufffd" and result.stderr == "error"
            assert await session.read_text("src/generated.txt") == "; $(literal)"
            await session.write_text("src/generated.txt", "host edit")
            result = await handle.executor.execute(
                ExecutionRequest("cat src/generated.txt; #" + "x" * 65000), deadline=deadline()
            )
            assert result.exit_code == 0 and result.stdout == "host edit"
            assert root.exists()

    asyncio.run(scenario())


def _write_fixture_wheel(root):
    """A local pure Python distribution with a console script and no dependencies."""
    meta = "contractor_fixture-1.0.dist-info"
    with zipfile.ZipFile(root / "contractor_fixture-1.0-py3-none-any.whl", "w") as wheel:
        wheel.writestr("contractor_fixture.py", "def main(): print('fixture-ready')\n")
        wheel.writestr(
            f"{meta}/METADATA", "Metadata-Version: 2.1\nName: contractor-fixture\nVersion: 1.0\n"
        )
        wheel.writestr(
            f"{meta}/WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
        )
        wheel.writestr(
            f"{meta}/entry_points.txt", "[console_scripts]\nfixture-cli = contractor_fixture:main\n"
        )
        wheel.writestr(
            f"{meta}/RECORD",
            "".join(f"{name},,\n" for name in [*wheel.namelist(), f"{meta}/RECORD"]),
        )


def test_real_offline_user_install_survives_commands_but_not_release(tmp_path):
    async def scenario():
        async with allocation(tmp_path / "first") as (handle, session, root):
            assert not handle.executor.networked
            _write_fixture_wheel(root)
            before = await session.snapshot()
            missing = await handle.executor.execute(
                ExecutionRequest("python3 -m pip install --user contractor-missing-fixture==0"),
                deadline=deadline(),
            )
            assert missing.exit_code == 1 and missing.error_code is None, missing.observation()
            install = await handle.executor.execute(
                ExecutionRequest(
                    'test "$PIP_NO_INDEX" = 1 && test "$PIP_FIND_LINKS" = /opt/contractor/wheels '
                    "&& python3 -m pip install --user ./contractor_fixture-1.0-py3-none-any.whl"
                ),
                deadline=deadline(),
            )
            assert install.exit_code == 0, install.observation()
            run = await handle.executor.execute(
                ExecutionRequest(
                    "command -v fixture-cli && fixture-cli && "
                    "python3 -c 'import contractor_fixture as f; f.main()'",
                    "src",
                ),
                deadline=deadline(),
            )
            assert run.exit_code == 0, run.observation()
            assert run.stdout.splitlines() == [
                "/tmp/.local/bin/fixture-cli",
                "fixture-ready",
                "fixture-ready",
            ]
            assert (await session.snapshot()).digest == before.digest

        async with allocation(tmp_path / "second") as (handle, _, _root):
            clean = await handle.executor.execute(
                ExecutionRequest(
                    "! command -v fixture-cli && python3 -c "
                    "'import importlib.util as u; "
                    'assert u.find_spec("contractor_fixture") is None\''
                ),
                deadline=deadline(),
            )
            assert clean.exit_code == 0, clean.observation()

    asyncio.run(scenario())


def test_real_network_profile_http_and_isolated_profile_denial(tmp_path):
    import shlex

    async def scenario():
        requests = []

        async def respond(reader, writer):
            try:
                request = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 5)
                requests.append(request)
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Length: 14\r\n"
                    b"Connection: close\r\n\r\nnetwork-marker"
                )
                await writer.drain()
            finally:
                writer.close()
                await writer.wait_closed()

        server = await asyncio.start_server(respond, "0.0.0.0", 0, limit=4096)
        port = server.sockets[0].getsockname()[1]
        script = (
            "import urllib.request\n"
            # Engine deliberately omits the host /etc/hosts file. Use the
            # verified pasta host mapping directly for this local fixture.
            f"url='http://169.254.1.2:{port}/marker'\n"
            "try:\n print(urllib.request.urlopen(url,timeout=5).read().decode())\n"
            "except OSError:\n print('network-denied')\n"
        )
        try:
            for profile in [PODMAN_PROFILE, PODMAN_NETWORK_PROFILE]:
                folder = tmp_path / profile.split("@")[0]
                folder.mkdir()
                async with allocation(folder, sandbox_profile=profile) as (handle, _session, _root):
                    assert handle.executor.networked == (profile == PODMAN_NETWORK_PROFILE)
                    result = await handle.executor.execute(
                        ExecutionRequest("python3 -c " + shlex.quote(script)), deadline=deadline()
                    )
                    assert result.exit_code == 0, result.observation()
                    assert result.stdout == (
                        "network-marker\n"
                        if profile == PODMAN_NETWORK_PROFILE
                        else "network-denied\n"
                    ), result.observation()
            assert len(requests) == 1
        finally:
            server.close()
            await server.wait_closed()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "command, timeout, error",
    [
        ("while :; do printf xxxxxxxxxxxxxxxxxxxxxxxx; done", 30, SandboxErrorCode.OUTPUT_LIMIT),
        # Guardian rejects the descendant proof conservatively; EOF/stopped is
        # not a trusted explanation of why the clean check failed.
        ("sleep 30 >/dev/null 2>&1 &", 30, SandboxErrorCode.CLEANUP_FAILED),
        ("exit 125", 30, SandboxErrorCode.OUTCOME_UNKNOWN),
    ],
)
@pytest.mark.parametrize("sandbox_profile", [PODMAN_PROFILE, PODMAN_NETWORK_PROFILE])
def test_real_fatal_commands_cannot_leave_writers(
    tmp_path, command, timeout, error, sandbox_profile
):
    async def scenario():
        async with allocation(
            tmp_path, sandbox_profile=sandbox_profile, preview_bytes=64, output_max_bytes=4096
        ) as (
            handle,
            session,
            root,
        ):
            result = await handle.executor.execute(
                ExecutionRequest(command, timeout_seconds=timeout), deadline=deadline()
            )
            assert result.exit_code is None
            assert result.error_code == error, result.observation()
            assert handle.rejected and session.execution_guard.fenced
            assert not (root / "survived").exists()
            await handle.remove(deadline=deadline())
            assert handle.stopped.is_set()

    asyncio.run(scenario())


@pytest.mark.parametrize("sandbox_profile", [PODMAN_PROFILE, PODMAN_NETWORK_PROFILE])
def test_real_cancelled_command_stops_writers_in_both_profiles(tmp_path, sandbox_profile):
    async def scenario():
        async with allocation(tmp_path, sandbox_profile=sandbox_profile) as (handle, session, root):
            command = asyncio.create_task(
                handle.executor.execute(
                    ExecutionRequest("printf started > cancelling; sleep 30; touch survived"),
                    deadline=deadline(),
                )
            )
            try:
                async with asyncio.timeout(10):
                    while not (root / "cancelling").exists():
                        if command.done():
                            pytest.fail(f"command ended before cancellation: {command.result()}")
                        await asyncio.sleep(0.01)
            finally:
                command.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await command
            assert handle.rejected and session.execution_guard.fenced
            assert not (root / "survived").exists()
            await handle.remove(deadline=deadline())
            assert handle.stopped.is_set()

    asyncio.run(scenario())


@pytest.mark.parametrize("slots", [4, 8])
def test_real_allocations_share_one_owner_and_cleanup_preserves_neighbors(tmp_path, slots):
    from contextlib import AsyncExitStack

    from contractor_runtime.sandbox.contracts import SandboxContractError

    async def scenario():
        image = os.environ.get("CONTRACTOR_TEST_PODMAN_IMAGE")
        assert image
        policy = PodmanSettings(enabled=True, image=image, owner="slots-gate-" + uuid.uuid4().hex)
        lifecycle = PodmanLifecycle(policy)
        lifecycle.bind_health(lambda: time.monotonic() + 60, lambda: None)
        jobs = []
        async with AsyncExitStack() as stack:
            try:
                await lifecycle.recover(deadline=time.monotonic() + 30)
                process = lifecycle._client.process
                handles = []
                roots = []
                for index in range(slots):
                    session, root = await stack.enter_async_context(
                        workspace(tmp_path / str(index))
                    )
                    handles.append(lifecycle.allocate(f"allocation-{index}", session))
                    roots.append(root)
                await asyncio.gather(*(handle.prepare(deadline=deadline()) for handle in handles))
                for index, handle in enumerate(handles):
                    jobs.append(
                        asyncio.create_task(
                            handle.executor.execute(
                                ExecutionRequest(
                                    "printf started > started; "
                                    "while [ ! -f release ]; do sleep 0.05; done; "
                                    f"printf allocation-{index}",
                                    "",
                                ),
                                deadline=deadline(),
                            )
                        )
                    )
                async with asyncio.timeout(10):
                    while not all((root / "started").exists() for root in roots):
                        assert all(not job.done() for job in jobs)
                        await asyncio.sleep(0.02)
                assert len(lifecycle._entries) == slots and lifecycle._client.process is process
                await handles[0].remove(deadline=deadline())
                result = await asyncio.gather(jobs[0], return_exceptions=True)
                assert (
                    isinstance(result[0], SandboxContractError) or result[0].error_code is not None
                )
                assert len(lifecycle._entries) == slots - 1 and process.poll() is None
                for root in roots[1:]:
                    (root / "release").touch()
                results = await asyncio.gather(*jobs[1:])
                assert [result.stdout for result in results] == [
                    f"allocation-{i}" for i in range(1, slots)
                ]
                assert all(result.exit_code == 0 for result in results)
                stale = await handles[0].executor.execute(
                    ExecutionRequest("printf stale > stale.txt", ""), deadline=deadline()
                )
                assert stale.error_code == SandboxErrorCode.UNAVAILABLE
                assert not (roots[0] / "stale.txt").exists()
                session, root = await stack.enter_async_context(workspace(tmp_path / "replacement"))
                replacement = lifecycle.allocate("allocation-replacement", session)
                await replacement.prepare(deadline=deadline())
                result = await replacement.executor.execute(
                    ExecutionRequest("printf replacement", ""), deadline=deadline()
                )
                assert result.stdout == "replacement" and result.exit_code == 0
                assert lifecycle._client.process is process and len(lifecycle._entries) == slots
            finally:
                for root in locals().get("roots", []):
                    (root / "release").touch()
                await lifecycle.close(deadline=time.monotonic() + 30)
                await asyncio.gather(*jobs, return_exceptions=True)
        assert process.poll() == 0 and not lifecycle._entries
        inspector = __import__(
            "contractor_runtime.sandbox.podman.engine", fromlist=["PodmanEngine"]
        ).PodmanEngine(policy)
        await inspector.open(deadline=time.monotonic() + 10)
        try:
            assert await inspector.discover(deadline=time.monotonic() + 10) == ()
        finally:
            await inspector.close(deadline=time.monotonic() + 10)

    asyncio.run(scenario())


async def _interactive(handle, action, session_id="", **arguments):
    return await handle.executor.execute(
        ExecutionRequest(action=action, session_id=session_id, **arguments), deadline=deadline()
    )


async def _collect(handle, result, *, until=None):
    """Wait for output or trusted completion under an independent test deadline."""
    stdout, stderr = result.stdout, result.stderr
    async with asyncio.timeout(15):
        while result.session_id and (until is None or until not in stdout):
            result = await _interactive(handle, "read", result.session_id)
            stdout += result.stdout
            stderr += result.stderr
    return result, stdout, stderr


def test_real_python_session_preserves_state_and_returns_workspace_after_eof(tmp_path):
    async def scenario():
        async with allocation(tmp_path) as (handle, workspace, _root):
            opened = await _interactive(handle, "start", command="python3 -u -i", cwd="src")
            token = opened.session_id
            assert token and opened.status == "running", opened.observation()
            busy = await _interactive(handle, "run", command="false")
            assert busy.error_code == SandboxErrorCode.INVALID_COMMAND
            stale = await _interactive(handle, "write", "0" * 32, stdin="broken\n")
            assert stale.error_code == SandboxErrorCode.INVALID_COMMAND
            ready = await _interactive(handle, "write", token, stdin="n = 6 * 7\nprint('ready')\n")
            ready, out, _err = await _collect(handle, ready, until="ready")
            assert ready.session_id == token and out == "ready\n"
            updated = await _interactive(
                handle,
                "write",
                token,
                stdin="import sys\nprint('note', file=sys.stderr)\n"
                "print(n)\n_ = open('answer', 'w').write(str(n))\n",
            )
            updated, out, err = await _collect(handle, updated, until="42")
            assert updated.session_id == token
            ended = await _interactive(handle, "eof", token)
            ended, more, tail = await _collect(handle, ended)
            assert ended.exit_code == 0, ended.observation()
            assert out + more == "42\n" and "note" in err + tail
            assert await workspace.read_text("src/answer") == "42"
            after = await _interactive(handle, "run", command="cat src/answer")
            assert after.exit_code == 0 and after.stdout == "42"
            assert (await _interactive(handle, "read", token)).error_code == (
                SandboxErrorCode.INVALID_COMMAND
            )

    asyncio.run(scenario())


def test_real_interactive_stop_retires_container_and_release_joins_unfinished_session(tmp_path):
    async def scenario():
        async with allocation(tmp_path) as (handle, workspace, _root):
            opened = await _interactive(
                handle, "start", command="printf ready > marker; cat marker; exec sleep 120"
            )
            opened, output, _ = await _collect(handle, opened, until="ready")
            assert output == "ready" and opened.session_id
            stopped = await _interactive(handle, "stop", opened.session_id)
            assert stopped.status == "stopped" and handle.stopped.is_set(), stopped.observation()
            assert (await _interactive(handle, "run", command="true")).error_code == (
                SandboxErrorCode.INVALID_COMMAND
            )
            assert await workspace.read_text("marker") == "ready"
        async with allocation(tmp_path / "live") as (other, _, _root):
            result = await _interactive(other, "start", command="cat")
            assert result.session_id
        assert other.removed and other.stopped.is_set()

    asyncio.run(scenario())


def test_real_session_deadline_needs_no_poll_and_output_limit_survives_reads(tmp_path):
    async def scenario():
        async with allocation(tmp_path) as (handle, workspace, _root):
            opened = await _interactive(handle, "start", command="cat", timeout_seconds=6)
            assert opened.session_id and workspace.execution_guard._lock.locked()
            # No tool calls while the original command deadline expires.
            await asyncio.wait_for(asyncio.shield(handle.executor._session), timeout=20)
            result = await _interactive(handle, "read", opened.session_id)
            assert result.error_code == SandboxErrorCode.TIMEOUT, result.observation()
            assert result.sandbox_restarted and not workspace.execution_guard.fenced
            stale = await _interactive(handle, "read", opened.session_id)
            assert stale.error_code == SandboxErrorCode.INVALID_COMMAND
            assert (await _interactive(handle, "run", command="true")).exit_code == 0

        async with allocation(tmp_path / "output", preview_bytes=512, output_max_bytes=1024) as (
            handle,
            _,
            _root,
        ):
            opened = await _interactive(handle, "start", command="cat")
            token = opened.session_id
            first = await _interactive(handle, "write", token, stdin="a" * 500)
            first, out, _ = await _collect(handle, first, until="a" * 500)
            assert first.session_id and len(out) == 500
            result = await _interactive(handle, "write", token, stdin="b" * 600)
            result, _, _ = await _collect(handle, result)
            assert result.error_code == SandboxErrorCode.OUTPUT_LIMIT, result.observation()
            assert handle.stopped.is_set()

    asyncio.run(scenario())


@pytest.mark.parametrize("sandbox_profile", [PODMAN_PROFILE, PODMAN_NETWORK_PROFILE])
def test_real_timeout_replaces_sandbox_preserving_workspace(tmp_path, sandbox_profile):
    async def scenario():
        async with allocation(tmp_path, sandbox_profile=sandbox_profile) as (
            handle,
            workspace,
            root,
        ):
            old = handle.identity
            result = await handle.executor.execute(
                ExecutionRequest(
                    "printf x >> marker; touch /tmp/transient; sleep 30; touch survived",
                    timeout_seconds=4,
                ),
                deadline=deadline(),
            )
            assert result.sandbox_restarted, result.observation()
            assert result.error_code == SandboxErrorCode.TIMEOUT and result.exit_code is None
            assert handle.identity.container_id != old.container_id
            assert await workspace.read_text("marker") == "x"
            assert not handle.rejected and not handle.stopped.is_set()
            next_result = await handle.executor.execute(
                ExecutionRequest("test ! -e /tmp/transient && cat marker"), deadline=deadline()
            )
            assert next_result.exit_code == 0 and next_result.stdout == "x"
            assert not (root / "survived").exists()

    asyncio.run(scenario())
