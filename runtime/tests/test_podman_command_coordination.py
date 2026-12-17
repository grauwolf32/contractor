from __future__ import annotations

import asyncio
import errno
import os
import time
from datetime import UTC, datetime, timedelta

import grpc
import pytest
from fakes.allocation import allocation_context
from fakes.podman_lifecycle import owner
from platform_markers import linux_podman
from test_podman_allocation import finalization, release, service_for

from contractor_runtime.projectfs.errors import WorkspaceStorageError
from contractor_runtime.sandbox.contracts import ExecutionRequest, SandboxErrorCode
from contractor_runtime.sandbox.podman.command import CommandCapture

pytestmark = linux_podman


def deadline(seconds=5):
    return datetime.now(UTC) + timedelta(seconds=seconds)


class Commands:
    def __init__(self):
        self.entered = asyncio.Event()
        self.resume = asyncio.Event()
        self.calls = []
        self.result = CommandCapture(0, b"ok", b"", 2, 0)
        self.edit = lambda: None

    async def run(self, identity, command, cwd, *, deadline, revoked=None):
        self.calls.append((identity, command, cwd, deadline))
        self.entered.set()
        await self.resume.wait()
        self.edit()
        return self.result


def test_commands_serialize_with_disk_reads_and_edits_until_completion_check(tmp_path):
    async def scenario():
        async with owner(tmp_path) as fixture:
            service, _state, spec, _events, _exits = await service_for(tmp_path, fixture)
            await service.prepare(spec)
            context = allocation_context(service)
            commands = Commands()
            fixture.backend.commands = commands
            commands.edit = lambda: (
                next(iter(fixture.backend.entries.values())).root / "src/main.py"
            ).write_text("new")
            executing = asyncio.create_task(
                context.execution.executor.execute(
                    ExecutionRequest("exact; shell syntax", "src"), deadline=deadline()
                )
            )
            await asyncio.wait_for(commands.entered.wait(), 2)
            read = asyncio.create_task(context.project_workspace.read_text("src/main.py"))
            await asyncio.sleep(0.02)
            assert not read.done()
            commands.resume.set()
            result = await executing
            assert result.exit_code == 0 and await read == "new"
            await context.project_workspace.write_text("src/main.py", "edited")
            assert (
                next(iter(fixture.backend.entries.values())).root / "src/main.py"
            ).read_text() == "edited"
            assert commands.calls[0][1:3] == ("exact; shell syntax", "src")
            assert [op for op, *_ in fixture.guardians[0].requests].count("check") >= 3
            await service.finalize(finalization(spec))
            await service.release(release(spec))

    asyncio.run(scenario())


def test_command_remains_available_after_confirmed_noop_write_failure(tmp_path, monkeypatch):
    async def scenario():
        async with owner(tmp_path) as fixture:
            service, _state, spec, _events, _exits = await service_for(tmp_path, fixture)
            await service.prepare(spec)
            context = allocation_context(service)
            project = context.project_workspace
            original = os.write

            def disk_full(descriptor, data):
                if "/.contractor-write-" in os.readlink(f"/proc/self/fd/{descriptor}"):
                    raise OSError(errno.ENOSPC, "private disk detail")
                return original(descriptor, data)

            with monkeypatch.context() as patch:
                patch.setattr(os, "write", disk_full)
                with pytest.raises(WorkspaceStorageError, match="workspace_unavailable"):
                    await project.write_text("src/main.py", "new")
            assert not project.execution_guard.fenced
            commands = Commands()
            commands.resume.set()
            fixture.backend.commands = commands
            result = await context.execution.executor.execute(
                ExecutionRequest("rm -rf build/"), deadline=deadline()
            )
            assert result.exit_code == 0 and result.error_code is None
            assert not context.execution.rejected and len(commands.calls) == 1
            await service.finalize(finalization(spec))
            await service.release(release(spec))

    asyncio.run(scenario())


def test_renewed_lease_window_does_not_cap_the_command_deadline(tmp_path):
    async def scenario():
        async with owner(tmp_path) as fixture:
            # A heartbeat-renewed lease whose remaining window is always short.
            fixture.lease_seconds = 1.0
            service, _, spec, _, _ = await service_for(tmp_path, fixture)
            await service.prepare(spec)
            context = allocation_context(service)
            commands = Commands()
            commands.resume.set()
            fixture.backend.commands = commands
            started = time.monotonic()
            result = await context.execution.executor.execute(
                ExecutionRequest("long build", timeout_seconds=120), deadline=deadline(200)
            )
            assert result.exit_code == 0 and result.error_code is None
            launch_deadline = commands.calls[0][3]
            reserve = fixture.settings.stop_grace_seconds + 1
            assert launch_deadline >= started + 120 - reserve - 1
            assert launch_deadline <= started + 120
            await service.finalize(finalization(spec))
            await service.release(release(spec))

    asyncio.run(scenario())


def test_operator_maximum_still_bounds_the_command_deadline(tmp_path):
    async def scenario():
        async with owner(tmp_path) as fixture:
            service, _, spec, _, _ = await service_for(tmp_path, fixture)
            await service.prepare(spec)
            context = allocation_context(service)
            commands = Commands()
            commands.resume.set()
            fixture.backend.commands = commands
            started = time.monotonic()
            await context.execution.executor.execute(
                ExecutionRequest("long build", timeout_seconds=3600), deadline=deadline(4000)
            )
            assert commands.calls[0][3] <= started + fixture.settings.command_max_seconds
            await service.finalize(finalization(spec))
            await service.release(release(spec))

    asyncio.run(scenario())


class RevocableCommands(Commands):
    """Mirrors PodmanCommand: revocation aborts the launch before its deadline."""

    async def run(self, identity, command, cwd, *, deadline, revoked=None):
        self.calls.append((identity, command, cwd, deadline))
        self.entered.set()
        assert revoked is not None
        await revoked.wait()
        return CommandCapture(None, b"", b"", 0, 0, SandboxErrorCode.UNAVAILABLE)


def test_lease_loss_during_command_revokes_it_promptly(tmp_path):
    async def scenario():
        async with owner(tmp_path) as fixture:
            service, _, spec, _, _ = await service_for(tmp_path, fixture)
            await service.prepare(spec)
            context = allocation_context(service)
            commands = RevocableCommands()
            fixture.backend.commands = commands
            executing = asyncio.create_task(
                context.execution.executor.execute(
                    ExecutionRequest("long build", timeout_seconds=120), deadline=deadline(200)
                )
            )
            await asyncio.wait_for(commands.entered.wait(), 2)
            started = time.monotonic()
            fixture.lease_lost = True
            result = await asyncio.wait_for(executing, 3)
            assert time.monotonic() - started < 3
            assert result.error_code == SandboxErrorCode.UNAVAILABLE
            assert fixture.guardians[0].rejected
            assert context.execution.stopped.is_set()
            assert all(not row["State"]["Running"] for row in fixture.cli.containers.values())
            await service.expire_control_lease(5)
            await service.release(release(spec))

    asyncio.run(scenario())


def test_symlink_cwd_is_nonfatal_and_launches_nothing(tmp_path):
    async def scenario():
        async with owner(tmp_path) as fixture:
            service, _, spec, _, _ = await service_for(tmp_path, fixture)
            await service.prepare(spec)
            context = allocation_context(service)
            commands = Commands()
            fixture.backend.commands = commands
            (next(iter(fixture.backend.entries.values())).root / "link").symlink_to(
                "src", target_is_directory=True
            )
            result = await context.execution.executor.execute(
                ExecutionRequest("true", "link"), deadline=deadline()
            )
            assert result.error_code == SandboxErrorCode.INVALID_CWD
            assert not context.execution.rejected and commands.calls == []
            await service.finalize(finalization(spec))
            await service.release(release(spec))

    asyncio.run(scenario())


@pytest.mark.parametrize("cancel", [False, True])
def test_waiter_timeout_or_cancel_never_releases_running_writer(tmp_path, cancel):
    async def scenario():
        async with owner(tmp_path) as fixture:
            service, _, spec, _, _ = await service_for(tmp_path, fixture)
            await service.prepare(spec)
            context = allocation_context(service)
            guard = context.project_workspace.execution_guard
            commands = Commands()
            fixture.backend.commands = commands
            executing = asyncio.create_task(
                context.execution.executor.execute(
                    ExecutionRequest("blocked"), deadline=deadline(0.15)
                )
            )
            await asyncio.wait_for(commands.entered.wait(), 2)
            if cancel:
                executing.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await executing
            else:
                result = await executing
                assert result.error_code == SandboxErrorCode.TIMEOUT
            assert guard.fenced and guard._lock.locked()
            with pytest.raises(WorkspaceStorageError):
                await context.project_workspace.read_text("src/main.py")
            assert context.resources.execution.failure is not None
            commands.resume.set()
            await service.finalize(finalization(spec))
            await service.release(release(spec))
            assert not guard._lock.locked()
            assert len(commands.calls) == 1

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "code",
    [SandboxErrorCode.OUTPUT_LIMIT, SandboxErrorCode.OUTCOME_UNKNOWN],
)
def test_failed_transport_stops_entire_container_before_return(tmp_path, code):
    async def scenario():
        async with owner(tmp_path) as fixture:
            service, _, spec, _, _ = await service_for(tmp_path, fixture)
            await service.prepare(spec)
            context = allocation_context(service)
            commands = Commands()
            commands.result = CommandCapture(None, b"partial", b"", 7, 0, code)
            commands.resume.set()
            fixture.backend.commands = commands
            result = await context.execution.executor.execute(
                ExecutionRequest("bad"), deadline=deadline()
            )
            assert result.error_code == code and result.exit_code is None
            assert context.execution.stopped.is_set()
            assert all(not row["State"]["Running"] for row in fixture.cli.containers.values())
            assert context.project_workspace.execution_guard.fenced
            await service.finalize(finalization(spec))
            await service.release(release(spec))

    asyncio.run(scenario())


def test_deadline_waiting_for_guard_launches_nothing_and_cannot_revive(tmp_path):
    async def scenario():
        async with owner(tmp_path) as fixture:
            service, _, spec, _, _ = await service_for(tmp_path, fixture)
            await service.prepare(spec)
            context = allocation_context(service)
            commands = Commands()
            fixture.backend.commands = commands
            guard = context.project_workspace.execution_guard
            entered, resume = asyncio.Event(), asyncio.Event()

            async def filesystem_operation():
                entered.set()
                await resume.wait()

            reading = asyncio.create_task(
                guard.run_async(filesystem_operation, deadline=time.monotonic() + 5)
            )
            await entered.wait()
            result = await context.execution.executor.execute(
                ExecutionRequest("never"), deadline=deadline(0.05)
            )
            assert result.error_code == SandboxErrorCode.TIMEOUT
            assert commands.calls == [] and guard._lock.locked() and guard.fenced
            resume.set()
            await reading
            await service.finalize(finalization(spec))
            await service.release(release(spec))
            assert commands.calls == []

    asyncio.run(scenario())


def test_selected_execution_changes_analysis_and_explicit_artifact_publication(tmp_path):
    import io
    import zipfile
    from dataclasses import replace

    from test_code_analysis_shallow import _tools as analysis_tools
    from test_run_artifacts_toolset import FakeArtifactClient

    from contractor_runtime.artifacts import ArtifactAPIError
    from contractor_runtime.capabilities import CapabilitySnapshot
    from contractor_runtime.contracts.settings import ToolsetRef, ToolsetSelection
    from contractor_runtime.digests import _agent_template_digest
    from contractor_runtime.toolsets.code_execution.tools import CodeExecutionToolsetFactory
    from contractor_runtime.toolsets.run_artifacts.tools import RunArtifactsToolsetFactory

    async def scenario():
        async with owner(tmp_path) as fixture:
            service, _, spec, _, _ = await service_for(tmp_path, fixture)
            client = FakeArtifactClient()
            execution = CodeExecutionToolsetFactory()
            artifacts = RunArtifactsToolsetFactory(lambda *_: client)
            service._factories = replace(
                service._factories, toolsets={execution.ref: execution, artifacts.ref: artifacts}
            )
            service._capabilities = CapabilitySnapshot.create(
                runtimes=service._factories.worker_runtimes,
                toolsets={
                    execution.ref: execution.exported_tools,
                    artifacts.ref: artifacts.exported_tools,
                },
                sandbox_profiles=service._factories.sandbox_profiles,
                workspace=service._factories.workspace_provider.capability,
            )
            spec.agent_template.toolsets = [
                ToolsetSelection(
                    ref=ToolsetRef(toolsetId="run-artifacts", version="1"),
                    tools=["write_artifact", "write_directory_artifact"],
                ),
                ToolsetSelection(
                    ref=ToolsetRef(toolsetId="code-execution", version="1"), tools=["exec_command"]
                ),
            ]
            spec.agent_template.ref.digest = _agent_template_digest(spec.agent_template)
            await service.prepare(spec)
            context = allocation_context(service)
            assert context.tools["exec_command"]._executor is context.execution.executor
            commands = Commands()
            commands.resume.set()
            commands.edit = lambda: (
                next(iter(fixture.backend.entries.values())).root / "src/main.py"
            ).write_text("def generated():\n    return 42\n")
            fixture.backend.commands = commands
            analyses, _ = await analysis_tools(context.project_workspace.reader_view(), tmp_path)
            try:
                assert (await analyses["search_def"]("generated"))["items"] == []
                assert (await context.tools["exec_command"]("generate"))["exitCode"] == 0
                found = await analyses["search_def"]("generated")
                assert [row["name"] for row in found["items"]] == ["generated"]
                assert (
                    await context.project_workspace.read_text("src/main.py")
                    == "def generated():\n    return 42\n"
                )
                written = await context.tools["write_artifact"](
                    "builder", "report", "src/main.py", "text/plain"
                )
                assert written["artifact"]["revision"]
                directory = context.tools["write_directory_artifact"]
                bundle = await directory("bundle", "src")
                assert bundle["mediaType"] == "application/zip"
                with zipfile.ZipFile(io.BytesIO(client.written_data)) as contents:
                    assert contents.read("main.py") == b"def generated():\n    return 42\n"
                # The existing client, not the sandbox, owns the write fence.
                write_artifact = context.tools["write_artifact"]
                client.write_error = ArtifactAPIError(
                    grpc.StatusCode.FAILED_PRECONDITION, "allocation_write_fenced", False
                )
                with pytest.raises(ArtifactAPIError, match="allocation_write_fenced"):
                    await write_artifact("builder", "report", "src/main.py", "text/plain")
                with pytest.raises(ArtifactAPIError, match="allocation_write_fenced"):
                    await directory("bundle", "src")
            finally:
                for tool in analyses.values():
                    await tool.close()
                await service.finalize(finalization(spec))
                await service.release(release(spec))

    asyncio.run(scenario())


def test_transport_timeout_replaces_only_the_sandbox_before_unlock(tmp_path):
    async def scenario():
        async with owner(tmp_path) as fixture:
            service, _, spec, _, _ = await service_for(tmp_path, fixture)
            await service.prepare(spec)
            context = allocation_context(service)
            handle = context.execution
            old = handle.identity
            commands = Commands()
            fixture.backend.commands = commands
            commands.resume.set()
            commands.result = CommandCapture(None, b"partial", b"", 7, 0, SandboxErrorCode.TIMEOUT)
            entered, resume = asyncio.Event(), asyncio.Event()
            attach = fixture.backend.attach

            async def waiting(identity, bound):
                entered.set()
                await resume.wait()
                return await attach(identity, bound)

            fixture.backend.attach = waiting
            running = asyncio.create_task(
                handle.executor.execute(ExecutionRequest("slow"), deadline=deadline())
            )
            await asyncio.wait_for(entered.wait(), 3)
            assert context.project_workspace.execution_guard._lock.locked()
            assert old.container_id not in fixture.cli.containers
            resume.set()
            result = await running
            assert result.observation()["sandboxRestarted"] is True
            assert result.stdout == "partial" and result.exit_code is None
            assert result.error_code == SandboxErrorCode.TIMEOUT
            assert handle.identity.container_id != old.container_id
            assert len(fixture.cli.containers) == 1 and not handle.stopped.is_set()
            assert not handle.rejected and not context.project_workspace.execution_guard.fenced
            assert context.resources.execution.failure is None
            commands.result = CommandCapture(0, b"ok", b"", 2, 0)
            assert (
                await handle.executor.execute(ExecutionRequest("next"), deadline=deadline())
            ).exit_code == 0
            assert [v[1] for v in commands.calls] == ["slow", "next"]
            await service.finalize(finalization(spec))
            await service.release(release(spec))
            assert not fixture.cli.containers

    asyncio.run(scenario())


@pytest.mark.parametrize("reason", ["remove", "attach", "revoke"])
def test_failed_timeout_replacement_stays_fenced(tmp_path, reason):
    async def scenario():
        async with owner(tmp_path) as fixture:
            service, _, spec, _, _ = await service_for(tmp_path, fixture)
            await service.prepare(spec)
            context = allocation_context(service)
            handle = context.execution
            commands = Commands()
            commands.resume.set()
            fixture.backend.commands = commands
            commands.result = CommandCapture(None, b"", b"", 0, 0, SandboxErrorCode.TIMEOUT)
            if reason == "remove":
                fixture.cli.noop_remove = True
            elif reason == "attach":
                fixture.attach_fail = True
            else:
                attach = fixture.backend.attach

                async def revoke(identity, bound):
                    fresh = await attach(identity, bound)
                    fixture.backend.reject(identity.allocation_id)
                    return fresh

                fixture.backend.attach = revoke
            result = await handle.executor.execute(ExecutionRequest("slow"), deadline=deadline())
            assert not result.sandbox_restarted and result.error_code
            assert handle.rejected and context.project_workspace.execution_guard.fenced
            assert context.resources.execution.failure is not None
            assert len(commands.calls) == 1
            fixture.cli.noop_remove = False
            await service.finalize(finalization(spec))
            await service.release(release(spec))
            assert not fixture.cli.containers

    asyncio.run(scenario())
