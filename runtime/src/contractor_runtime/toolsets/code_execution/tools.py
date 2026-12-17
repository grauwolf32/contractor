"""Explicit, bounded container execution; no host adapter or lifecycle authority."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

from contractor_runtime.sandbox.contracts import (
    DEFAULT_COMMAND_SECONDS,
    EXECUTION_CHANNELS,
    EXECUTION_TOOLS,
    EXECUTION_TOOLSET,
    MAX_STDIN_BYTES,
    ExecutionRequest,
    SandboxContractError,
    SandboxErrorCode,
    SandboxExecutor,
    selected_executor,
)
from contractor_runtime.sandbox.podman.executor import failed
from contractor_runtime.sandbox.podman.settings import (
    OFFLINE_WHEELS,
    PODMAN_LIMIT_CEILINGS,
    USER_BASE,
    PodmanSettings,
)
from contractor_runtime.toolsets.common.resources import ToolResources


class CodeExecutionToolsetFactory:
    ref = EXECUTION_TOOLSET
    exported_tools = EXECUTION_TOOLS
    infrastructure_channels = EXECUTION_CHANNELS
    requires_workspace = True

    def __init__(
        self,
        *,
        available=lambda: False,
        settings: Callable[[], PodmanSettings] | None = None,
    ):
        self._available = available
        # Read lazily: the operator policy belongs to the execution lifecycle.
        self._settings = settings

    async def probe(self) -> frozenset[str]:
        return self.exported_tools if self._available() else frozenset()

    async def create_selected(
        self,
        *,
        selected,
        allocation_id,
        run_id,
        namespace,
        runtime_settings,
        workspace,
        resources: ToolResources,
        adapter_handles=None,
        project_workspace=None,
        sandbox_executor=None,
    ):
        del allocation_id, run_id, namespace, runtime_settings, workspace, adapter_handles
        del project_workspace
        if not selected:
            return {}
        executor = selected_executor(
            self.ref, tuple(selected), self.infrastructure_channels, sandbox_executor
        )
        settings = self._settings() if self._settings is not None else None
        return {name: ExecCommandTool(executor, resources, settings=settings) for name in selected}


_OFFLINE = (
    f"Network disabled. pip uses local files and any wheels in {OFFLINE_WHEELS}, "
    "with index lookup disabled."
)
_NETWORKED = (
    "Network enabled under operator policy, without HTTP Toolset target filtering, "
    "proxy routing or managed credentials."
)

_DESCRIPTION = """Run a shell command as a non-root user in the Python 3 allocation container.

    {network}
    With pip available, use python3 -m pip install --user PACKAGE. Installs under
    {user_base} persist across commands in this allocation only. Image commands
    take precedence over user scripts on PATH. The image is read-only.
    {limits}
    Use action=start to keep one command alive across calls, e.g. python3 -u -i.
    Use the returned sessionId with read, write, eof or stop. No PTY. While running
    the process holds the workspace. Finish it before using file tools or another
    command. Send eof for a normal exit, then read until completed. Stop ends
    container execution for this allocation. No detached processes. The original
    timeout and combined output limit cover the whole session. After timed_out
    with sandboxRestarted=true, a fresh container is ready. The command was
    interrupted and not replayed. Check /workspace for partial changes. Processes,
    sessions and temporary files are gone. A hard output limit or unconfirmed
    cleanup terminates the allocation.

    Args:
        command: Shell command for run or start. Omit for session updates.
        action: run (wait for exit), start, read, write, eof (close stdin), or stop.
        session_id: Exact sessionId from start. Required for session updates only.
        stdin: Text for write, including any newline. Up to {stdin_limit} UTF-8 bytes total.
        cwd: Workspace-relative working directory; empty means the workspace root.
        timeout_seconds: Wall-clock limit from 1 to {maximum} seconds; defaults to {default}.
            Larger values are rejected. The limit also covers waiting for the
            workspace and {reserve} kept for cleanup, so the command itself may be
            stopped that much earlier.

    Returns:
        Status, sessionId while running, exitCode, new stdout and stderr previews,
        truncation flags, durationMs and errorCode when execution fails.
    """


class ExecCommandTool:
    name = "exec_command"

    def __init__(
        self,
        executor: SandboxExecutor,
        resources: ToolResources,
        *,
        settings: PodmanSettings | None = None,
    ):
        self._executor = executor
        self._resources = resources
        self._closed = False
        # The operator maximum is the real ceiling: advertise it and reject more
        # instead of silently shortening the requested limit.
        self._maximum = (
            settings.command_max_seconds
            if settings is not None
            else PODMAN_LIMIT_CEILINGS["command_max_seconds"]
        )
        reserve = (
            f"up to {settings.command_cleanup_reserve_seconds} seconds"
            if settings is not None
            else "a short reserve"
        )
        limits = (
            f"Shared /tmp budget {settings.tmpfs_bytes} bytes. Output preview "
            f"{settings.preview_bytes} bytes per stream, hard limit "
            f"{settings.output_max_bytes} bytes combined per command."
            if settings is not None
            else "Temporary space and command output are bounded."
        )
        if settings is not None and settings.workspace_limit is not None:
            limits += (
                f" /workspace holds at most {settings.workspace_limit} bytes including inputs."
                " Check available space with df -k /workspace."
            )
        self.description = _DESCRIPTION.format(
            network=_NETWORKED if executor.networked else _OFFLINE,
            user_base=USER_BASE,
            stdin_limit=MAX_STDIN_BYTES,
            limits=limits,
            maximum=self._maximum,
            default=DEFAULT_COMMAND_SECONDS,
            reserve=reserve,
        )
        self.__name__ = self.name
        self.__doc__ = self.description

    def _request(self, **args) -> ExecutionRequest:
        request = ExecutionRequest(**args)
        if request.timeout_seconds > self._maximum:
            raise SandboxContractError(SandboxErrorCode.INVALID_COMMAND)
        return request

    async def close(self) -> None:
        # Container teardown belongs to AllocationService, never to a tool.
        self._closed = True

    def contractor_raw_argument_error(self, args):
        error = None
        try:
            if not isinstance(args, dict):
                raise SandboxContractError(SandboxErrorCode.INVALID_COMMAND)
            self._request(**args)
        except SandboxContractError as rejection:
            error = rejection
        except TypeError:
            error = SandboxContractError(SandboxErrorCode.INVALID_COMMAND)
        if error is not None:
            # Record before ADK's fallback can summarize arbitrary unknown keys.
            self._resources.metrics.record_tool_call(
                self.name, arguments={}, error=error, duration_ms=0
            )
        return error

    async def __call__(
        self,
        command: str = "",
        cwd: str = "",
        timeout_seconds: int = DEFAULT_COMMAND_SECONDS,
        action: str = "run",
        session_id: str = "",
        stdin: str = "",
    ) -> dict:
        self._resources.execution.check()
        started = time.monotonic()
        if self._closed:
            return failed(SandboxErrorCode.UNAVAILABLE, started).observation()
        try:
            request = self._request(
                command=command,
                cwd=cwd,
                timeout_seconds=timeout_seconds,
                action=action,
                session_id=session_id,
                stdin=stdin,
            )
            result = await self._executor.execute(
                request, deadline=datetime.now(UTC) + timedelta(seconds=timeout_seconds)
            )
        except SandboxContractError as error:
            result = failed(error.code, started)
        except asyncio.CancelledError:
            self._resources.execution.fail(SandboxErrorCode.OUTCOME_UNKNOWN)
            self._resources.metrics.record_tool_call(
                self.name,
                arguments={},
                error=SandboxContractError(SandboxErrorCode.OUTCOME_UNKNOWN),
                duration_ms=max(0, int((time.monotonic() - started) * 1000)),
            )
            raise
        if not result.sandbox_restarted and result.error_code not in {
            None,
            SandboxErrorCode.INVALID_COMMAND,
            SandboxErrorCode.INVALID_CWD,
        }:
            self._resources.execution.fail(result.error_code)
        self._resources.metrics.record_sandbox_execution(
            stdout_bytes=result.stdout_bytes,
            stderr_bytes=result.stderr_bytes,
            stdout_truncated=result.stdout_truncated,
            stderr_truncated=result.stderr_truncated,
            exit_code=result.exit_code,
        )
        self._resources.metrics.record_tool_call(
            self.name,
            arguments={},
            result={
                "status": result.status.value,
                "stdout_bytes": result.stdout_bytes,
                "stderr_bytes": result.stderr_bytes,
                "stdout_truncated": result.stdout_truncated,
                "stderr_truncated": result.stderr_truncated,
            },
            error=SandboxContractError(result.error_code) if result.error_code else None,
            result_size_bytes=result.stdout_bytes + result.stderr_bytes,
            duration_ms=result.duration_ms,
        )
        return result.observation()
