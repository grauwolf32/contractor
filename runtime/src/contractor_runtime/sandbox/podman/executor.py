"""Narrow command capability; workspace ownership survives its awaiting caller."""

from __future__ import annotations

import asyncio
import time
import uuid
from contextlib import suppress
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from contractor_runtime.projectfs.errors import WorkspaceStorageError
from contractor_runtime.projectfs.operation_guard import WorkspaceOperationGuard
from contractor_runtime.sandbox.contracts import (
    ExecutionRequest,
    ExecutionResult,
    ExecutionStatus,
    SandboxContractError,
    SandboxErrorCode,
)
from contractor_runtime.sandbox.podman.settings import NETWORKED_MODE
from contractor_runtime.threads import consume_task_exception

if TYPE_CHECKING:
    from contractor_runtime.sandbox.podman.lifecycle import PodmanAllocation


def failed(code: SandboxErrorCode, started: float) -> ExecutionResult:
    status = {
        SandboxErrorCode.TIMEOUT: ExecutionStatus.TIMED_OUT,
        SandboxErrorCode.OUTPUT_LIMIT: ExecutionStatus.OUTPUT_LIMIT_EXCEEDED,
    }.get(code, ExecutionStatus.FAILED)
    return ExecutionResult(
        status, None, "", "", False, False, max(0, int((time.monotonic() - started) * 1000)), code
    )


def _decode(raw: dict) -> ExecutionResult:
    return ExecutionResult(
        **{
            **raw,
            "status": ExecutionStatus(raw["status"]),
            "error_code": SandboxErrorCode(raw["error_code"])
            if raw["error_code"] is not None
            else None,
        }
    )


class PodmanExecutor:
    def __init__(self, allocation: PodmanAllocation, guard: WorkspaceOperationGuard):
        self._allocation = allocation
        self._guard = guard
        self._cleanup: asyncio.Task | None = None
        self._session: asyncio.Task[ExecutionResult] | None = None
        self._session_id = ""
        self._updating = False
        self._retired = False

    @property
    def networked(self) -> bool:
        return self._allocation.network == NETWORKED_MODE

    def _reject(self, code: SandboxErrorCode) -> None:
        self._guard.fence()
        self._allocation.reject()
        self._allocation.failure(code)

    def _stop(self) -> None:
        if self._cleanup is None:

            async def cleanup():
                # No receipt means no permission to release workspace ownership.
                # Allocation teardown can confirm removal independently.
                with suppress(Exception):
                    await self._allocation.stop(
                        deadline=datetime.now(UTC)
                        + timedelta(seconds=self._allocation.owner.settings.stop_grace_seconds + 5)
                    )

            self._cleanup = asyncio.create_task(cleanup(), name="sandbox-command-stop")

    async def execute(self, request: ExecutionRequest, *, deadline: datetime) -> ExecutionResult:
        started = time.monotonic()
        if self._updating or self._retired:
            return failed(SandboxErrorCode.INVALID_COMMAND, started)
        if request.action == "run":
            if self._session is not None:
                return failed(SandboxErrorCode.INVALID_COMMAND, started)
            return await self._execute(request, deadline)
        if request.action == "start":
            if self._session is not None:
                return failed(SandboxErrorCode.INVALID_COMMAND, started)
            self._session_id = uuid.uuid4().hex
            self._session = asyncio.create_task(
                self._execute(request, deadline, self._session_id), name="podman-session"
            )
            self._session.add_done_callback(consume_task_exception)
        elif self._session is None or request.session_id != self._session_id:
            return failed(SandboxErrorCode.INVALID_COMMAND, started)

        self._updating = True
        try:
            end = started + (deadline - datetime.now(UTC)).total_seconds()
            return await self._update(request, self._session, started, end)
        except asyncio.CancelledError:
            self._reject(SandboxErrorCode.OUTCOME_UNKNOWN)
            self._stop()
            raise
        except SandboxContractError as error:
            code = error.code
            if code == SandboxErrorCode.INVALID_COMMAND:
                return failed(code, started)
        except Exception:
            code = SandboxErrorCode.OUTCOME_UNKNOWN
        finally:
            self._updating = False
        self._reject(code)
        self._stop()
        return failed(code, started)

    async def _update(
        self,
        request: ExecutionRequest,
        task: asyncio.Task[ExecutionResult],
        started: float,
        end: float,
    ) -> ExecutionResult:
        async def exchange(message: ExecutionRequest) -> ExecutionResult | None:
            client = self._allocation.owner._client
            if client is None:
                raise SandboxContractError(SandboxErrorCode.UNAVAILABLE)
            raw = await client.request(
                "session_io",
                target=self._allocation.allocation_id,
                request=asdict(message),
                deadline=end,
            )
            if raw is None:
                return None
            update = _decode(raw)
            if update.status != ExecutionStatus.RUNNING or update.session_id != self._session_id:
                raise SandboxContractError(SandboxErrorCode.OUTCOME_UNKNOWN)
            return update

        # Input is never replayed, even if the command exits during the exchange.
        if not task.done() and request.action in {"write", "eof", "stop"}:
            await exchange(request)
        read = ExecutionRequest(action="read", session_id=self._session_id)
        while not task.done():
            remaining = end - time.monotonic()
            if remaining <= 0:
                raise SandboxContractError(SandboxErrorCode.TIMEOUT)
            # A starting CLI may not have attached stdin yet. A closing one
            # still needs the guardian's proof before it can return an exit.
            await asyncio.wait({task}, timeout=min(remaining, 0.25))
            if task.done():
                break
            if request.action != "stop":
                update = await exchange(read)
                if update is not None:
                    return replace(
                        update, duration_ms=max(0, int((time.monotonic() - started) * 1000))
                    )
        self._session = None
        self._session_id = ""
        return task.result()

    async def join_session(self, deadline: float) -> None:
        task = self._session
        if task is not None:
            if not task.done():
                await asyncio.wait({task}, timeout=max(0, deadline - time.monotonic()))
            if not task.done():
                raise SandboxContractError(SandboxErrorCode.CLEANUP_FAILED)
            self._session = None
            self._session_id = ""

    async def _execute(
        self, request: ExecutionRequest, deadline: datetime, session: str = ""
    ) -> ExecutionResult:
        started = time.monotonic()
        allocation = self._allocation
        owner = allocation.owner
        # Never cap by a snapshot of the confirmed lease: heartbeats renew it
        # while the command runs. Each pulse re-checks it, and lease loss
        # revokes the owner's authority and makes the guardian kill the scope.
        end = min(
            started + request.timeout_seconds,
            started + owner.settings.command_max_seconds,
            started + (deadline - datetime.now(UTC)).total_seconds(),
        )

        cleanup_end = end

        async def operation():
            nonlocal cleanup_end
            try:
                if allocation.rejected or allocation.removed or owner._failed:
                    raise SandboxContractError(SandboxErrorCode.UNAVAILABLE)
                if not (owner._client is not None):
                    raise RuntimeError("Expected owner._client is not None")
                raw = await owner._client.request(
                    "start" if session else "execute",
                    **({"session": session} if session else {}),
                    allocation=allocation.allocation_id,
                    request=asdict(request),
                    lease=owner._lease_source() or 0.0,
                    deadline=end,
                )
                result = _decode(raw)
                if result.sandbox_restarted:
                    raise SandboxContractError(SandboxErrorCode.OUTCOME_UNKNOWN)
                if result.status == ExecutionStatus.RUNNING or (
                    result.status == ExecutionStatus.STOPPED and not session
                ):
                    raise SandboxContractError(SandboxErrorCode.OUTCOME_UNKNOWN)
                if (
                    result.status == ExecutionStatus.TIMED_OUT
                    and result.error_code == SandboxErrorCode.TIMEOUT
                ):
                    # An ordinary owner reply (never an RPC error) confirms
                    # that the old scope is empty. Prepare on the same lane
                    # before releasing the workspace. Do not replay input.
                    cleanup_end = time.monotonic() + owner.settings.prepare_max_seconds
                    previous = allocation.identity
                    await allocation.prepare(
                        deadline=datetime.now(UTC)
                        + timedelta(seconds=owner.settings.prepare_max_seconds)
                    )
                    if (
                        previous is None
                        or allocation.identity is None
                        or previous.container_id == allocation.identity.container_id
                        or allocation.rejected
                        or allocation.removed
                        or owner._failed
                    ):
                        raise SandboxContractError(SandboxErrorCode.UNAVAILABLE)
                    return replace(result, sandbox_restarted=True)
                if result.status == ExecutionStatus.STOPPED:
                    self._retired = True
                    allocation.reject()
                    allocation.stopped.set()
                elif result.error_code is not None:
                    self._reject(result.error_code)
                    # The owner returns a failed result only after confirmed stop.
                    allocation.stopped.set()
                return result
            except SandboxContractError as error:
                code = error.code
                if code in {SandboxErrorCode.INVALID_CWD, SandboxErrorCode.INVALID_COMMAND}:
                    return failed(code, started)
            except Exception:
                code = SandboxErrorCode.OUTCOME_UNKNOWN
            self._reject(code)
            self._stop()
            await allocation.stopped.wait()
            return failed(code, started)

        try:
            result = await self._guard.run_async(
                operation, deadline=end, cleanup_deadline=lambda: cleanup_end
            )
            return replace(result, duration_ms=max(0, int((time.monotonic() - started) * 1000)))
        except asyncio.CancelledError:
            self._reject(SandboxErrorCode.OUTCOME_UNKNOWN)
            self._stop()
            raise
        except WorkspaceStorageError:
            code = (
                SandboxErrorCode.TIMEOUT
                if time.monotonic() >= end
                else SandboxErrorCode.UNAVAILABLE
            )
            self._reject(code)
            self._stop()
            return failed(code, started)
