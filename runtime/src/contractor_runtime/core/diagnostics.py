"""Content-free lifecycle phases retained in the local journal without OTLP.

This is diagnostic state only. It never cancels work or changes ownership.
One scoped timer emits a single slow warning without starting another task.
Weak task keys and fixed bounds prevent a stalled allocation from creating an
unbounded second task inventory.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any
from weakref import WeakKeyDictionary

from contractor_runtime.contracts.base import MAX_EXACT_INTEGER
from contractor_runtime.log import DIAGNOSTIC_ID_FIELDS, safe_diagnostic_extra

logger = logging.getLogger(__name__)
MAX_ACTIVE_TASKS = 128
MAX_PENDING_TASKS = 8
MAX_FRAME_DEPTH = 8
MAX_SNAPSHOT_BYTES = 16 * 1024
SLOW_PHASE_SECONDS = 30.0
_PHASES = frozenset(
    {
        "a2a_lookup",
        "a2a_dispatch",
        "allocation_prepare",
        "worker_summary_admission",
        "worker_checkpoint_admission",
        "planner_checkpoint_admission",
        "request_cycle",
        "transport_attempt",
        "usage_recording",
        "invocation",
        "request_assembly",
        "planner_operation",
        "recovery_acquire",
        "recovery_wait",
        "recovery_update",
        "recovery_release",
        "probe_release_join",
        "transport_headers",
        "transport_body",
        "response_decode",
        "response_adapt",
        "cost_observation",
        "response_close",
        "response_close_join",
        "transport_retry_wait",
        "owned_task_join",
        "worker_cancel_join",
        "worker_stop",
        "runner_close",
        "session_close",
        "http_cleanup",
        "tool_cleanup",
        "adapter_cleanup",
        "workspace_cleanup",
        "execution_cleanup",
        "release_cleanup",
        "lifecycle_lock",
        "allocation_stop",
        "trace_flush",
        "allocation_fence",
    }
)
_CORRELATION: ContextVar[dict[str, object] | None] = ContextVar(
    "runtime_diagnostic_correlation", default=None
)
_DEADLINE: ContextVar[float | None] = ContextVar("runtime_diagnostic_deadline", default=None)
_PHASE_DEADLINE: ContextVar[float | None] = ContextVar(
    "runtime_diagnostic_phase_deadline", default=None
)
# A task may nest phases; the innermost one is the current waiting owner. The
# previous entry is restored by its context manager rather than accumulated.
_ACTIVE: WeakKeyDictionary[asyncio.Task[Any], _ActivePhase] = WeakKeyDictionary()


@dataclass(frozen=True, slots=True)
class _ActivePhase:
    fields: dict[str, object]
    started: float
    clock: Callable[[], float]
    deadline: float | None
    invocation_when: float | None


def correlation_fields() -> dict[str, object]:
    return dict(_CORRELATION.get() or {})


@contextmanager
def bind_correlation(**fields: object) -> Iterator[None]:
    selected = safe_diagnostic_extra(
        {
            name: value
            for name, value in fields.items()
            if name in DIAGNOSTIC_ID_FIELDS | {"traceId"}
        }
    )
    token = _CORRELATION.set({**(_CORRELATION.get() or {}), **selected})
    try:
        yield
    finally:
        _CORRELATION.reset(token)


@asynccontextmanager
async def invocation_deadline(when: float) -> AsyncIterator[None]:
    token = _DEADLINE.set(when)
    try:
        yield
    finally:
        _DEADLINE.reset(token)


def _clock() -> float:
    try:
        return asyncio.get_running_loop().time()
    except RuntimeError:
        return time.monotonic()


def _timing(
    started: float,
    clock: Callable[[], float],
    deadline: float | None,
    invocation: float | None = None,
) -> dict[str, int]:
    now = clock()
    result = {"durationMs": max(0, min(MAX_EXACT_INTEGER, int((now - started) * 1000)))}
    if deadline is not None:
        result["remainingMs"] = max(0, min(MAX_EXACT_INTEGER, int((deadline - now) * 1000)))
    if invocation is not None:
        result["invocationRemainingMs"] = max(
            0, min(MAX_EXACT_INTEGER, int((invocation - now) * 1000))
        )
    return result


def event(phase: str, outcome: str, *, level: int = logging.DEBUG, **fields: object) -> None:
    if phase not in _PHASES:
        raise ValueError("unknown Runtime diagnostic phase")
    with suppress(Exception):
        logger.log(
            level,
            "Runtime lifecycle phase",
            extra=safe_diagnostic_extra(
                {
                    **(_CORRELATION.get() or {}),
                    **fields,
                    "phase": phase,
                    "outcome": outcome,
                }
            ),
        )


@contextmanager
def phase(
    name: str,
    *,
    deadline: float | None = None,
    clock: Callable[[], float] = _clock,
    owned_task: asyncio.Future[object] | None = None,
    **fields: object,
) -> Iterator[None]:
    """Record a start/outcome pair while retaining the current waiting owner."""
    if name not in _PHASES:
        raise ValueError("unknown Runtime diagnostic phase")
    started = clock()
    selected = safe_diagnostic_extra({**(_CORRELATION.get() or {}), **fields, "phase": name})
    try:
        task = asyncio.current_task()
    except RuntimeError:
        task = None
    previous = _ACTIVE.get(task) if task is not None else None
    invocation = _DEADLINE.get()
    inherited = _PHASE_DEADLINE.get()
    if inherited is None:
        inherited = invocation
    effective = deadline if deadline is not None else inherited
    if effective is not None and invocation is not None:
        effective = min(effective, invocation)
    deadline_token = _PHASE_DEADLINE.set(effective)
    if previous is not None and name == "owned_task_join":
        fields = {**fields, "ownerPhase": previous.fields["phase"]}
        selected.update(safe_diagnostic_extra(fields))
    registered = task is not None and (previous is not None or len(_ACTIVE) < MAX_ACTIVE_TASKS)
    if registered:
        _ACTIVE[task] = _ActivePhase(selected, started, clock, effective, invocation)
    event(name, "started", **fields, **_timing(started, clock, effective, invocation))
    slow_timer = None
    if registered:

        def slow() -> None:
            child: dict[str, object] = {}
            with suppress(Exception):
                if isinstance(owned_task, asyncio.Task) and not owned_task.done():
                    child["ownedTaskFrames"] = _safe_frames(owned_task)
            event(
                name,
                "slow",
                level=logging.WARNING,
                **{**fields, **child},
                **_timing(started, clock, effective, invocation),
            )

        slow_timer = asyncio.get_running_loop().call_later(SLOW_PHASE_SECONDS, slow)
    try:
        yield
    except BaseException as error:
        outcome = "cancelled" if isinstance(error, asyncio.CancelledError) else "failed"
        event(
            name,
            outcome,
            level=logging.WARNING if outcome == "cancelled" else logging.DEBUG,
            **fields,
            exceptionType=type(error).__name__,
            **_timing(started, clock, effective, invocation),
        )
        raise
    else:
        event(name, "succeeded", **fields, **_timing(started, clock, effective, invocation))
    finally:
        _PHASE_DEADLINE.reset(deadline_token)
        if slow_timer is not None:
            slow_timer.cancel()
        if registered:
            if previous is None:
                _ACTIVE.pop(task, None)
            else:
                _ACTIVE[task] = previous


def _safe_frames(task: asyncio.Task[Any]) -> str:
    # Follow only coroutine/generator links, never task names, repr, locals,
    # arguments, source paths or exception text. Unknown modules are opaque.
    item = task.get_coro()
    frames: list[str] = []
    for _ in range(MAX_FRAME_DEPTH):
        frame = getattr(item, "cr_frame", None) or getattr(item, "gi_frame", None)
        if frame is not None:
            module = frame.f_globals.get("__name__", "")
            code_name = frame.f_code.co_name
            if (
                type(module) is str
                and module.startswith(
                    (
                        "contractor_runtime.",
                        "asyncio.",
                        "httpx.",
                        "httpcore.",
                        "google.adk.",
                    )
                )
                and re.fullmatch(r"[A-Za-z0-9_.]{1,120}", module)
                and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", code_name)
            ):
                label = module.removeprefix("contractor_runtime.") + "." + code_name
            else:
                label = "external"
            frames.append(label)
        item = getattr(item, "cr_await", None) or getattr(item, "gi_yieldfrom", None)
        if item is None:
            break
    return ">".join(frames)[:256] or "external"


def pending_snapshot(*, allocation_id: str | None = None) -> None:
    """Best-effort diagnostics cannot prevent the original fence or exit."""
    try:
        _pending_snapshot(allocation_id=allocation_id)
    except Exception:
        event("allocation_fence", "snapshot_unavailable", level=logging.ERROR)


def _pending_snapshot(*, allocation_id: str | None = None) -> None:
    """Emit at most eight safe pending owners and 16 KiB before fencing.

    Only tasks admitted by the phase helper are scanned (at most128). This is
    a bounded owned-operation sample, never a claim that all process tasks or
    Python executor thread stacks have been observed.
    """
    import json

    emitted = 0
    size = 0
    truncated = len(_ACTIVE) >= MAX_ACTIVE_TASKS
    for task, active in tuple(_ACTIVE.items()):
        if task.done() or (
            allocation_id is not None and active.fields.get("allocationId") != allocation_id
        ):
            continue
        fields = safe_diagnostic_extra(
            {
                **active.fields,
                **_timing(active.started, active.clock, active.deadline, active.invocation_when),
                "outcome": "pending",
                "cancellationCount": task.cancelling(),
                "ownedTaskFrames": _safe_frames(task),
            }
        )
        # Include headroom for the fixed formatter envelope in each record.
        encoded_size = len(json.dumps(fields, ensure_ascii=True).encode()) + 512
        if emitted >= MAX_PENDING_TASKS or size + encoded_size > MAX_SNAPSHOT_BYTES - 4096:
            truncated = True
            break
        logger.error("Runtime pending operation", extra=fields)
        size += encoded_size
        emitted += 1
    event(
        "allocation_fence",
        "pending",
        level=logging.ERROR,
        pendingOperations=emitted,
        snapshotTruncated=truncated,
    )
