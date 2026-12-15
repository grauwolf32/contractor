"""Bounded allocation-local Contractor State for one ADK Worker."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Callable, Mapping
from typing import Any, Literal, overload

from contractor_runtime.contracts.base import API_VERSION, json_byte_size
from contractor_runtime.contracts.compaction import WorkerCompactionProgress
from contractor_runtime.contracts.worker import AgentStateSnapshot
from contractor_runtime.shared_config import get_shared_config
from contractor_runtime.telemetry.metrics import MetricDetailSizes, MetricsState
from contractor_runtime.threads import to_thread_until_done
from contractor_runtime.worker.observations import validate_workspace_observation

WORKER_STATE_SCHEMA_VERSION = 2
_SUBTASK_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_INVOCATION_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_METRIC_IDENTIFIER = re.compile(r"^[a-z0-9_]{1,64}$")
_TERMINAL_PHASES = frozenset({"succeeded", "failed", "cancelled"})
_MAX_UINT64 = 2**64 - 1
_MAX_INVOCATION_TOOL_NAMES = 256
_INVOCATION_COUNTER_FIELDS = (
    "modelCalls",
    "modelErrors",
    "inputTokens",
    "outputTokens",
    "totalTokens",
    "cachedInputTokens",
    "tokenUsageUnavailable",
    "toolCalls",
    "toolErrors",
)
_INVOCATION_METRIC_FIELDS = frozenset((*_INVOCATION_COUNTER_FIELDS, "tools", "truncated"))
_SUMMARIZER_COUNTER_FIELDS = (
    "modelCalls",
    "inputTokens",
    "outputTokens",
    "totalTokens",
    "tokenUsageUnavailable",
)
_FAILURE_CODE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
# A summarization request whose invocation ends before the summarizer records
# an outcome closes as one cancelled attempt without a summarizer model call
# (WRK-R107, WRK-R155).
_UNSTARTED_SUMMARY: dict[str, Any] = {
    "succeeded": False,
    "model_calls": 0,
    "input_tokens": 0,
    "output_tokens": 0,
    "total_tokens": 0,
    "token_usage_unavailable": 0,
    "failure_code": "cancelled",
}

InvocationPhase = Literal["running", "succeeded", "failed", "cancelled"]


class _Unset:
    __slots__ = ()


_UNSET = _Unset()


class WorkerStateError(RuntimeError):
    """A safe invariant error for the allocation-local State store."""


class WorkerStateStore:
    """Own one revisioned, JSON-safe Contractor subtree.

    ``MetricsState`` remains the allocation-wide report reducer used by the
    existing tool implementations. Only this store publishes its bounded
    projection into ADK State. All store writes use one optimistic mutation
    boundary; potentially large JSON admission runs outside the mutation lock.
    """

    def __init__(self, metrics: MetricsState | None = None) -> None:
        self.metrics = metrics or MetricsState()
        self._lock = asyncio.Lock()
        snapshot, sizes = self.metrics.state_snapshot()
        self._state: dict[str, Any] = {
            "schemaVersion": WORKER_STATE_SCHEMA_VERSION,
            "stateRevision": 1,
            "metrics": snapshot,
            "currentInvocation": None,
            "lastCompletedInvocation": None,
        }
        self._state = _fit_snapshot(self._state, sizes)
        self._validated_revision: int | None = None

    async def begin_invocation(
        self,
        *,
        invocation_id: str,
        subtask_id: str,
        metrics: Mapping[str, Any],
        workspace: Mapping[str, Any] | None = None,
        summarizer_enabled: bool = False,
        compaction_enabled: bool = False,
        restored_progress: WorkerCompactionProgress | None = None,
    ) -> dict[str, Any]:
        _require_identifier("invocationId", invocation_id, _INVOCATION_ID)
        _require_identifier("subtaskId", subtask_id, _SUBTASK_ID)
        invocation_metrics = _invocation_metrics_copy(metrics)
        invocation_workspace = _workspace_observation_copy(workspace)
        if type(summarizer_enabled) is not bool:
            raise WorkerStateError("Worker summarizer enabled flag is invalid")
        if type(compaction_enabled) is not bool:
            raise WorkerStateError("Worker compaction enabled flag is invalid")

        def mutate(state: dict[str, Any]) -> None:
            if state["currentInvocation"] is not None:
                raise WorkerStateError("a Worker invocation is already active")
            state["currentInvocation"] = {
                "invocationId": invocation_id,
                "subtaskId": subtask_id,
                "phase": "running",
                "metrics": invocation_metrics,
                "summarizer": _empty_summarizer(enabled=summarizer_enabled),
                "workspace": invocation_workspace,
            }
            if restored_progress is not None:
                if not compaction_enabled or restored_progress.invocation_id != invocation_id:
                    raise WorkerStateError("Mismatched compaction progress")
                state["currentInvocation"]["compaction"] = restored_progress.model_dump(
                    by_alias=True
                )
            elif compaction_enabled:
                state["currentInvocation"]["compaction"] = {
                    "invocationId": invocation_id,
                    "generation": 0,
                    "phase": "idle",
                    "attempts": 0,
                    "failures": 0,
                    "archiveReads": 0,
                    "inputBytes": 0,
                    "summaryBytes": 0,
                    "reasoningAvailable": 0,
                    "reasoningIncluded": 0,
                    "reasoningTruncated": 0,
                }

        snapshot = await self._mutate(mutate)
        return snapshot

    async def request_compaction(
        self, *, invocation_id: str, generation: int, prompt_tokens: int | None
    ) -> dict[str, Any]:
        def mutate(state: dict[str, Any]) -> None:
            progress = _matching_compaction(state, invocation_id)
            if progress["generation"] != generation or progress["phase"] not in {"idle", "applied"}:
                raise WorkerStateError("Worker compaction request is stale")
            progress["attempts"] += 1
            progress["phase"] = "requested"
            progress["beforePrompt"] = _prompt_measurement(generation, prompt_tokens)
            progress.pop("afterPrompt", None)

        return await self._mutate(mutate)

    async def start_compaction(
        self,
        *,
        invocation_id: str,
        input_bytes: int,
        reasoning_available: int,
        reasoning_included: int,
        reasoning_truncated: int,
    ) -> dict[str, Any]:
        def mutate(state: dict[str, Any]) -> None:
            progress = _matching_compaction(state, invocation_id)
            if progress["phase"] != "requested":
                raise WorkerStateError("Worker compaction is not requested")
            progress["phase"] = "running"
            for name, value in (
                ("inputBytes", input_bytes),
                ("reasoningAvailable", reasoning_available),
                ("reasoningIncluded", reasoning_included),
                ("reasoningTruncated", reasoning_truncated),
            ):
                progress[name] += value

        return await self._mutate(mutate)

    async def apply_compaction(
        self, *, invocation_id: str, generation: int, summary_bytes: int
    ) -> dict[str, Any]:
        def mutate(state: dict[str, Any]) -> None:
            progress = _matching_compaction(state, invocation_id)
            if progress["phase"] != "running" or progress["generation"] + 1 != generation:
                raise WorkerStateError("Worker compaction application is stale")
            progress.update(phase="applied", generation=generation, summaryBytes=summary_bytes)
            progress["afterPrompt"] = _prompt_measurement(generation, None)

        return await self._mutate(mutate)

    async def fail_compaction(self, *, invocation_id: str, cause: str) -> dict[str, Any]:
        def mutate(state: dict[str, Any]) -> None:
            progress = _matching_compaction(state, invocation_id)
            if progress["phase"] in {"requested", "running"}:
                progress.update(phase="failed", lastCause=cause)
                progress["failures"] += 1

        return await self._mutate(mutate)

    async def record_archive_read(self, *, invocation_id: str) -> dict[str, Any]:
        def mutate(state: dict[str, Any]) -> None:
            _matching_compaction(state, invocation_id)["archiveReads"] += 1

        return await self._mutate(mutate)

    async def request_summarization(self, *, invocation_id: str) -> dict[str, Any]:
        def mutate(state: dict[str, Any]) -> None:
            current = _matching_current(state, invocation_id)
            summarizer = current["summarizer"]
            if summarizer["phase"] != "not_requested":
                raise WorkerStateError("Worker summarizer cannot be requested in this phase")
            summarizer["phase"] = "requested"
            # The preceding revision is the complete normal-loop checkpoint
            # that deterministically caused this request.
            summarizer["requestStateRevision"] = state["stateRevision"]

        return await self._mutate(mutate)

    async def complete_summarization(
        self,
        *,
        invocation_id: str,
        succeeded: bool,
        model_calls: int,
        input_tokens: int,
        output_tokens: int,
        total_tokens: int,
        token_usage_unavailable: int,
        failure_code: str | None = None,
    ) -> dict[str, Any]:
        summary = _summarizer_usage_copy(
            succeeded=succeeded,
            model_calls=model_calls,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            token_usage_unavailable=token_usage_unavailable,
            failure_code=failure_code,
        )

        def mutate(state: dict[str, Any]) -> None:
            current = _matching_current(state, invocation_id)
            summarizer = current["summarizer"]
            if summarizer["phase"] != "requested":
                raise WorkerStateError("Worker summarizer completion is not requested")
            request_revision = summarizer["requestStateRevision"]
            summarizer.clear()
            summarizer.update(summary)
            summarizer["requestStateRevision"] = request_revision

        return await self._mutate(mutate)

    async def publish_invocation_metrics(
        self,
        *,
        invocation_id: str,
        metrics: Mapping[str, Any],
        workspace: Mapping[str, Any] | _Unset | None = _UNSET,
        compaction_prompt: tuple[int, int | None] | None = None,
        return_snapshot: bool = True,
    ) -> dict[str, Any] | None:
        invocation_metrics = _invocation_metrics_copy(metrics)
        invocation_workspace = (
            _UNSET if workspace is _UNSET else _workspace_observation_copy(workspace)
        )

        def mutate(state: dict[str, Any]) -> None:
            current = _matching_current(state, invocation_id)
            current["metrics"] = invocation_metrics
            if compaction_prompt is not None:
                generation, prompt_tokens = compaction_prompt
                progress = _matching_compaction(state, invocation_id)
                after = progress.get("afterPrompt")
                if progress["generation"] != generation:
                    raise WorkerStateError("Worker main response belongs to a different generation")
                if after is not None and "promptTokens" not in after and prompt_tokens is not None:
                    progress["afterPrompt"] = _prompt_measurement(generation, prompt_tokens)
            if invocation_workspace is not _UNSET:
                current["workspace"] = invocation_workspace

        return await self._mutate(mutate, return_snapshot=return_snapshot)

    async def complete_invocation(
        self,
        *,
        invocation_id: str,
        phase: InvocationPhase,
        metrics: Mapping[str, Any],
        workspace: Mapping[str, Any] | _Unset | None = _UNSET,
    ) -> dict[str, Any]:
        if phase not in _TERMINAL_PHASES:
            raise WorkerStateError("Worker invocation completion phase is invalid")
        invocation_metrics = _invocation_metrics_copy(metrics)
        invocation_workspace = (
            _UNSET if workspace is _UNSET else _workspace_observation_copy(workspace)
        )
        closed_request = False

        def mutate(state: dict[str, Any]) -> None:
            nonlocal closed_request
            current = _matching_current(state, invocation_id)
            completed = _copy_state(current)
            progress = completed.get("compaction")
            if progress is not None and progress["phase"] in {"requested", "running"}:
                progress.update(phase="failed", lastCause="cancelled")
                progress["failures"] += 1
            summarizer = completed["summarizer"]
            # Every terminal path closes here, so no completed invocation keeps
            # a pending summarization request (WRK-R107): the deadline, a
            # sandbox failure or cancellation can end the invocation after the
            # request and before the summarizer records its own outcome.
            closed_request = summarizer["phase"] == "requested"
            if closed_request:
                completed["summarizer"] = {
                    **_summarizer_usage_copy(**_UNSTARTED_SUMMARY),
                    "requestStateRevision": summarizer["requestStateRevision"],
                }
            completed["phase"] = phase
            completed["metrics"] = invocation_metrics
            if invocation_workspace is not _UNSET:
                completed["workspace"] = invocation_workspace
            state["lastCompletedInvocation"] = completed
            state["currentInvocation"] = None

        snapshot = await self._mutate(mutate)
        if closed_request:
            # The allocation aggregate counts the closed request as one
            # cancelled attempt once the State close is committed (WRK-R155).
            self.metrics.record_summarizer_attempt(**_UNSTARTED_SUMMARY)
        return snapshot

    def completed_successfully(self, invocation_id: str) -> bool:
        last = self._state["lastCompletedInvocation"]
        return (
            self._state["currentInvocation"] is None
            and last is not None
            and last["invocationId"] == invocation_id
            and last["phase"] == "succeeded"
        )

    async def correct_completed_success(
        self, invocation_id: str, phase: Literal["failed", "cancelled"]
    ) -> dict[str, Any]:
        """Correct the terminal revision already mirrored to ADK before session cleanup."""

        def mutate(state: dict[str, Any]) -> None:
            if not self.completed_successfully(invocation_id):
                raise WorkerStateError("Stale Worker outcome correction")
            state["lastCompletedInvocation"]["phase"] = phase

        # The invocation owner joins this entire operation before admitting another
        # turn. Adjust counters once, outside the retryable revision transform.
        if not self.completed_successfully(invocation_id):
            raise WorkerStateError("Stale Worker outcome correction")
        self.metrics.correct_recorded_success(phase)
        return await self._mutate(mutate)

    async def sync_metrics(self) -> dict[str, Any]:
        """Publish allocation metrics after a non-ADK lifecycle mutation."""

        return await self._mutate(lambda _state: None)

    def compaction_progress(self) -> WorkerCompactionProgress | None:
        """Project the current immutable State revision for the final report.

        The allocation report owner calls this after joining the Worker. State
        remains the sole owner; MetricsState retains no reverse copy.
        """
        invocation = self._state["currentInvocation"] or self._state["lastCompletedInvocation"]
        progress = invocation.get("compaction") if invocation is not None else None
        return WorkerCompactionProgress.model_validate(progress) if progress is not None else None

    async def _revision(self) -> dict[str, Any]:
        # Committed trees are replaced wholesale. Only internal readers may pin one.
        async with self._lock:
            return self._state

    async def snapshot(self) -> dict[str, Any]:
        """Detach a pinned revision without holding the commit lock."""
        return await to_thread_until_done(
            _copy_state, await self._revision(), name="worker-state-copy"
        )

    async def encoded_snapshot_size(self) -> int:
        snapshot = await self._revision()
        return await to_thread_until_done(_envelope_size, snapshot, name="worker-state-size")

    async def agent_state_snapshot(self) -> AgentStateSnapshot:
        """Validate an immutable snapshot through the exact JSON wire boundary."""

        snapshot = await self._revision()
        result = await to_thread_until_done(
            _agent_state_snapshot, snapshot, name="worker-state-snapshot"
        )
        async with self._lock:
            if self._state["stateRevision"] == result.state.state_revision:
                self._validated_revision = result.state.state_revision
        return result

    async def validated_state_revision(self) -> int | None:
        """Return the current revision only after successful wire validation."""

        async with self._lock:
            return self._validated_revision

    @overload
    async def _mutate(self, transform: Callable[[dict[str, Any]], None]) -> dict[str, Any]: ...

    @overload
    async def _mutate(
        self, transform: Callable[[dict[str, Any]], None], *, return_snapshot: bool
    ) -> dict[str, Any] | None: ...

    async def _mutate(
        self, transform: Callable[[dict[str, Any]], None], *, return_snapshot: bool = True
    ) -> dict[str, Any] | None:
        while True:
            metrics_snapshot, sizes = self.metrics.state_snapshot()
            async with self._lock:
                base_revision = int(self._state["stateRevision"])
                # Every revision replaces the allocation metrics with a fresh
                # projection, so only the sections a transform may change are
                # copied (WRK-R169). The candidate is private to this call.
                candidate = {
                    key: metrics_snapshot if key == "metrics" else _copy_state(value)
                    for key, value in self._state.items()
                }

            transform(candidate)
            invocation = candidate["currentInvocation"] or candidate["lastCompletedInvocation"]
            progress = invocation.get("compaction") if invocation else None
            if progress is not None:
                WorkerCompactionProgress.model_validate(progress)
            candidate["stateRevision"] = base_revision + 1
            # Prepare the independent ADK copy in the existing admission job.
            # Cancellation before commit discards both trees together.
            candidate, snapshot = await to_thread_until_done(
                _prepare_revision, candidate, sizes, return_snapshot, name="worker-state-admission"
            )

            async with self._lock:
                if self._state["stateRevision"] != base_revision:
                    continue
                self._state = candidate
                self._validated_revision = None
                return snapshot

    def __repr__(self) -> str:
        state = self._state
        return (
            "WorkerStateStore("
            f"schema_version={state['schemaVersion']!r}, "
            f"state_revision={state['stateRevision']!r}, "
            f"has_current_invocation={state['currentInvocation'] is not None!r})"
        )


def _matching_current(state: dict[str, Any], invocation_id: str) -> dict[str, Any]:
    current = state.get("currentInvocation")
    if not isinstance(current, dict) or current.get("invocationId") != invocation_id:
        raise WorkerStateError("Worker invocation correlation does not match active State")
    if current.get("phase") != "running":
        raise WorkerStateError("active Worker invocation is not running")
    return current


def _matching_compaction(state: dict[str, Any], invocation_id: str) -> dict[str, Any]:
    progress = _matching_current(state, invocation_id).get("compaction")
    if not isinstance(progress, dict):
        raise WorkerStateError("Worker compaction is disabled")
    return progress


def _prompt_measurement(generation: int, tokens: int | None) -> dict[str, int]:
    result = {"generation": generation}
    if tokens is not None:
        result["promptTokens"] = tokens
    return result


def _copy_state(value: Any) -> Any:
    """Detach a validated JSON tree without deepcopy's arbitrary-object protocol.

    State is built from JSON projections. Every container is new; immutable
    scalar values can be shared. No copy memo or cross-revision cache is retained.
    """
    if isinstance(value, dict):
        return {key: _copy_state(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy_state(item) for item in value]
    if value is None or type(value) in (str, int, float, bool):
        return value
    raise WorkerStateError("Worker State contains a non-JSON value")


def _require_identifier(field: str, value: str, pattern: re.Pattern[str]) -> None:
    if not isinstance(value, str) or pattern.fullmatch(value) is None:
        raise WorkerStateError(f"{field} is invalid")


def _invocation_metrics_copy(value: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the closed content-free invocation metrics projection."""

    if set(value) != _INVOCATION_METRIC_FIELDS:
        raise WorkerStateError("Worker invocation metrics fields are invalid")
    result: dict[str, Any] = {}
    for field in _INVOCATION_COUNTER_FIELDS:
        counter = value.get(field)
        if type(counter) is not int or not 0 <= counter <= _MAX_UINT64:
            raise WorkerStateError(f"Worker invocation metric {field} is invalid")
        result[field] = counter
    tools = value.get("tools")
    if not isinstance(tools, Mapping) or len(tools) > _MAX_INVOCATION_TOOL_NAMES:
        raise WorkerStateError("Worker invocation tool metrics are invalid")
    projected_tools: dict[str, dict[str, int]] = {}
    if any(not isinstance(name, str) for name in tools):
        raise WorkerStateError("Worker invocation tool metric name is invalid")
    for name in sorted(tools):
        aggregate = tools[name]
        if not isinstance(name, str) or _METRIC_IDENTIFIER.fullmatch(name) is None:
            raise WorkerStateError("Worker invocation tool metric name is invalid")
        if not isinstance(aggregate, Mapping) or set(aggregate) != {"calls", "failures"}:
            raise WorkerStateError("Worker invocation tool metric aggregate is invalid")
        calls = aggregate.get("calls")
        failures = aggregate.get("failures")
        if (
            type(calls) is not int
            or type(failures) is not int
            or not 0 <= failures <= calls <= _MAX_UINT64
        ):
            raise WorkerStateError("Worker invocation tool metric counters are invalid")
        projected_tools[name] = {"calls": calls, "failures": failures}
    detail_calls = sum(item["calls"] for item in projected_tools.values())
    detail_failures = sum(item["failures"] for item in projected_tools.values())
    if detail_calls > result["toolCalls"] or detail_failures > result["toolErrors"]:
        raise WorkerStateError("Worker invocation tool detail exceeds its aggregate")
    truncated = value.get("truncated")
    if type(truncated) is not bool:
        raise WorkerStateError("Worker invocation metric truncation flag is invalid")
    if not truncated and (
        detail_calls != result["toolCalls"] or detail_failures != result["toolErrors"]
    ):
        raise WorkerStateError("complete Worker invocation tool detail is inconsistent")
    result["tools"] = projected_tools
    result["truncated"] = truncated
    return result


def _empty_summarizer(*, enabled: bool) -> dict[str, Any]:
    return {
        "phase": "not_requested" if enabled else "disabled",
        "modelCalls": 0,
        "inputTokens": 0,
        "outputTokens": 0,
        "totalTokens": 0,
        "tokenUsageUnavailable": 0,
    }


def _summarizer_usage_copy(
    *,
    succeeded: bool,
    model_calls: int,
    input_tokens: int,
    output_tokens: int,
    total_tokens: int,
    token_usage_unavailable: int,
    failure_code: str | None,
) -> dict[str, Any]:
    if type(succeeded) is not bool:
        raise WorkerStateError("Worker summarizer outcome is invalid")
    values = {
        "modelCalls": model_calls,
        "inputTokens": input_tokens,
        "outputTokens": output_tokens,
        "totalTokens": total_tokens,
        "tokenUsageUnavailable": token_usage_unavailable,
    }
    for field in _SUMMARIZER_COUNTER_FIELDS:
        value = values[field]
        maximum = 1 if field in {"modelCalls", "tokenUsageUnavailable"} else _MAX_UINT64
        if type(value) is not int or not 0 <= value <= maximum:
            raise WorkerStateError(f"Worker summarizer metric {field} is invalid")
    if token_usage_unavailable > model_calls:
        raise WorkerStateError("Worker summarizer missing usage exceeds model calls")
    if succeeded:
        if model_calls != 1 or failure_code is not None:
            raise WorkerStateError("successful Worker summarizer outcome is invalid")
        return {"phase": "succeeded", **values}
    if not isinstance(failure_code, str) or _FAILURE_CODE.fullmatch(failure_code) is None:
        raise WorkerStateError("Worker summarizer failure code is invalid")
    return {"phase": "failed", **values, "failureCode": failure_code}


def _workspace_observation_copy(value: Mapping[str, Any] | None) -> dict[str, Any] | None:
    try:
        return validate_workspace_observation(value)
    except (TypeError, ValueError) as error:
        raise WorkerStateError("Worker workspace observation is invalid") from error


def _prepare_revision(
    candidate: dict[str, Any], sizes: MetricDetailSizes, return_snapshot: bool
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    fitted = _fit_snapshot(candidate, sizes)
    return fitted, _copy_state(fitted) if return_snapshot else None


def _fit_snapshot(candidate: dict[str, Any], sizes: MetricDetailSizes) -> dict[str, Any]:
    """Size the fixed envelope once, keeping the oldest errors, then calls."""

    metrics = candidate["metrics"]
    calls, errors = metrics["toolCalls"], metrics["errors"]
    if len(calls) != len(sizes.calls) or len(errors) != len(sizes.errors):
        raise WorkerStateError("Worker State metric detail is inconsistent")
    maximum = get_shared_config().worker_state_max_bytes
    metrics["toolCalls"], metrics["errors"] = [], []
    fixed = _envelope_size(candidate)
    if fixed + sizes.total() <= maximum:
        metrics["toolCalls"], metrics["errors"] = calls, errors
        return candidate

    if not metrics["truncated"]:
        metrics["truncated"] = True
        fixed -= 1  # compact JSON true is one byte shorter than false
    if fixed > maximum:
        fixed = _trim_workspace_detail(candidate, maximum)
    remaining = maximum - fixed
    error_count, remaining = _fitting_prefix(sizes.errors, remaining)
    call_count, _ = _fitting_prefix(sizes.calls, remaining)
    metrics["errors"] = errors[:error_count]
    metrics["toolCalls"] = calls[:call_count]
    return candidate


def _fitting_prefix(sizes: tuple[int, ...], remaining: int) -> tuple[int, int]:
    """Brackets already belong to the envelope. Each subsequent element needs a comma."""

    for index, size in enumerate(sizes):
        cost = size + (1 if index else 0)
        if cost > remaining:
            return index, remaining
        remaining -= cost
    return len(sizes), remaining


def _trim_workspace_detail(state: dict[str, Any], maximum: int) -> int:
    """Deterministically reduce optional invocation path detail until it fits."""

    while True:
        choices: list[tuple[int, int, dict[str, Any], str]] = []
        for invocation_order, field_name in enumerate(
            ("lastCompletedInvocation", "currentInvocation")
        ):
            invocation = state.get(field_name)
            workspace = invocation.get("workspace") if isinstance(invocation, dict) else None
            if not isinstance(workspace, dict):
                continue
            for section_order, section in enumerate(("scopePaths", "interactions")):
                values = workspace.get(section)
                if isinstance(values, list) and values:
                    choices.append(
                        (len(values), -(invocation_order * 2 + section_order), invocation, section)
                    )
        if not choices:
            raise WorkerStateError("mandatory Worker State exceeds the 4 MiB envelope")
        _, _, invocation, section = max(choices, key=lambda item: (item[0], item[1]))
        workspace = invocation["workspace"]
        values = workspace[section]
        # Replace the observation rather than edit it: a transform that a
        # revision conflict runs again inserts the same validated observation.
        invocation["workspace"] = {
            **workspace,
            section: values[: len(values) // 2],
            "scopeComplete" if section == "scopePaths" else "detailComplete": False,
        }
        size = _envelope_size(state)
        if size <= maximum:
            return size


def _envelope_size(state: Mapping[str, Any]) -> int:
    # The Server measures the snapshot bound with the same rule (WRK-R165).
    return json_byte_size({"apiVersion": API_VERSION, "state": state})


def _agent_state_snapshot(state: Mapping[str, Any]) -> AgentStateSnapshot:
    encoded = json.dumps(
        {"apiVersion": API_VERSION, "state": state},
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return AgentStateSnapshot.model_validate_json(encoded)
