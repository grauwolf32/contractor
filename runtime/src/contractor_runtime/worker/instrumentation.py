"""Single ADK instrumentation plugin for one allocation-local Worker."""

from __future__ import annotations

import asyncio
import contextlib
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol

from google.adk.plugins import BasePlugin

from contractor_runtime import threads
from contractor_runtime.adapters import RuntimeInstrumentation, RuntimeSpan
from contractor_runtime.adapters.content import capture_span_content
from contractor_runtime.adapters.genai import usage_attributes
from contractor_runtime.adapters.instrumentation import end_isolated_span, start_isolated_span
from contractor_runtime.contracts.artifacts import ArtifactRef
from contractor_runtime.contracts.compaction import WorkerCompactionProgress
from contractor_runtime.contracts.llm_cost import CostPhase
from contractor_runtime.core.diagnostics import phase as diagnostic_phase
from contractor_runtime.core.input_errors import ToolInputError
from contractor_runtime.core.tool_errors import ToolExecutionError, ToolResultDiagnostic
from contractor_runtime.core.worker_completion import TerminalWrite
from contractor_runtime.llm.image_parts import image_result_metadata
from contractor_runtime.llm.openai import GatewayModelError
from contractor_runtime.llm.response import (
    WorkerResponseRecovery,
    empty_stop_response,
    has_usable_content,
    model_response_failed,
    output_limit_reached,
)
from contractor_runtime.llm.usage import project_token_usage
from contractor_runtime.observations import WorkspaceToolObservation
from contractor_runtime.telemetry.invocations import InvocationMetricsReducer
from contractor_runtime.telemetry.metrics import (
    SAFE_ERROR_CODE,
    MetricsState,
    bind_tool_metric_correlation,
    reset_tool_metric_correlation,
    safe_error_code,
)
from contractor_runtime.toolsets.common.execution import WorkerExecutionState
from contractor_runtime.toolsets.common.operations import (
    Observation,
    ObservedResult,
    OperationSources,
    freeze_observation,
)
from contractor_runtime.worker.handoff import MAX_HANDOFF_CORRECTIONS, HandoffCorrection
from contractor_runtime.worker.observations import (
    WorkspaceObservationReducer,
    WorkspaceObservationSource,
)
from contractor_runtime.worker.state import InvocationPhase, WorkerStateStore


class InvocationBudget(Protocol):
    def before_model_call(self) -> None: ...

    def before_tool_call(self) -> None: ...

    def after_model_response(self, usage: Any | None, *, record_prompt: bool = True) -> None: ...

    def should_summarize(self) -> bool: ...

    def tool_limit_reached(self) -> bool: ...


class ToolHistory(Protocol):
    """Invocation-local history bookkeeping, independent of plugin locking."""

    def observe_event(self, event: Any) -> None: ...

    def admitted(self, tool_context: Any) -> None: ...

    def defer_question(self, tool_context: Any, operation: int) -> None: ...

    def reserve_action(self, tool_context: Any, *, recovering: bool) -> bool: ...

    async def completed(self, tool_context: Any, result: Any) -> None: ...

    async def failed(self, tool_context: Any, result: Any, *, cancelled: bool = False) -> None: ...


class CompactionTrigger(Protocol):
    generation: int
    restored_progress: WorkerCompactionProgress | None

    def should_compact(self, latest_prompt_tokens: int | None) -> bool: ...

    def after_main_response(self, latest_prompt_tokens: int | None) -> None: ...


class WorkerCompactionRequested(RuntimeError):
    """Safe control signal: the next main-model call crosses the boundary."""

    def __init__(self) -> None:
        super().__init__("Worker context compaction requested")


class WorkerCompletionRequested(RuntimeError):
    """The trusted collector is ready at a settled main-model boundary."""


class WorkerModelResponseError(RuntimeError):
    """A genuine error response must stop before ADK dispatches its tools."""

    def __init__(self) -> None:
        super().__init__("Worker model returned an error")


class WorkerSummarizationRequested(RuntimeError):
    """Content-free control signal used to unwind the normal ADK Runner."""

    def __init__(self) -> None:
        super().__init__("Worker terminal summarization requested")


@dataclass(slots=True)
class _PendingTool:
    correlation_id: str
    invocation_id: str
    name: str
    started_ns: int
    span: RuntimeSpan | None
    owner: Any
    ordinal: int
    operation_id: int
    started_at: str
    observation_cursor: int | None
    metric_token: Any
    known: bool
    error: Exception | None = None


class _RecordedToolFailure(RuntimeError):
    def __init__(self, code: str, *, retryable: bool) -> None:
        self.code = code
        self.retryable = retryable
        super().__init__("bounded Worker tool failure")


class WorkerInstrumentationPlugin(BasePlugin):
    """Own ADK callback correlation, budgets, telemetry and State publication."""

    def __init__(
        self,
        *,
        state: WorkerStateStore,
        execution: WorkerExecutionState,
        budget: Callable[[], InvocationBudget | None],
        instrumentation: RuntimeInstrumentation | None,
        model_alias: str,
        observe_artifacts: Callable[[Any, int], ArtifactRef | None],
        allowed_tool_names: frozenset[str],
        check_admission: Callable[[], None] | None = None,
        history: ToolHistory | None = None,
        private_conversation: bool = False,
        operation_sources: OperationSources | None = None,
        allocation_id: str = "",
        observation_private: tuple[str, ...] = (),
        workspace_observation_source: WorkspaceObservationSource | None = None,
        summarizer_enabled: bool = False,
        compaction: CompactionTrigger | None = None,
        completion_ready: Callable[[], Awaitable[bool]] | None = None,
        terminal_write: TerminalWrite | None = None,
        clock: Callable[[], float] = time.monotonic,
        compactor_model_alias: str | None = None,
        tool_rejected: Callable[[], None] | None = None,
        tool_settled: Callable[[Any, bool], None] | None = None,
    ) -> None:
        super().__init__(name="contractor_worker_instrumentation")
        self._tool_rejected = tool_rejected
        self._tool_settled = tool_settled
        self._state = state
        self._execution = execution
        self._metrics: MetricsState = state.metrics
        self._budget = budget
        self._instrumentation = instrumentation
        self._model_alias = model_alias
        self._observe_artifacts = observe_artifacts
        self._allowed_tool_names = frozenset(allowed_tool_names)
        self.correction_tool_ids: frozenset[int] | None = None
        self._check_admission = check_admission
        self._history = history
        self._private_conversation = private_conversation
        self._operations = operation_sources or OperationSources()
        self._allocation_id = allocation_id
        self._observation_private = observation_private
        self._workspace_observation_source = workspace_observation_source
        self._summarizer_enabled = summarizer_enabled
        self._recovery_batch = False
        self._response_recovery_used = False
        self._compaction = compaction
        self._completion_ready = completion_ready
        self._terminal_write = terminal_write
        self._single_call = False
        self._mixed_terminal = False
        self.handoff_correction: HandoffCorrection | None = None
        self.finalizing_handoff = False
        self._handoff_requested = False
        self.terminal_settled = False
        self.terminal_ref: ArtifactRef | None = None
        self._clock = clock
        self._compactor_model_alias = compactor_model_alias
        self._lock = asyncio.Lock()
        self._prepared: tuple[str, str, str] | None = None
        self._continuation: tuple[str, str] | None = None
        self._active_session_identity: tuple[Any, ...] | None = None
        self._active_invocation_id: str | None = None
        self._active_sdk_invocation_id: str | None = None
        self._used_sdk_invocation_ids: set[str] = set()
        self._invocation_metrics: InvocationMetricsReducer | None = None
        self._workspace_observations: WorkspaceObservationReducer | None = None
        self._pending_models: list[RuntimeSpan | None] = []
        self._model_observations: list[tuple[float, int, int]] = []
        self._pending_auxiliary_models: dict[str, RuntimeSpan | None] = {}
        self._auxiliary_started: dict[str, float] = {}
        self._pending_tools: dict[int, _PendingTool] = {}
        self._settling_tools: set[int] = set()
        self._next_tool_ordinal = 1
        self._projection_failed = False
        self._model_output_limited = False
        self._tool_cancellation_observed = False
        self._tool_execution_error_code: str | None = None
        self._closed = False

    def prepare_invocation(
        self, *, invocation_id: str, subtask_id: str, sdk_id: str | None = None
    ) -> None:
        if self._closed:
            raise RuntimeError("Worker instrumentation is closed")
        if self._prepared is not None or self._active_invocation_id is not None:
            raise RuntimeError("Worker instrumentation already has an invocation")
        self._projection_failed = False
        self._tool_cancellation_observed = False
        self._tool_execution_error_code = None
        self._single_call = False
        self._mixed_terminal = False
        self.handoff_correction = None
        self.finalizing_handoff = False
        self._handoff_requested = False
        self.terminal_settled = False
        self.terminal_ref = None
        self._prepared = (invocation_id, subtask_id, sdk_id or invocation_id)

    def prepare_continuation(self, *, invocation_id: str, sdk_invocation_id: str) -> None:
        """Authorize one more Runner turn of the active logical invocation.

        The Runtime completion boundary calls this only after the prior turn has
        settled. It grants no additional model/tool budget and does not begin a
        new invocation, clear observations or reset the reducer.
        """
        if (
            self._closed
            or self._active_invocation_id != invocation_id
            or self._prepared is not None
            or self._continuation is not None
            or self._pending_models
            or self._pending_auxiliary_models
            or self._pending_tools
            or self._settling_tools
            or not isinstance(sdk_invocation_id, str)
            or not sdk_invocation_id
            or sdk_invocation_id in self._used_sdk_invocation_ids
        ):
            raise RuntimeError("Worker instrumentation cannot continue this invocation")
        self._admit_call()
        self._continuation = (invocation_id, sdk_invocation_id)

    def consume_response_recovery(self) -> bool:
        """Consume recovery after the Runner joins; only a usable main reply renews it."""
        if self._response_recovery_used:
            return False
        self._response_recovery_used = True
        return True

    async def before_run_callback(self, *, invocation_context: Any) -> None:
        async with self._lock:
            if self._continuation is not None:
                if (
                    self._continuation[1] != invocation_context.invocation_id
                    or not self._is_active(self._continuation[0])
                    or self._active_session_identity != _session_identity(invocation_context)
                ):
                    raise RuntimeError("Worker instrumentation continuation is stale")
                self._execution.check()
                self._model_output_limited = False
                self._tool_cancellation_observed = False
                self._active_sdk_invocation_id = self._continuation[1]
                self._used_sdk_invocation_ids.add(self._continuation[1])
                self._continuation = None
                _install_session_snapshot(invocation_context, await self._state.snapshot())
                return
        workspace_observations: WorkspaceObservationReducer | None = None
        workspace_projection_failed = False
        source = self._workspace_observation_source
        if source is not None:
            try:
                metadata = await source.observation_metadata()
                workspace_observations = WorkspaceObservationReducer.from_metadata(metadata)
            except asyncio.CancelledError:
                raise
            except Exception:
                workspace_projection_failed = True
        async with self._lock:
            prepared = self._prepared
            if prepared is None or prepared[2] != invocation_context.invocation_id:
                raise RuntimeError("Worker instrumentation invocation is not prepared")
            self._prepared = None
            self._response_recovery_used = False
            self._recovery_batch = False
            self._model_output_limited = False
            self._tool_cancellation_observed = False
            self._active_invocation_id = prepared[0]
            self._active_sdk_invocation_id = invocation_context.invocation_id
            self._used_sdk_invocation_ids = {invocation_context.invocation_id}
            self._active_session_identity = _session_identity(invocation_context)
            self._invocation_metrics = InvocationMetricsReducer()
            self._workspace_observations = workspace_observations
            self._projection_failed = self._projection_failed or workspace_projection_failed
            self._pending_models.clear()
            self._model_observations.clear()
            self._pending_auxiliary_models.clear()
            self._auxiliary_started.clear()
            self._pending_tools.clear()
            self._next_tool_ordinal = 1
            snapshot = await self._state.begin_invocation(
                invocation_id=prepared[0],
                subtask_id=prepared[1],
                metrics=self._invocation_metrics.snapshot(),
                workspace=self._workspace_snapshot(),
                summarizer_enabled=self._summarizer_enabled,
                compaction_enabled=self._compaction is not None,
                restored_progress=self._compaction.restored_progress if self._compaction else None,
            )
            _install_session_snapshot(invocation_context, snapshot)

    @property
    def model_phase(self) -> CostPhase:
        return "finalization" if self.finalizing_handoff else "main"

    async def before_model_callback(self, *, callback_context: Any, llm_request: Any) -> None:
        del llm_request
        async with self._lock:
            self._require_sdk_context(callback_context)
            self._admit_call()
            if self._pending_tools or self._settling_tools:
                raise RuntimeError("Worker model call overlapped unfinished tools")
            if self.terminal_settled or (
                self._completion_ready is not None and await self._completion_ready()
            ):
                # Only the completion owner decides readiness. The Runner is
                # joined before Runtime enters its ordinary publication path.
                raise WorkerCompletionRequested()
            budget = self._budget()
            if self.finalizing_handoff:
                if self._handoff_requested:
                    raise WorkerModelResponseError()
                if budget is not None:
                    # A decision is useless if the writer cannot be admitted.
                    budget.require_tool_capacity()
                self._handoff_requested = True
            if budget is not None and (
                budget.should_summarize()
                or (self._summarizer_enabled and budget.tool_limit_reached())
            ):
                if self._pending_tools:
                    raise RuntimeError("Worker model call overlapped unfinished tools")
                snapshot = await self._state.request_summarization(
                    invocation_id=self._require_logical_invocation_id()
                )
                _install_session_snapshot(callback_context, snapshot)
                raise WorkerSummarizationRequested()
            if (
                budget is not None
                and self._compaction is not None
                and not self.finalizing_handoff
                and (
                    budget.model_limit_reached()
                    or budget.tool_limit_reached()
                    or self._compaction.should_compact(budget.latest_prompt_tokens)
                )
            ):
                # Raised before charging: the boundary call never starts.
                raise WorkerCompactionRequested()
            if budget is not None:
                budget.before_model_call()
            reducer = self._require_reducer()
            self._operations.begin_response()
            self._metrics.record_model_call(phase=self.model_phase)
            reducer.record_model_call()
            self._pending_models.append(
                start_isolated_span(
                    self._instrumentation,
                    "contractor.worker.model",
                    {
                        "operation.kind": "model",
                        "model.alias": self._model_alias,
                        "model.phase": self.model_phase,
                    },
                )
            )
            self._model_observations.append(
                (
                    self._clock(),
                    self._compaction.generation if self._compaction is not None else 0,
                    self._metrics.llm_cost.attempt_count(),
                )
            )
            await self._publish_locked(callback_context)

    def capture_model_input(self, content: Callable[[], dict[str, Any]]) -> None:
        if self._pending_models and not self._private_conversation:
            capture_span_content(self._pending_models[0], input=content)

    def capture_model_finish_reason(self, reason: str, *, known: bool) -> None:
        if self._pending_models:
            capture = getattr(self._pending_models[0], "capture_finish_reason", None)
            if callable(capture):
                capture(reason, known=known)

    async def after_model_callback(self, *, callback_context: Any, llm_response: Any) -> None:
        async with self._lock:
            self._require_sdk_context(callback_context)
            if not self._pending_models:
                return
            content = getattr(llm_response, "content", None)
            calls = [
                part.function_call.name
                for part in getattr(content, "parts", None) or ()
                if getattr(part, "function_call", None) is not None
            ]
            if self._terminal_write is not None:
                self._single_call = len(calls) == 1
                self._mixed_terminal = len(calls) > 1 and any(
                    name in self._terminal_write.action_names
                    or name in self._terminal_write.writer_names
                    for name in calls
                )
            for part in getattr(content, "parts", None) or ():
                function_call = getattr(part, "function_call", None)
                if function_call is not None and not function_call.id:
                    function_call.id = f"contractor-tool-{uuid.uuid4().hex}"
            span = self._pending_models.pop(0)
            response_generation, before = self._finish_main_observation()
            usage = llm_response.usage_metadata
            if not self._private_conversation:
                capture_span_content(span, output=lambda: llm_response.content)
            with diagnostic_phase("usage_recording"):
                self._metrics.record_model_usage(usage, phase=self.model_phase)
                self._require_reducer().record_model_usage(usage)
            attributes = usage_attributes(usage)
            charge = self._metrics.llm_cost.single_charge_since(before, self.model_phase)
            if charge is not None:
                attributes["contractor.cost.source"], attributes["contractor.cost.usd"] = charge
            limited = output_limit_reached(llm_response)
            empty = empty_stop_response(llm_response)
            failure = (
                WorkerModelResponseError()
                if model_response_failed(llm_response) or (self.finalizing_handoff and calls)
                else None
            )
            self._model_output_limited = self._model_output_limited or limited
            if limited:
                attributes["error.type"] = "OutputTokenLimitExceeded"
            elif empty:
                attributes["error.type"] = "EmptyModelResponse"
                self._metrics.record_model_error(WorkerResponseRecovery("empty"))
                self._require_reducer().record_model_error()
            elif failure is not None:
                attributes["error.type"] = type(failure).__name__
                self._metrics.record_model_error(failure)
                self._require_reducer().record_model_error()
            end_isolated_span(
                span,
                outcome="failed" if limited or empty or failure is not None else "succeeded",
                attributes=attributes,
            )
            try:
                budget = self._budget()
                if budget is not None:
                    budget.after_model_response(usage)
                if limited:
                    raise WorkerResponseRecovery("length")
                if empty:
                    raise WorkerResponseRecovery("empty")
                if (
                    failure is None
                    and not getattr(llm_response, "partial", False)
                    and has_usable_content(llm_response)
                ):
                    self._recovery_batch = self._response_recovery_used
                    self._response_recovery_used = False
                if (
                    budget is not None
                    and self._compaction is not None
                    and failure is None
                    and not self.finalizing_handoff
                ):
                    # Stops before this response's tools are dispatched.
                    self._compaction.after_main_response(budget.latest_prompt_tokens)
                if failure is not None:
                    # This callback sees actual model responses, unlike ADK's
                    # generic error events for exceptions from owned callbacks.
                    # Unwind before ADK can execute any call in this response.
                    raise failure
            finally:
                await self._publish_locked(
                    callback_context,
                    compaction_prompt=(
                        response_generation,
                        project_token_usage(usage).prompt_tokens,
                    )
                    if self._compaction is not None and response_generation > 0
                    else None,
                )

    async def on_model_error_callback(
        self,
        *,
        callback_context: Any,
        llm_request: Any,
        error: BaseException,
    ) -> None:
        del llm_request
        async with self._lock:
            self._require_sdk_context(callback_context)
            if not self._pending_models:
                return
            span = self._pending_models.pop(0)
            response_generation, _ = self._finish_main_observation()
            if isinstance(error, asyncio.CancelledError):
                # ADK now notifies model-error callbacks on cancellation too.
                # Settle it here once, preserving the cancellation outcome that
                # complete_invocation used to record for a pending model span.
                end_isolated_span(span, outcome="cancelled")
                await self._publish_locked(callback_context)
                return
            compaction_prompt = None
            try:
                received, usage = _rejected_response_usage(error)
                end_isolated_span(
                    span,
                    outcome="failed",
                    attributes={
                        "error.type": span_error_type(error),
                        **usage_attributes(usage),
                    },
                )
                self._metrics.record_model_error(error)
                self._require_reducer().record_model_error()
                if received:
                    self._record_spent_usage_locked(usage, phase=self.model_phase)
                    if self._compaction is not None and response_generation > 0:
                        compaction_prompt = (
                            response_generation,
                            project_token_usage(usage).prompt_tokens,
                        )
            finally:
                await self._publish_locked(callback_context, compaction_prompt=compaction_prompt)

        if isinstance(error, GatewayModelError) and error.empty_stop:
            raise WorkerResponseRecovery("empty") from None

    async def before_context_compactor_call(self, *, invocation_id: str) -> None:
        """Account one compactor call in the owning invocation (WRK-R186)."""

        phase = "compaction"
        async with self._lock:
            if not self._is_active(invocation_id):
                raise RuntimeError("Worker auxiliary model invocation is stale")
            self._admit_call()
            if phase in self._pending_auxiliary_models:
                raise RuntimeError("Worker auxiliary phase already has a model call")
            budget = self._budget()
            if budget is not None:
                if self._compaction is not None:
                    budget.before_compactor_call()
                else:
                    budget.before_model_call()
            self._metrics.record_model_call(phase=phase)
            self._require_reducer().record_model_call()
            self._auxiliary_started[phase] = self._clock()
            self._pending_auxiliary_models[phase] = start_isolated_span(
                self._instrumentation,
                "contractor.worker.model",
                {
                    "operation.kind": "model",
                    **(
                        {"model.alias": self._compactor_model_alias}
                        if self._compactor_model_alias is not None
                        else {}
                    ),
                    "model.phase": phase,
                },
            )
            try:
                await self._publish_locked(None)
            except asyncio.CancelledError:
                # Before-call has not returned ownership to the compactor yet.
                # Close its partial registration under this lock, without another
                # publication/await that cancellation could interrupt again.
                span = self._pending_auxiliary_models.pop(phase)
                self._finish_auxiliary_observation(phase)
                end_isolated_span(span, outcome="cancelled", attributes={"model.phase": phase})
                raise

    async def after_context_compactor_call(self, *, invocation_id: str, usage: Any | None) -> None:
        phase = "compaction"
        async with self._lock:
            if not self._is_active(invocation_id) or phase not in self._pending_auxiliary_models:
                raise RuntimeError("Worker auxiliary model completion is stale")
            span = self._pending_auxiliary_models.pop(phase)
            self._finish_auxiliary_observation(phase)
            with diagnostic_phase("usage_recording"):
                self._metrics.record_model_usage(usage, phase=phase)
                self._require_reducer().record_model_usage(usage)
            end_isolated_span(
                span,
                outcome="succeeded",
                attributes={"model.phase": phase, **usage_attributes(usage)},
            )
            try:
                budget = self._budget()
                if budget is not None:
                    # Auxiliary usage never replaces the main prompt measurement.
                    budget.after_model_response(usage, record_prompt=False)
            finally:
                await self._publish_locked(None)

    async def on_context_compactor_error(self, *, invocation_id: str, error: BaseException) -> None:
        phase = "compaction"
        async with self._lock:
            if not self._is_active(invocation_id) or phase not in self._pending_auxiliary_models:
                return
            span = self._pending_auxiliary_models.pop(phase)
            self._finish_auxiliary_observation(phase)
            try:
                if isinstance(error, asyncio.CancelledError):
                    end_isolated_span(span, outcome="cancelled", attributes={"model.phase": phase})
                else:
                    safe_error = (
                        error if isinstance(error, Exception) else RuntimeError("model failed")
                    )
                    received, usage = _rejected_response_usage(safe_error)
                    end_isolated_span(
                        span,
                        outcome="failed",
                        attributes={
                            "error.type": span_error_type(safe_error),
                            "model.phase": phase,
                            **usage_attributes(usage),
                        },
                    )
                    self._metrics.record_model_error(safe_error)
                    self._require_reducer().record_model_error()
                    if received:
                        self._record_spent_usage_locked(usage, phase=phase)
            finally:
                await self._publish_locked(None)

    async def on_event_callback(self, *, invocation_context: Any, event: Any) -> None:
        async with self._lock:
            self._require_sdk_context(invocation_context)
            if self._history is not None:
                self._history.observe_event(event)

    def logical_invocation_id_for_tool(self, tool_context: Any) -> str:
        """Resolve one native tool context to its active Contractor invocation."""

        self._require_sdk_context(tool_context)
        return self._require_logical_invocation_id()

    async def before_tool_callback(
        self,
        *,
        tool: Any,
        tool_args: dict[str, Any],
        tool_context: Any,
    ) -> dict[str, Any] | None:
        async with self._lock:
            self._require_sdk_context(tool_context)
            self._admit_call()
            if self.correction_tool_ids is not None and id(tool) not in self.correction_tool_ids:
                return {
                    "ok": False,
                    "error": {
                        "code": "tool_call_not_executed",
                        "message": "Only artifact correction tools are available.",
                        "retryable": False,
                    },
                }
            if id(tool_context) in self._pending_tools or id(tool_context) in self._settling_tools:
                raise RuntimeError("Worker tool callback was already admitted")
            budget = self._budget()
            if budget is not None:
                if (
                    self._summarizer_enabled or self._compaction is not None
                ) and budget.tool_limit_reached():
                    # Answer overflow without cancelling admitted parallel siblings.
                    # ADK persists this response before the next model boundary.
                    return {
                        "ok": False,
                        "error": {
                            "code": "tool_call_not_executed",
                            "message": "Tool-call limit reached; context management is required.",
                            "retryable": True,
                        },
                    }
                budget.before_tool_call()
            invocation_id = self._require_logical_invocation_id()
            owner = getattr(tool, "func", tool)
            raw_name = getattr(tool, "name", None)
            known = isinstance(raw_name, str) and raw_name in self._allowed_tool_names
            name = raw_name if known else "unknown_tool"
            ordinal = self._next_tool_ordinal
            self._next_tool_ordinal += 1
            correlation_id = f"{invocation_id}:tool:{ordinal}"
            metric_token = bind_tool_metric_correlation(correlation_id)
            cursor = getattr(owner, "artifact_observation_cursor", None) if known else None
            # Allocation and invocation metrics use the same selected operation.
            # Traces retain the specific function called by the model.
            operation = getattr(owner, "operation_tool_name", name) if known else name
            pending = _PendingTool(
                correlation_id=correlation_id,
                invocation_id=invocation_id,
                name=operation if operation in self._allowed_tool_names else name,
                started_ns=time.perf_counter_ns(),
                started_at=datetime.now(UTC).isoformat(),
                span=start_isolated_span(
                    self._instrumentation,
                    "contractor.worker.tool",
                    {"operation.kind": "tool", "tool.name": name},
                ),
                owner=owner,
                ordinal=ordinal,
                operation_id=self._operations.admit(),
                observation_cursor=cursor if type(cursor) is int and cursor >= 0 else None,
                metric_token=metric_token,
                known=known,
            )
            self._pending_tools[id(tool_context)] = pending
            if self._history is not None:
                self._history.admitted(tool_context)
            if known and not self._private_conversation:
                capture_span_content(pending.span, input=lambda: tool_args)
            rejection = None
            validators = (owner, tool) if tool is not owner else (owner,)
            for validator in validators if known else ():
                raw_argument_error = getattr(validator, "contractor_raw_argument_error", None)
                if not callable(raw_argument_error):
                    continue
                try:
                    rejection = raw_argument_error(tool_args)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    rejection = _RecordedToolFailure(
                        "tool_argument_validation_failed", retryable=False
                    )
                if rejection is not None and not isinstance(rejection, Exception):
                    rejection = _RecordedToolFailure(
                        "tool_argument_validation_failed", retryable=False
                    )
                if rejection is not None:
                    break
            if (
                self._terminal_write is not None
                and getattr(owner, "terminal_write", None) is self._terminal_write
            ):
                if not self._single_call or self.terminal_settled:
                    rejection = ToolInputError("Submit the terminal write alone in one tool call.")
                self._single_call = False
            if self._mixed_terminal:
                # Reject every sibling, irrespective of ADK scheduling order.
                rejection = ToolInputError("Submit a handoff alone in one tool call.")
            if rejection is not None:
                pending.error = rejection
                if self._tool_rejected is not None:
                    self._tool_rejected()
            await self._publish_locked(tool_context)
            if rejection is not None:
                return _safe_tool_response(pending.name, rejection)
            if (
                self._history is not None
                and known
                and not self._history.reserve_action(tool_context, recovering=self._recovery_batch)
            ):
                if self._tool_rejected is not None:
                    self._tool_rejected()
                return {
                    "ok": False,
                    "error": {
                        "code": "tool_call_not_executed",
                        "message": "Duplicate on recovery. Use the prior result.",
                        "retryable": False,
                    },
                }
            return None

    async def after_tool_callback(
        self,
        *,
        tool: Any,
        tool_args: dict[str, Any],
        tool_context: Any,
        result: Any,
    ) -> dict[str, Any] | None:
        del tool
        async with self._lock:
            self._require_sdk_context(tool_context)
            pending = self._pending_tools.pop(id(tool_context), None)
            if pending is None:
                return
            self._settling_tools.add(id(tool_context))
        observation = None
        try:
            if (
                pending.known
                and pending.error is None
                and isinstance(result, ObservedResult)
                and not _result_is_failure(result)
            ):
                observation = await threads.to_thread_until_done(
                    freeze_observation,
                    result,
                    pending.name,
                    pending.operation_id,
                    pending.invocation_id,
                    self._allocation_id,
                    pending.started_at,
                    (time.perf_counter_ns() - pending.started_ns) // 1000,
                    self._observation_private,
                    name="worker-freeze-observation",
                )
            # Feed the exact same public response to ADK and interrupted history.
            response = dict(result) if isinstance(result, dict) else {"result": result}
            response["operationId"] = pending.operation_id
            # Large result copies belong to the history owner. Its asynchronous
            # serialization must never hold the plugin's accounting lock.
            if self._history is not None:
                if (
                    self._private_conversation
                    and pending.name == "ask_human"
                    and result is None
                    and pending.error is None
                ):
                    self._history.defer_question(tool_context, pending.operation_id)
                    return None
                await self._history.completed(tool_context, response)
        finally:
            async with self._lock:
                self._settling_tools.discard(id(tool_context))
                failed = pending.error is not None or _result_is_failure(result)
                if pending.error is None and isinstance(result, dict):
                    detail = result.get("error")
                    if isinstance(detail, dict) and isinstance(detail.get("code"), str):
                        pending.error = _RecordedToolFailure(
                            detail["code"]
                            if SAFE_ERROR_CODE.fullmatch(detail["code"])
                            else "tool_failed",
                            retryable=bool(detail.get("retryable")),
                        )
                if pending.known and not self._private_conversation:
                    capture_span_content(
                        pending.span, output=lambda: image_result_metadata(result, replay=False)
                    )
                await self._finish_tool_locked(
                    pending,
                    failed=failed,
                    error=pending.error,
                    callback_context=tool_context,
                    tool_args=tool_args,
                    result=result,
                    observation=observation,
                )
        return response

    async def on_tool_error_callback(
        self,
        *,
        tool: Any,
        tool_args: dict[str, Any],
        tool_context: Any,
        error: BaseException,
    ) -> dict[str, Any]:
        del tool_args
        cancelled = isinstance(error, asyncio.CancelledError)
        safe_error = (
            _RecordedToolFailure("tool_call_cancelled", retryable=True)
            if cancelled
            else error
            if isinstance(error, Exception)
            else RuntimeError("tool failed")
        )
        async with self._lock:
            self._require_sdk_context(tool_context)
            if cancelled:
                self._tool_cancellation_observed = True
            if isinstance(safe_error, ToolExecutionError):
                # Keep only the safe code, never a private transport traceback.
                # ADK cancels sibling tools after this callback raises; those
                # secondary cancellations must not replace the owning failure.
                self._tool_execution_error_code = self._tool_execution_error_code or safe_error.code
            pending = self._pending_tools.pop(id(tool_context), None)
            if pending is None:
                # A duplicate/error cleanup callback cannot create another
                # semantic attempt, metric or span after its owner settled.
                if cancelled or isinstance(safe_error, ToolExecutionError):
                    raise error
                raw_name = getattr(tool, "name", None)
                known = isinstance(raw_name, str) and raw_name in self._allowed_tool_names
                name = raw_name if known else "unknown_tool"
                return _safe_tool_response(name, safe_error)
            pending.error = safe_error
            response = _safe_tool_response(pending.name, safe_error)
            response["operationId"] = pending.operation_id
            self._settling_tools.add(id(tool_context))
        try:
            if self._history is not None:
                await self._history.failed(tool_context, response, cancelled=cancelled)
        except (asyncio.CancelledError, Exception):
            if not cancelled:
                raise
            # Cancellation owns this outcome. The history owner retains the
            # admitted call for conservative sealing when its cleanup fails;
            # neither a cleanup exception nor a second cancellation recovers it.
        finally:
            async with self._lock:
                self._settling_tools.discard(id(tool_context))
                await self._finish_tool_locked(
                    pending,
                    failed=True,
                    error=safe_error,
                    callback_context=tool_context,
                    tool_args=None,
                    result=None,
                    cancelled=cancelled,
                )
        if cancelled or isinstance(safe_error, ToolExecutionError):
            raise error
        return response

    def _record_spent_usage_locked(self, usage: Any | None, *, phase: CostPhase = "main") -> None:
        """Account a Gateway response that was received but rejected.

        The provider already spent these tokens, exactly as for an accepted
        response; the budget may therefore report exhaustion.
        """
        with diagnostic_phase("usage_recording"):
            self._metrics.record_model_usage(usage, phase=phase)
            self._require_reducer().record_model_usage(usage)
        budget = self._budget()
        if budget is not None:
            budget.after_model_response(usage, record_prompt=phase == "main")

    def _finish_main_observation(self) -> tuple[int, int]:
        started, generation, before = self._model_observations.pop(0)
        self._metrics.record_model_duration(
            self.model_phase, int(max(0, self._clock() - started) * 1000)
        )
        return generation, before

    def _finish_auxiliary_observation(self, phase: str) -> None:
        started = self._auxiliary_started.pop(phase)
        self._metrics.record_model_duration(phase, int(max(0, self._clock() - started) * 1000))

    async def record_unhandled_model_error(self, error: Exception) -> None:
        async with self._lock:
            if self._active_invocation_id is None:
                self._metrics.record_model_error(error)
                await self._state.sync_metrics()
                return
            self._metrics.record_model_error(error)
            self._require_reducer().record_model_error()
            await self._publish_locked(None)

    async def complete_invocation(
        self, *, invocation_id: str, phase: InvocationPhase
    ) -> dict[str, Any] | None:
        async with self._lock:
            if self._active_invocation_id is None:
                if self._prepared is not None and self._prepared[0] == invocation_id:
                    self._prepared = None
                return None
            if not self._is_active(invocation_id):
                raise RuntimeError("Worker instrumentation completion is stale")
            if self._settling_tools:
                raise RuntimeError("Worker tool history is still settling")
            while self._pending_models:
                self._finish_main_observation()
                end_isolated_span(self._pending_models.pop(0), outcome="cancelled")
            for auxiliary_phase, span in tuple(self._pending_auxiliary_models.items()):
                self._pending_auxiliary_models.pop(auxiliary_phase, None)
                self._finish_auxiliary_observation(auxiliary_phase)
                end_isolated_span(
                    span, outcome="cancelled", attributes={"model.phase": auxiliary_phase}
                )
            for key, pending in tuple(self._pending_tools.items()):
                self._pending_tools.pop(key, None)
                await self._finish_tool_locked(
                    pending,
                    failed=True,
                    error=_RecordedToolFailure("tool_call_cancelled", retryable=True),
                    callback_context=None,
                    tool_args=None,
                    result=None,
                    cancelled=True,
                )
            snapshot = await self._state.complete_invocation(
                invocation_id=invocation_id,
                phase=phase,
                metrics=self._require_reducer().snapshot(),
                workspace=self._workspace_snapshot(),
            )
            self._active_invocation_id = None
            self._active_sdk_invocation_id = None
            self._used_sdk_invocation_ids.clear()
            self._active_session_identity = None
            self._continuation = None
            self.terminal_ref = None
            self.terminal_settled = False
            self._invocation_metrics = None
            self._workspace_observations = None
            return snapshot

    async def record_completion(self, value) -> None:
        """Publish programmatic phase facts without model/tool accounting."""
        async with self._lock:
            self._metrics.record_completion(value)
            await self._state.sync_metrics()

    async def close(self) -> None:
        async with self._lock:
            if self._closed:
                return
            if self._settling_tools:
                raise RuntimeError("Worker tool history is still settling")
            self._closed = True
            self._prepared = None
            self._continuation = None
            while self._pending_models:
                self._finish_main_observation()
                end_isolated_span(self._pending_models.pop(0), outcome="cancelled")
            for auxiliary_phase, span in tuple(self._pending_auxiliary_models.items()):
                self._pending_auxiliary_models.pop(auxiliary_phase, None)
                self._finish_auxiliary_observation(auxiliary_phase)
                end_isolated_span(
                    span, outcome="cancelled", attributes={"model.phase": auxiliary_phase}
                )
            for pending in self._pending_tools.values():
                # A tool still running when the Worker closes was cancelled; the
                # allocation report records it like any other tool call.
                self._record_tool_metric_locked(
                    pending,
                    failed=True,
                    error=_RecordedToolFailure("tool_call_cancelled", retryable=True),
                )
                end_isolated_span(pending.span, outcome="cancelled")
                self._metrics.release_tool_correlation(pending.correlation_id)
                with contextlib.suppress(RuntimeError, ValueError):
                    reset_tool_metric_correlation(pending.metric_token)
            self._pending_tools.clear()
            self._active_invocation_id = None
            self._active_sdk_invocation_id = None
            self._used_sdk_invocation_ids.clear()
            self._active_session_identity = None
            self._continuation = None
            self.terminal_ref = None
            self.terminal_settled = False
            self._invocation_metrics = None
            self._workspace_observations = None

    @property
    def tool_cancellation_observed(self) -> bool:
        """An authorized native tool callback observed cancellation in this turn."""
        return self._tool_cancellation_observed

    @property
    def tool_execution_error_code(self) -> str | None:
        """Fatal code observed in this invocation, independent of sibling cancellation."""
        return self._tool_execution_error_code

    @property
    def model_output_limited(self) -> bool:
        """Remember a limited response even when ADK emits no corresponding event."""
        return self._model_output_limited

    @property
    def projection_failed(self) -> bool:
        return self._projection_failed

    def confirm_terminal_write(self, observed: ArtifactRef | None, result: Any) -> None:
        self.terminal_settled = True
        if (
            observed is not None
            and isinstance(result, Mapping)
            and result.get("artifact") == observed.model_dump(by_alias=True)
        ):
            self.terminal_ref = observed

    def prepare_handoff_correction(self, correction: HandoffCorrection) -> None:
        previous = self.handoff_correction
        if (
            not self.finalizing_handoff
            or not self._handoff_requested
            or self.terminal_settled
            or correction.attempt != (previous.attempt + 1 if previous else 1)
            or correction.attempt > MAX_HANDOFF_CORRECTIONS
        ):
            raise RuntimeError("Unexpected handoff correction")
        self.handoff_correction = correction
        self._handoff_requested = False

    async def publish_handoff(self, owner: Any, name: str, args: dict[str, str]) -> None:
        """Run the same prepared writer after the tool-free Runner turn has joined."""
        if (
            not self.finalizing_handoff
            or not self._handoff_requested
            or self.terminal_settled
            or self._terminal_write is None
            or owner.terminal_write is not self._terminal_write
            or name not in self._terminal_write.action_names
        ):
            raise RuntimeError("Unexpected handoff publication")
        self._admit_call()
        budget = self._budget()
        if budget is not None:
            budget.before_tool_call()
        cursor = owner.artifact_observation_cursor
        failed = True
        try:
            result = await owner(name, args)
            failed = False
            self.confirm_terminal_write(self._observe_artifacts(owner, cursor), result)
        finally:
            self._require_reducer().record_tool_call(owner.name, failed=failed)

    async def _finish_tool_locked(
        self,
        pending: _PendingTool,
        *,
        failed: bool,
        error: Exception | None,
        callback_context: Any | None,
        tool_args: Mapping[str, Any] | None,
        result: Any,
        observation: Observation | None = None,
        cancelled: bool = False,
    ) -> None:
        failed = self._record_tool_metric_locked(pending, failed=failed, error=error) or failed
        self._require_reducer().record_tool_call(pending.name, failed=failed)
        if self._tool_settled is not None and callback_context is not None:
            self._tool_settled(callback_context, failed)
        if not failed and observation is not None:
            self._operations.remember(pending.operation_id, observation)
        observed = None
        if not failed and pending.observation_cursor is not None:
            try:
                observed = self._observe_artifacts(pending.owner, pending.observation_cursor)
            except Exception:
                self._projection_failed = True
        if (
            not failed
            and pending.known
            and self._terminal_write is not None
            and getattr(pending.owner, "terminal_write", None) is self._terminal_write
        ):
            # Never repeat a successful write to repair its own receipt. A missing
            # or inconsistent revision fails closed after the Runner has joined.
            self.confirm_terminal_write(observed, result)
            if self.terminal_ref is not None:
                # A confirmed terminal response is already final in ADK. Keep
                # the pre-model guard for a missing receipt or SDK continuation.
                callback_context.actions.skip_summarization = True
        if not failed:
            extractor = getattr(pending.owner, "contractor_observation", None)
            workspace = self._workspace_observations
            if callable(extractor) and workspace is not None:
                try:
                    observation = extractor(tool_args or {}, result)
                    if observation is not None:
                        if not isinstance(observation, WorkspaceToolObservation):
                            raise TypeError("tool returned an invalid workspace observation")
                        workspace.record(observation, ordinal=pending.ordinal)
                except Exception:
                    workspace.mark_incomplete()
                    self._projection_failed = True
        end_isolated_span(
            pending.span,
            outcome="cancelled" if cancelled else "failed" if failed else "succeeded",
            attributes=(
                {"error.type": span_error_type(error), "error.code": safe_error_code(error)}
                if failed and error is not None
                else None
            ),
        )
        self._metrics.release_tool_correlation(pending.correlation_id)
        # Parallel ADK tool callbacks may finish in a copied task context. A
        # token can only be reset in the context that created it; when this is
        # that context we clear it, otherwise the short-lived task owns it.
        with contextlib.suppress(RuntimeError, ValueError):
            reset_tool_metric_correlation(pending.metric_token)
        await self._publish_locked(callback_context)

    def _record_tool_metric_locked(
        self, pending: _PendingTool, *, failed: bool, error: Exception | None
    ) -> bool:
        """Record one allocation tool call unless the tool recorded it itself.

        Returns whether the recorded call failed.
        """

        recorded_failure = self._metrics.correlated_tool_outcome(pending.correlation_id)
        if recorded_failure is not None:
            return recorded_failure
        bounded_error: Exception | None = None
        if failed:
            bounded_error = _RecordedToolFailure(
                safe_error_code(error),
                retryable=bool(getattr(error, "retryable", False)),
            )
        token = bind_tool_metric_correlation(pending.correlation_id)
        try:
            self._metrics.record_tool_call(
                pending.name,
                arguments={},
                error=bounded_error,
                duration_ms=max(
                    0,
                    int((time.perf_counter_ns() - pending.started_ns) / 1_000_000),
                ),
            )
        finally:
            reset_tool_metric_correlation(token)
        return failed

    async def _publish_locked(
        self,
        callback_context: Any | None,
        *,
        compaction_prompt: tuple[int, int | None] | None = None,
    ) -> None:
        active = self._active_invocation_id
        reducer = self._invocation_metrics
        if active is None or reducer is None:
            return
        session_state = _session_state(callback_context)
        try:
            snapshot = await self._state.publish_invocation_metrics(
                return_snapshot=session_state is not None,
                invocation_id=active,
                metrics=reducer.snapshot(),
                workspace=self._workspace_snapshot(),
                compaction_prompt=compaction_prompt,
            )
        except Exception:
            # Optional live projection cannot change a tool/model result. The
            # allocation report reducer remains authoritative and a later
            # lifecycle publication may recover.
            self._projection_failed = True
            return
        if session_state is not None and snapshot is not None:
            session_state["contractor"] = snapshot

    def _is_active(self, invocation_id: str) -> bool:
        return self._active_invocation_id == invocation_id

    def _is_active_sdk_context(self, context: Any) -> bool:
        return (
            self._active_invocation_id is not None
            and self._continuation is None
            and self._active_sdk_invocation_id == getattr(context, "invocation_id", None)
            and self._active_session_identity == _session_identity(context)
        )

    def _require_sdk_context(self, context: Any) -> None:
        if not self._is_active_sdk_context(context):
            raise RuntimeError("Worker SDK callback is stale or belongs to another session")

    def _require_logical_invocation_id(self) -> str:
        invocation_id = self._active_invocation_id
        if invocation_id is None:
            raise RuntimeError("Worker invocation is unavailable")
        return invocation_id

    def _admit_call(self) -> None:
        self._execution.check()
        if self._check_admission is not None:
            self._check_admission()

    def _require_reducer(self) -> InvocationMetricsReducer:
        reducer = self._invocation_metrics
        if reducer is None:
            raise RuntimeError("Worker invocation metrics are unavailable")
        return reducer

    def _workspace_snapshot(self) -> dict[str, Any] | None:
        reducer = self._workspace_observations
        return reducer.snapshot() if reducer is not None else None


def _session_identity(context: Any) -> tuple[Any, ...]:
    session = getattr(context, "session", None)
    identifier = getattr(session, "id", None)
    if identifier is None:
        return (id(session),)
    return (getattr(session, "app_name", None), getattr(session, "user_id", None), identifier)


def _session_state(context: Any | None) -> dict[str, Any] | None:
    state = getattr(getattr(context, "session", None), "state", None)
    return state if isinstance(state, dict) else None


def _install_session_snapshot(context: Any | None, snapshot: dict[str, Any]) -> None:
    state = _session_state(context)
    if state is not None:
        state["contractor"] = snapshot


def _safe_tool_response(tool_name: str, error: Exception) -> dict[str, Any]:
    message = (
        error.diagnostic_message
        if isinstance(error, ToolInputError | ToolResultDiagnostic)
        else f"{tool_name} failed ({type(error).__name__})"
    )
    response = {
        "ok": False,
        "error": {
            "code": safe_error_code(error),
            "message": message.encode("utf-8", errors="replace")[:512].decode(
                "utf-8", errors="ignore"
            ),
            "retryable": bool(getattr(error, "retryable", False)),
        },
    }
    if isinstance(error, ToolResultDiagnostic):
        response["error"].update(error.model_details)
    return response


def _result_is_failure(result: Any) -> bool:
    return isinstance(result, Mapping) and (
        result.get("ok") is False
        or isinstance(result.get("error_code"), str)
        or isinstance(result.get("error"), str | Mapping)
    )


def span_error_type(error: Exception) -> str:
    """The ``error.type`` span attribute: a safe provider type or the class name."""

    error_type = getattr(error, "provider_error_type", type(error).__name__)
    if not isinstance(error_type, str) or SAFE_ERROR_CODE.fullmatch(error_type) is None:
        return type(error).__name__
    return error_type


def _rejected_response_usage(error: BaseException) -> tuple[bool, Any | None]:
    """Return whether a model error carries a received response and its usage."""

    if getattr(error, "response_received", False) is not True:
        return False, None
    return True, getattr(error, "usage_metadata", None)
