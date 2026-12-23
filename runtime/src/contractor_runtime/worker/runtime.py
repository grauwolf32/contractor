"""Google ADK-backed allocation-local Worker runtime."""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from collections.abc import Callable, Mapping
from dataclasses import replace
from datetime import UTC, datetime
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from a2a.server.request_handlers.grpc_handler import GrpcHandler
from google.adk.agents import LlmAgent
from google.adk.apps import App, ResumabilityConfig
from google.adk.events import Event, EventActions
from google.adk.models.base_llm import BaseLlm
from google.adk.runners import Runner
from google.adk.sessions import BaseSessionService
from google.adk.sessions.base_session_service import GetSessionConfig
from google.adk.tools.base_tool import BaseTool
from google.genai import types

from contractor_runtime._allocation_errors import ArtifactAPIError, ArtifactClientError
from contractor_runtime.a2a_server import (
    agent_card_dict,
    build_agent_card,
    build_worker_a2a_application,
    grpc_endpoint,
)
from contractor_runtime.adapters import RuntimeInstrumentation
from contractor_runtime.adapters.instrumentation import (
    diagnostic_trace_id,
    end_isolated_span,
    start_isolated_span,
)
from contractor_runtime.agent_skills.runtime import (
    EXACT_SKILL_TOOL_NAMES,
    PreparedAgentSkills,
)
from contractor_runtime.artifacts import ArtifactClient
from contractor_runtime.contracts.artifacts import ArtifactRef
from contractor_runtime.contracts.base import API_VERSION, WorkerSessionMode
from contractor_runtime.contracts.result_feedback import (
    NamedResultArtifact,
    ResultArtifactCheck,
    ResultArtifactFeedback,
)
from contractor_runtime.contracts.worker import (
    AgentStateSnapshot,
    StageContentRequest,
    WorkerCompletion,
    WorkerFailure,
    WorkerObservations,
    WorkerResult,
)
from contractor_runtime.core.async_tasks import join_owned_task
from contractor_runtime.core.diagnostics import (
    bind_correlation,
    correlation_fields,
    invocation_deadline,
    pending_snapshot,
    phase,
)
from contractor_runtime.core.diagnostics import (
    event as diagnostic_event,
)
from contractor_runtime.core.input_errors import ToolInputError
from contractor_runtime.core.tool_errors import ToolExecutionError
from contractor_runtime.core.worker_completion import (
    ContinueCompletion,
    WorkerCompletionError,
    bind_terminal_write,
    bind_worker_completion,
)
from contractor_runtime.llm.cost import model_cost_phase
from contractor_runtime.llm.factory import ModelFactory, gateway_model
from contractor_runtime.llm.one_shot import candidate_text, generation_config
from contractor_runtime.llm.openai import (
    GatewayModelError,
    OpenAICompatibleGatewayLlm,
)
from contractor_runtime.llm.response import (
    WorkerResponseRecovery,
    model_response_failed,
    output_limit_reached,
)
from contractor_runtime.projectfs import (
    WorkspaceAutoExporter,
    WorkspaceExportError,
)
from contractor_runtime.redaction import runtime_setting_values
from contractor_runtime.worker.adk_features import require_supported_adk_features
from contractor_runtime.worker.adk_turn import AdkTurnRunner
from contractor_runtime.worker.budget import WorkerBudgetExceeded, _InvocationBudget
from contractor_runtime.worker.checkpoint import Conversation, question_tool
from contractor_runtime.worker.compaction import (
    CheckpointPlan,
    CompactionCoordinator,
    WorkerCompactionError,
    append_marker,
    run_compactor,
)
from contractor_runtime.worker.completion import WorkerCompletionPipeline, _lean_observations
from contractor_runtime.worker.failures import (
    _chained_error,
    _compaction_failure,
    _failure,
    _gateway_worker_failure,
    _session_failure,
)
from contractor_runtime.worker.function_tools import ContractorBaseTool, ContractorFunctionTool
from contractor_runtime.worker.guidance import capacity_content
from contractor_runtime.worker.handoff import FINALIZE_HANDOFF, HandoffCorrection, HandoffFinalizer
from contractor_runtime.worker.history import ToolHistory
from contractor_runtime.worker.instrumentation import (
    WorkerCompactionRequested,
    WorkerCompletionRequested,
    WorkerInstrumentationPlugin,
    WorkerModelResponseError,
    WorkerSummarizationRequested,
    span_error_type,
)
from contractor_runtime.worker.invocation import (
    INVOCATION_CLEANUP_TIMEOUT_SECONDS,
    InvocationDeadline,
    InvocationLifecycle,
)
from contractor_runtime.worker.prompts import (
    _exposes_private_value,
    _private_workspace_paths,
    _summarizer_secrets,
    _task_prompt,
)
from contractor_runtime.worker.repeats import ToolRepeatPlugin
from contractor_runtime.worker.sessions import (
    WorkerSessionLifecycle,
    WorkerSessionLifecycleError,
)
from contractor_runtime.worker.state import InvocationPhase, WorkerStateStore
from contractor_runtime.worker.summarizer import (
    TranscriptRecorder,
)

if TYPE_CHECKING:
    from contractor_runtime.factories import WorkerBuildContext

MAX_STAGE_REQUEST_JSON_BYTES = 256 * 1024


class AdkWorkerRuntime:
    def __init__(
        self,
        context: WorkerBuildContext,
        model: BaseLlm,
        *,
        model_factory: ModelFactory = gateway_model,
        workspace_exporter: WorkspaceAutoExporter | None = None,
        feedback_client_factory: Callable[[str, Any], ArtifactClient] | None = None,
        session_service: BaseSessionService | None = None,
    ) -> None:
        require_supported_adk_features()
        self.allocation_id = context.allocation_id
        self._context = context
        self._diagnostic_fields = {
            **correlation_fields(),
            "allocationId": context.allocation_id,
            "runId": context.run_id,
            "stageExecutionId": context.stage_execution_id,
            "logicalAgentName": context.logical_agent_name,
        }
        self._completion = bind_worker_completion(
            tools=context.tools,
            contract=context.completion_contract,
            summarizer=context.summarizer,
        )
        self._terminal_write = bind_terminal_write(context.tools, context.namespace)
        if self._terminal_write is not None and (
            self._completion is not None
            or context.summarizer is not None
            or context.agent_skills is not None
            or workspace_exporter is not None
        ):
            raise ValueError("Terminal write cannot share another completion or export owner")
        self._model: BaseLlm | None = model
        self._model_factory = model_factory
        self._metrics = context.state.metrics
        selected = context.model_policy.inference_policy.model
        self._metrics.phase_models = {"main": selected}
        self._handoff = None
        if self._terminal_write is not None and self._terminal_write.action_names:
            self._handoff = HandoffFinalizer(context.tools["select_action"])
            self._metrics.phase_models["finalization"] = selected
        if context.compactor_model_policy is not None:
            self._metrics.phase_models["compaction"] = (
                context.compactor_model_policy.inference_policy.model
            )
        if context.summarizer is not None:
            self._metrics.phase_models["summarization"] = (
                context.summarizer.model_policy.inference_policy.model
            )
        self._instrumentation = context.adapter_handles.instrumentation
        self._app_name = "contractor_runtime_worker"
        self._user_id = "contractor_control_plane"
        self._session_lifecycle = WorkerSessionLifecycle(
            mode=context.worker_session_mode,
            app_name=self._app_name,
            user_id=self._user_id,
            service=session_service,
        )
        self._session_service = self._session_lifecycle.service
        self._accepting = True
        self._invocation = InvocationLifecycle(
            sessions=self._session_lifecycle,
            state=context.state,
            policy=context.model_policy,
            summarizer=context.summarizer,
            completion=self._completion,
            stop_accepting=self._stop_accepting,
        )
        self._runner: Runner | None = None
        self._agent: LlmAgent | None = None
        self._feedback_client_factory = feedback_client_factory
        self._pending_feedback: str | None = None
        self._tool_history = ToolHistory(self._app_name, self._user_id)
        self._agent_skills: PreparedAgentSkills | None = context.agent_skills
        self._workspace_exporter = workspace_exporter
        if not isinstance(context.state, WorkerStateStore):
            raise TypeError("adk@1 requires WorkerStateStore")
        self._resources = context.resources
        self._worker_state = context.state

        policy = context.model_policy
        self._resources.image_input.supports_images = policy.supports_images
        generation = generation_config(policy)
        adk_tools = [
            ContractorBaseTool(
                tool,
                logical_invocation_id=self._logical_tool_invocation,
                deadline=self._tool_invocation_deadline,
            )
            if isinstance(tool, BaseTool)
            else ContractorFunctionTool(
                tool, logical_invocation_id=self._logical_tool_invocation, action=action
            )
            for selected in context.tools.values()
            for tool in (selected, *getattr(selected, "additional_model_tools", ()))
            for action in getattr(tool, "action_declarations", (None,))
        ]
        self._correction_tools = [
            tool
            for tool in adk_tools
            if getattr(tool.func, "result_correction_tool", False) is True
        ]
        self._compaction: CompactionCoordinator | None = None
        if context.compaction is not None:
            if (
                context.worker_session_mode != WorkerSessionMode.ISOLATED
                or context.summarizer is not None
            ):
                raise RuntimeError("compact@1 requires an isolated Worker without terminal summary")
            self._compaction = CompactionCoordinator(
                context.compaction,
                worker_policy=policy,
                skill_tools=frozenset(EXACT_SKILL_TOOL_NAMES),
            )
            adk_tools.append(
                ContractorFunctionTool(
                    self._history_tool(), logical_invocation_id=self._logical_tool_invocation
                )
            )
            self._correction_tools.append(adk_tools[-1])
        self._conversation: Conversation | None = None
        self._conversation_used = False
        if context.ask_human is not None or context.checkpoint is not None:
            if feedback_client_factory is None:
                raise ValueError("Missing conversation transport")
            self._conversation = Conversation(
                context, feedback_client_factory(context.allocation_id, context.runtime_settings)
            )
            if context.ask_human is not None and (
                context.checkpoint is None or context.checkpoint.mode == "resume_and_ask"
            ):
                adk_tools.append(question_tool(context.ask_human.options))
        allowed_tool_names = frozenset(tool.name for tool in adk_tools)
        if self._agent_skills is not None:
            allowed_tool_names |= frozenset(EXACT_SKILL_TOOL_NAMES)
            adk_tools.append(
                self._agent_skills.build_adapter(
                    metrics=self._metrics,
                )
            )
        self._initial_tools = list(adk_tools)
        self._repeats = ToolRepeatPlugin()
        self._plugin = WorkerInstrumentationPlugin(
            tool_rejected=self._repeats.interrupt,
            tool_settled=self._repeats.settled,
            state=self._worker_state,
            compactor_model_alias=(
                context.compactor_model_policy.inference_policy.model
                if context.compactor_model_policy
                else None
            ),
            execution=self._resources.execution,
            budget=lambda: self._invocation.budget,
            instrumentation=self._instrumentation,
            model_alias=policy.model,
            observe_artifacts=lambda tool, cursor: self._pipeline.observe_artifacts(tool, cursor),
            operation_sources=self._resources.operation_sources,
            allocation_id=context.allocation_id,
            observation_private=(
                *runtime_setting_values(context.runtime_settings),
                *_private_workspace_paths(context),
            ),
            workspace_observation_source=context.project_workspace,
            summarizer_enabled=context.summarizer is not None,
            allowed_tool_names=allowed_tool_names,
            private_conversation=self._conversation is not None,
            check_admission=self._admit_semantic_work,
            history=self._tool_history,
            compaction=self._compaction,
            terminal_write=self._terminal_write,
            completion_ready=(
                self._completion.ready_to_finish
                if self._compaction is not None and self._completion is not None
                else None
            ),
        )
        if self._completion is not None:
            self._completion.phase_sink = self._plugin.record_completion
        self._pipeline = WorkerCompletionPipeline(
            context=context,
            state=self._worker_state,
            resources=self._resources,
            plugin=self._plugin,
            completion=self._completion,
            invocation=self._invocation,
            model=model,
            model_factory=self._model_factory,
            instrumentation=self._instrumentation,
            reserved_slots=workspace_exporter.reserved_slots if workspace_exporter else frozenset(),
            check_active=self._check_active,
            admit=self._admit_semantic_work,
        )
        self._guidance = None
        instruction = context.instruction
        self._agent = LlmAgent(
            name="contractor_worker",
            description=context.description,
            model=model,
            # A provider delivers the authored text literally: ADK would
            # otherwise expand {name} from session State and fail on a
            # missing key before the first model call (WRK-R166).
            instruction=lambda _: instruction,
            tools=adk_tools,
            generate_content_config=generation,
            before_model_callback=self._prepare_model_request,
        )
        self._app = App(
            name=self._app_name,
            root_agent=self._agent,
            plugins=[self._plugin, self._repeats],
        )
        self._runner = Runner(
            app=self._app,
            session_service=self._session_service,
        )
        if self._conversation is not None:
            self._runner.resumability_config = ResumabilityConfig(is_resumable=True)
        self._turns = AdkTurnRunner(
            runner=self._runner,
            sessions=self._session_lifecycle,
            history=self._tool_history,
            app_name=self._app_name,
            user_id=self._user_id,
            max_model_calls=policy.max_model_calls,
            compaction=self._compaction,
            observe_cancellation=self._raise_observed_tool_cancellation,
            fence=self._fence_compacted_session,
        )
        endpoint = grpc_endpoint(context.a2a_base_url)
        self._card = build_agent_card(
            allocation_id=context.allocation_id,
            endpoint=endpoint,
            logical_agent_name=context.logical_agent_name,
            description=context.description,
            version=context.card_version,
        )
        self._agent_card = agent_card_dict(self._card)
        self._a2a_application = build_worker_a2a_application(self, self._card)

    async def start(self) -> None:
        # Sessions are invocation resources. Invalid, stale, draining and busy
        # A2A requests therefore cannot create one during allocation prepare.
        return None

    @property
    def agent_card(self) -> Mapping[str, Any]:
        return dict(self._agent_card)

    @property
    def a2a_application(self) -> GrpcHandler:
        return self._a2a_application

    async def agent_state_snapshot(self) -> AgentStateSnapshot:
        return await self._worker_state.agent_state_snapshot()

    async def invoke(self, request: StageContentRequest) -> WorkerCompletion:
        with (
            bind_correlation(
                **self._diagnostic_fields,
                invocationId=f"worker-{uuid.uuid4().hex}",
                traceId=diagnostic_trace_id(self._instrumentation),
            ),
            phase("invocation"),
        ):
            return await self._invoke_traced(request)

    async def _invoke_traced(self, request: StageContentRequest) -> WorkerCompletion:
        if request.planner is not None:
            return await self.failure_completion(
                "worker_request_invalid", "Worker rejects Planner input"
            )
        span = start_isolated_span(
            self._instrumentation,
            "contractor.worker.a2a_task",
            {"operation.kind": "a2a_task"},
        )
        try:
            result, attributes = await self._invoke(request)
        except asyncio.CancelledError:
            end_isolated_span(span, outcome="cancelled")
            raise
        except Exception as error:
            error_type = span_error_type(error)
            end_isolated_span(
                span,
                outcome="failed",
                attributes={"error.type": error_type},
            )
            _record_worker_error(self._instrumentation, error_type)
            raise
        if result.failure is not None:
            attributes["error.type"] = result.failure.code
            _record_worker_error(self._instrumentation, result.failure.code)
        end_isolated_span(
            span,
            outcome="failed" if result.failure is not None else "succeeded",
            attributes=attributes,
        )
        return result

    async def failure_completion(
        self, code: str, message: str, *, retryable: bool = False
    ) -> WorkerCompletion:
        """Create a bounded Runtime-owned failure for an A2A adapter rejection."""

        return await self._untracked_failure_completion(_failure(code, message, retryable))

    async def _invoke(
        self, request: StageContentRequest
    ) -> tuple[WorkerCompletion, dict[str, int]]:
        if self._resources.execution.failure is not None:
            self._accepting = False
            return (
                await self.failure_completion(
                    self._resources.execution.failure.value, "Sandbox execution failed"
                ),
                {},
            )
        if not self._accepting:
            return (
                await self.failure_completion(
                    "worker_draining", "Worker is no longer accepting A2A work", retryable=True
                ),
                {},
            )
        if self._invocation.lock.locked():
            return (
                await self.failure_completion(
                    "worker_busy", "Worker already has an active A2A invocation", retryable=True
                ),
                {},
            )
        encoded_request = request.model_dump_json(by_alias=True, exclude_none=True).encode("utf-8")
        if len(encoded_request) > MAX_STAGE_REQUEST_JSON_BYTES:
            return (
                await self.failure_completion(
                    "stage_content_too_large",
                    "StageContentRequest exceeds the Worker limit",
                ),
                {},
            )
        completion: WorkerCompletion | None = None
        invocation_id = correlation_fields().get("invocationId") or f"worker-{uuid.uuid4().hex}"
        conversation = self._conversation
        if conversation is not None:
            if self._conversation_used and (
                conversation.pause is None or self._context.ask_human is None
            ):
                return await self.failure_completion(
                    "worker_request_invalid", "Conversation already admitted"
                ), {}
            self._conversation_used = True

        async def restore() -> tuple[str, str]:
            nonlocal invocation_id
            if conversation is None:
                raise ValueError("Missing checkpoint")
            deadline = InvocationDeadline(request.deadline)
            async with deadline.scope:
                deadline.check()
                saved = await conversation.load(request)
                invocation_id = saved.invocation_id
                return invocation_id, saved.session_id

        try:
            async with self._invocation.own(
                invocation_id,
                restore
                if (
                    self._context.checkpoint is not None
                    and self._context.checkpoint.mode not in {"capture", "fork"}
                )
                or (conversation is not None and conversation.pause is not None)
                else None,
            ) as (session_id, budget):
                with bind_correlation(invocationId=invocation_id):
                    completion, attributes = await self._execute_invocation(
                        request, invocation_id, session_id, budget
                    )
            return completion, attributes
        except WorkerSessionLifecycleError as error:
            self._accepting = False
            failure = _session_failure(error)
            if completion is None:
                return await self._untracked_failure_completion(failure), {}
            if completion.failure is not None:
                return completion, attributes
            snapshot = await self._worker_state.snapshot()
            return (
                completion.model_copy(
                    update={
                        "result": None,
                        "pause": None,
                        "failure": failure,
                        "state_revision": snapshot["stateRevision"],
                    }
                ),
                attributes,
            )

    async def _execute_invocation(
        self,
        request: StageContentRequest,
        invocation_id: str,
        session_id: str,
        budget: _InvocationBudget,
    ) -> tuple[WorkerCompletion, dict[str, int]]:
        model_errors_before = self._metrics.counters.get("llm_errors", 0)
        invocation_phase: InvocationPhase = "failed"
        outcome: WorkerResult | WorkerFailure
        state_snapshot: dict[str, Any] | None = None
        self._resources.selected_versions.clear()
        self._resources.selected_versions.assign(request.artifacts.values())
        # Invocation-local selections are cleared even when the allocation and
        # its document session survive. Restore write bases, never prior readiness.
        if self._resources.prepared_bindings is not None:
            for ref in self._resources.prepared_bindings():
                self._resources.selected_versions.observe(ref)
        self._resources.invocation_artifacts = MappingProxyType(
            {key: ref.model_copy(deep=True) for key, ref in request.artifacts.items()}
        )
        try:
            if self._conversation is not None and self._conversation.loaded is not None:
                await self._conversation.install(self._session_lifecycle, budget)
                if (
                    self._conversation.live
                    and self._conversation.base is None
                    and self._agent is not None
                ):
                    self._agent.tools = [
                        tool for tool in self._agent.tools if tool.name != "ask_human"
                    ]
            self._resources.assistant_trace.reset()
            budget.start()
            self._repeats.reset()
            if self._completion is not None:
                self._completion.reset_diagnostics()
            self._plugin.prepare_invocation(
                sdk_id=self._conversation.sdk_id if self._conversation else None,
                invocation_id=invocation_id,
                subtask_id=request.subtask_id,
            )
            if not self._accepting:
                outcome = _failure(
                    "worker_draining", "Worker is no longer accepting A2A work", True
                )
                exportable = False
            else:
                outcome, exportable = await self._run_adk(request, invocation_id, session_id)
            self._resources.execution.check()
            exporter = self._workspace_exporter
            if exportable and exporter is not None:
                try:
                    if not (isinstance(outcome, WorkerResult)):
                        raise RuntimeError("Expected isinstance(outcome, WorkerResult)")
                    exported = await exporter.export(outcome)
                except WorkspaceExportError as error:
                    self._metrics.record_workspace_export(error=error)
                    outcome = _failure(
                        "workspace_export_failed",
                        f"Workspace export failed ({error.cause})",
                        error.retryable,
                    )
                else:
                    self._metrics.record_workspace_export(
                        state_bytes=exported.state_bytes,
                        diff_bytes=exported.diff_bytes,
                    )
                    outcome = exported.result
            trace = self._resources.assistant_trace
            if trace.enabled and isinstance(outcome, WorkerResult):
                wrapped = trace.wrap(outcome.result)
                if wrapped is None:
                    outcome = _failure("worker_result_invalid", "Chat reply exceeds limit", False)
                else:
                    outcome = outcome.model_copy(update={"result": wrapped})
            invocation_phase = "succeeded" if isinstance(outcome, WorkerResult) else "failed"
            self._metrics.record_outcome(invocation_phase)
        except asyncio.CancelledError:
            self._metrics.record_outcome("cancelled")
            invocation_phase = "cancelled"
            raise
        except Exception as error:
            sandbox_failure = self._resources.execution.failure
            gateway_error = _chained_error(error, GatewayModelError)
            if (
                sandbox_failure is None
                and gateway_error is not None
                and self._metrics.counters.get("llm_errors", 0) == model_errors_before
            ):
                # Only a Gateway failure that bypassed the model callbacks is a
                # model error. Exporter, State and instrumentation defects stay
                # worker_execution_failed without inflating modelErrors.
                await self._plugin.record_unhandled_model_error(gateway_error)
            if sandbox_failure is not None:
                self._accepting = False
                outcome = _failure(sandbox_failure.value, "Sandbox execution failed", False)
            elif (session_error := _chained_error(error, WorkerSessionLifecycleError)) is not None:
                self._accepting = False
                outcome = _session_failure(session_error)
            elif gateway_error is not None:
                outcome = _gateway_worker_failure(gateway_error)
            elif (tool_error := _chained_error(error, ToolExecutionError)) is not None:
                self._accepting = False
                outcome = _failure(
                    tool_error.code, "HTTP execution infrastructure unavailable", False
                )
            else:
                outcome = _failure("worker_execution_failed", "Worker execution failed", True)
            self._metrics.record_outcome("failed")
            invocation_phase = "failed"
        finally:
            self._repeats.reset()
            self._guidance = None
            self._resources.assistant_trace.reset()
            self._resources.invocation_artifacts = MappingProxyType({})
            self._resources.selected_versions.clear()
            self._resources.operation_sources.clear()
            try:
                if self._completion is not None and invocation_phase != "succeeded":
                    code = "worker_cancelled" if invocation_phase == "cancelled" else outcome.code
                    await self._completion.record_phase("failed", code)
                state_snapshot = await self._finish_invocation_state(
                    invocation_id,
                    request.subtask_id,
                    invocation_phase,
                    session_id,
                )
            except WorkerSessionLifecycleError as error:
                self._accepting = False
                if invocation_phase == "succeeded":
                    outcome = _session_failure(error)
                    state_snapshot = await self._invocation.correct_success(
                        invocation_id, "failed", outcome.code
                    )
                elif invocation_phase == "failed":
                    state_snapshot = await self._worker_state.snapshot()
            except Exception:
                # State teardown must never replace cancellation with an error
                # or a successful completion.
                self._accepting = False
                if invocation_phase != "cancelled":
                    raise
        if state_snapshot is None:
            raise RuntimeError("Worker State did not produce a terminal revision")
        if self._resources.execution.failure is not None:
            self._accepting = False
            outcome = _failure(
                self._resources.execution.failure.value, "Sandbox execution failed", False
            )
        if isinstance(outcome, WorkerFailure) and self._completion is not None:
            await self._completion.record_phase("failed", outcome.code)
            state_snapshot = await self._worker_state.snapshot()
        if isinstance(outcome, WorkerResult):
            outcome = outcome.model_copy(
                update={
                    "observations": _lean_observations(
                        state_snapshot,
                        invocation_id,
                        projection_failed=self._plugin.projection_failed,
                    )
                }
            )
        completion = WorkerCompletion(
            apiVersion=API_VERSION,
            **(
                {"pause": self._conversation.pause}
                if isinstance(outcome, WorkerResult)
                and self._conversation is not None
                and self._conversation.pause is not None
                else {}
            ),
            **({"result": outcome} if isinstance(outcome, WorkerResult) else {"failure": outcome}),
            invocationId=invocation_id,
            stateRevision=state_snapshot["stateRevision"],
        )
        return completion, _invocation_count_attributes(state_snapshot, invocation_id)

    def cancel_active(self, owner: asyncio.Task[Any]) -> None:
        task = self._invocation.task
        if (
            task is not None
            and task is owner
            and task is not asyncio.current_task()
            and not task.done()
        ):
            task.cancel()

    async def finalize(self, deadline: datetime) -> None:
        await self._stop(deadline)

    async def abort(self, deadline: datetime) -> None:
        await self._stop(deadline)

    def _start_continuation(self, invocation_id: str) -> str:
        """Start a new SDK turn within the same invocation and budget."""
        self._check_active()
        sdk_id = f"{invocation_id}-turn-{uuid.uuid4().hex}"
        self._plugin.prepare_continuation(invocation_id=invocation_id, sdk_invocation_id=sdk_id)
        return sdk_id

    async def _run_adk(
        self,
        request: StageContentRequest,
        invocation_id: str,
        session_id: str,
    ) -> tuple[WorkerResult | WorkerFailure, bool]:
        runner = self._runner
        if runner is None:
            return _failure(
                "worker_draining", "Worker is no longer accepting A2A work", True
            ), False
        assignment = self._context.checkpoint
        capture = assignment is not None and assignment.mode == "capture"
        task_prompt = _task_prompt(request, system_instruction=self._context.instruction)
        prompt = (
            None
            if self._conversation is not None and self._conversation.loaded is not None
            else task_prompt
        )
        # Only an enabled terminal summarizer consumes the normal-loop
        # transcript (WRK-R147); without one no transcript is built.
        summary_secrets: tuple[str, ...] = ()
        transcript: TranscriptRecorder | None = None
        if self._context.summarizer is not None:
            summary_secrets = _summarizer_secrets(self._context)
            transcript = TranscriptRecorder(
                include_reasoning=self._context.summarizer.include_reasoning,
                secrets=summary_secrets,
            )
        self._pipeline.refs.clear()
        completion = self._completion
        terminal = self._terminal_write
        # The Planner's deadline covers the whole logical invocation, ordinary
        # or Audit (WRK-R158, WRK-R167). The request timeout still applies
        # independently inside model/tool clients (WRK-R157).
        deadline = InvocationDeadline(request.deadline)
        self._invocation.deadline = deadline
        diagnostic_event(
            "invocation",
            "admitted",
            invocationRemainingMs=max(
                0, int((deadline.when - asyncio.get_running_loop().time()) * 1000)
            ),
        )
        sdk_invocation_id = (
            self._conversation.sdk_id if self._conversation else None
        ) or invocation_id
        can_check = (
            request.check_result_artifacts
            and completion is None
            and self._workspace_exporter is None
            and self._feedback_client_factory is not None
        )
        correction_used = False
        # A check belongs to the explicitly selected document tool. It never
        # runs model code or publishes artifacts at a terminal boundary.
        checks = (
            [
                tool
                for tool in self._context.tools.values()
                if callable(getattr(tool, "document_ready", None))
            ]
            if completion is None
            else []
        )
        document_reminders = 0
        model = self._model
        try:
            if terminal is not None and request.result_artifacts != {
                terminal.slot: terminal.target
            }:
                return _failure(
                    "invalid_worker_result_binding", "Unexpected terminal write binding", False
                ), False
            if completion is not None:
                failure = completion.validate_request(request)
                if failure is not None:
                    return failure, False
                completion.begin(invocation_id)
            if self._compaction is not None:
                self._compaction.begin(
                    invocation_id=invocation_id,
                    task_prompt=task_prompt,
                    compactor_prompt=_task_prompt(request, system_instruction=None),
                    secrets=_summarizer_secrets(self._context),
                )
            async with deadline.scope, invocation_deadline(deadline.when):
                if (
                    self._conversation is not None
                    and assignment is not None
                    and assignment.mode == "fork"
                ):
                    try:
                        prompt = await self._conversation.branch_prompt(request)
                    except (ValueError, ToolInputError):
                        return _failure(
                            "worker_checkpoint_failed", "Invalid branch input", False
                        ), False
                if self._conversation is not None and self._conversation.loaded is not None:
                    try:
                        await self._conversation.restore_events(
                            self._session_lifecycle, self._compaction
                        )
                    except (ValueError, WorkerCompactionError, ToolInputError):
                        return _failure(
                            "worker_checkpoint_failed", "Conversation could not be restored", False
                        ), False
                # An expired request starts no model or tool work.
                deadline.check()
                while True:
                    self._admit_semantic_work()
                    candidate: str | None = None
                    compacted = False
                    completion_requested = False
                    turn_model_error = False
                    try:
                        # An early return must close ADK's generator in this task:
                        # its tracing contexts cannot be detached by GC in another one.
                        observation = (
                            model.observe_calls(self._plugin)
                            if self._instrumentation is not None
                            and isinstance(model, OpenAICompatibleGatewayLlm)
                            else contextlib.nullcontext()
                        )
                        with model_cost_phase(self._plugin.model_phase):
                            async with (
                                observation,
                                contextlib.aclosing(
                                    self._turns.events(
                                        invocation_id, sdk_invocation_id, session_id, prompt
                                    )
                                ) as events,
                            ):
                                async for event in events:
                                    if transcript is not None:
                                        transcript.record(event)
                                    if completion is not None:
                                        self._check_active()
                                    if output_limit_reached(event):
                                        return _failure(
                                            "worker_output_limit_exceeded",
                                            "Worker model response reached its output token limit",
                                            True,
                                        ), False
                                    if (
                                        completion is not None or self._handoff is not None
                                    ) and model_response_failed(event):
                                        self._raise_observed_tool_failure()
                                        # ADK can emit an error event before propagating a
                                        # callback exception. Wait for the joined cause so
                                        # completion Workers can recover a rejected reply.
                                        turn_model_error = True
                                        continue
                                    if capture and event.get_function_responses():
                                        break
                                    text = candidate_text(event)
                                    if text is not None:
                                        candidate = text
                    except Exception as error:
                        self._resources.execution.check()
                        # Work that ends after the deadline, including a
                        # summarization request, ends with the deadline.
                        deadline.check()
                        # ADK can emit an error event while unwinding a fatal tool.
                        # Preserve the owned cause before the generic SDK fallback.
                        if _chained_error(error, WorkerSessionLifecycleError) is not None:
                            raise
                        self._raise_observed_tool_failure()
                        exhausted = _chained_error(error, WorkerBudgetExceeded)
                        if exhausted is not None:
                            raise exhausted from None
                        recovery = _chained_error(error, WorkerResponseRecovery)
                        if recovery is not None:
                            recovery_allowed = (
                                not self._plugin.finalizing_handoff
                                and self._plugin.consume_response_recovery()
                            )
                            if not recovery_allowed and recovery.reason == "length":
                                return _failure(
                                    "worker_output_limit_exceeded",
                                    "Worker model response reached its output token limit",
                                    True,
                                ), False
                            if not recovery_allowed:
                                return _failure(
                                    "worker_result_missing",
                                    "Worker returned no usable response",
                                    True,
                                ), False
                            sdk_invocation_id = self._start_continuation(invocation_id)
                            prompt = (
                                "Continue the original task using the accepted material "
                                "and tool results. Do not repeat previous actions. "
                                "Provide a usable answer or complete tool call."
                            )
                            if recovery.reason == "length":
                                prompt = (
                                    "The previous response reached its output limit. Return a "
                                    "complete shorter answer or complete tool call for the "
                                    "original task, using accepted material "
                                    "and tool results. Do not repeat previous actions."
                                )
                            self._pending_feedback = prompt
                            prompt = "Continue the original task."
                            continue
                        if self._plugin.model_output_limited:
                            return _failure(
                                "worker_output_limit_exceeded",
                                "Worker model response reached its output token limit",
                                True,
                            ), False
                        if _chained_error(error, WorkerModelResponseError) is not None:
                            return _failure(
                                "worker_execution_failed",
                                "Worker model returned an error",
                                True,
                            ), False
                        if _chained_error(error, WorkerSummarizationRequested) is not None:
                            return await self._pipeline.summarize(
                                request=request,
                                invocation_id=invocation_id,
                                transcript=transcript,
                                observed_refs=tuple(self._pipeline.refs),
                                secrets=summary_secrets,
                            )
                        completion_requested = (
                            _chained_error(error, WorkerCompletionRequested) is not None
                        )
                        compaction_error = _chained_error(error, WorkerCompactionError)
                        if (
                            compaction_error is None
                            and self._compaction is not None
                            and _chained_error(error, WorkerCompactionRequested) is not None
                        ):
                            try:
                                await self._compact(invocation_id, sdk_invocation_id, session_id)
                            except WorkerCompactionError as failure:
                                compaction_error = failure
                            else:
                                compacted = True
                        if compaction_error is not None:
                            return _compaction_failure(compaction_error), False
                        if not compacted and not completion_requested:
                            if turn_model_error:
                                return _failure(
                                    "worker_execution_failed",
                                    "Worker model returned an error",
                                    True,
                                ), False
                            raise
                    if compacted and self._compaction is not None:
                        # The same logical invocation continues in a new SDK
                        # turn whose requests carry the checkpoint (WRK-R192).
                        sdk_invocation_id = self._start_continuation(invocation_id)
                        prompt = self._compaction.continuation_prompt()
                        continue
                    if turn_model_error and not completion_requested:
                        return _failure(
                            "worker_execution_failed", "Worker model returned an error", True
                        ), False
                    self._tool_history.check()
                    if self._plugin.model_output_limited:
                        return _failure(
                            "worker_output_limit_exceeded",
                            "Worker model response reached its output token limit",
                            True,
                        ), False
                    if completion is None:
                        # Reject late terminal text before validation or correction.
                        deadline.check()
                    operation = 0 if capture else self._tool_history.question_operation
                    if operation is not None:
                        self._admit_semantic_work()
                        self._raise_observed_tool_failure()
                        if self._conversation is None or self._invocation.budget is None:
                            return _failure(
                                "worker_request_invalid", "Question not authorized", False
                            ), False
                        try:
                            await self._conversation.upload(
                                await self._session_lifecycle.active_session(),
                                request,
                                self._invocation.budget,
                                invocation_id,
                                operation,
                                self._compaction,
                            )
                        except Exception:
                            return _failure(
                                "worker_checkpoint_failed", "Conversation could not be saved", False
                            ), False
                        self._admit_semantic_work()
                        return WorkerResult(
                            subtaskId=request.subtask_id,
                            result="Conversation ready for branches"
                            if capture
                            else "Owner input requested",
                            observations=WorkerObservations(
                                profile="lean@1", tools={}, truncated=False
                            ),
                            artifacts={},
                            summarized=False,
                        ), False
                    if terminal is not None:
                        # The trusted callback has settled and the SDK turn has joined.
                        # Neither model text nor an earlier read can stand in for a write.
                        self._admit_semantic_work()
                        if (
                            not self._plugin.terminal_settled
                            and self._handoff is not None
                            and candidate is not None
                        ):
                            failure = self._pipeline.terminal_text_failure(candidate)
                            if failure is not None:
                                return failure, False
                            if not self._plugin.finalizing_handoff:
                                # Keep the effective ADK history, selected model and budgets.
                                # This continuation has no model-callable tools.
                                self._plugin.finalizing_handoff = True
                                sdk_invocation_id = self._start_continuation(invocation_id)
                                prompt = FINALIZE_HANDOFF
                                continue
                            try:
                                choice = self._handoff.resolve(
                                    candidate, self._plugin.handoff_correction
                                )
                                if isinstance(choice, HandoffCorrection):
                                    self._plugin.prepare_handoff_correction(choice)
                                    sdk_invocation_id = self._start_continuation(invocation_id)
                                    prompt = choice.prompt
                                    continue
                                if choice is not None:
                                    await self._plugin.publish_handoff(self._handoff.owner, *choice)
                                    self._admit_semantic_work()
                            except ToolInputError:
                                return _failure(
                                    "worker_result_invalid", "Invalid handoff decision", False
                                ), False
                        if not self._plugin.terminal_settled:
                            return _failure(
                                "worker_result_missing", "Terminal write was not confirmed", True
                            ), False
                        projected = self._pipeline.project_artifacts(
                            request, tuple(self._pipeline.refs)
                        )
                        if isinstance(projected, WorkerFailure):
                            return projected, False
                        ref = self._plugin.terminal_ref
                        if ref is None or projected != {terminal.slot: ref}:
                            return _failure(
                                "invalid_worker_result_binding",
                                "Terminal write receipt mismatch",
                                False,
                            ), False
                        candidate = terminal.receipt
                    outcome = None
                    if checks and candidate is not None:
                        pending = next((t for t in checks if not t.document_ready()), None)
                        if pending is not None:
                            if document_reminders >= 3:
                                return _failure(
                                    "worker_result_missing",
                                    "Current document did not pass the required check",
                                    False,
                                ), False
                            document_reminders += 1
                            sdk_invocation_id = self._start_continuation(invocation_id)
                            prompt = (
                                f"Continue the same document. Call {pending.name} on the current "
                                "output, resolve the reported gaps in batches and check again. "
                                "Only finish after ready=true for the final revision."
                            )
                            continue
                    if can_check and candidate is not None:
                        failure = self._pipeline.terminal_text_failure(candidate)
                        if failure is not None:
                            return failure, False
                        refs = self._pipeline.project_artifacts(request, tuple(self._pipeline.refs))
                        if isinstance(refs, WorkerFailure):
                            return refs, False
                        feedback = await self._check_result_artifacts(refs)
                        self._admit_semantic_work()
                        if isinstance(feedback, WorkerFailure):
                            return feedback, False
                        if (
                            terminal is not None
                            and feedback is not None
                            and feedback.kind != "eligible"
                        ):
                            return _failure(
                                "invalid_worker_result_binding",
                                "Terminal result check rejected the write",
                                False,
                            ), False
                        if (
                            feedback is not None
                            and feedback.kind != "eligible"
                            and not correction_used
                        ):
                            correction_used = True
                            self._pending_feedback = feedback.reminder()
                            self._plugin.correction_tool_ids = frozenset(
                                id(tool) for tool in self._correction_tools
                            )
                            if self._agent is None:
                                raise RuntimeError(
                                    "result correction requires the active Worker agent"
                                )
                            self._agent.tools = self._correction_tools
                            outcome = ContinueCompletion(
                                "Continue the same task to correct its deliverable."
                            )
                    if outcome is None:
                        outcome, exportable = await self._pipeline.finish(
                            request=request,
                            candidate=candidate,
                            deadline=deadline.when,
                        )
                    if not isinstance(outcome, ContinueCompletion):
                        return outcome, exportable
                    sdk_invocation_id = self._start_continuation(invocation_id)
                    prompt = outcome.reminder
        except WorkerBudgetExceeded as error:
            self._metrics.record_worker_budget_exhausted(error.dimension)
            return _failure("worker_budget_exhausted", str(error), True), False
        except TimeoutError as error:
            if completion is not None:
                return completion.failure(error), False
            if not deadline.passed():
                # Only the invocation deadline owns worker_timeout; a nested
                # operation's own timeout stays an execution failure.
                raise
            return _failure("worker_timeout", "Worker invocation deadline exceeded", True), False
        except WorkerCompletionError as error:
            self._check_active()
            if completion is None:
                raise
            return completion.failure(error), False
        finally:
            self._pending_feedback = None
            self._plugin.correction_tool_ids = None
            self._plugin.handoff_correction = None
            if correction_used and self._agent is not None:
                self._agent.tools = self._initial_tools
            self._invocation.deadline = None
            if self._compaction is not None:
                self._compaction.end()
            self._tool_history.clear()
            if completion is not None:
                await completion.end()
            self._pipeline.refs.clear()
            _clear_artifact_observation_logs(self._context.tools)

    async def _check_result_artifacts(
        self, refs: dict[str, ArtifactRef]
    ) -> ResultArtifactFeedback | WorkerFailure | None:
        factory = self._feedback_client_factory
        if factory is None:
            raise RuntimeError("Worker result metadata client is unavailable")
        check = ResultArtifactCheck(
            artifacts=[
                NamedResultArtifact(slot=slot, artifact=ref) for slot, ref in sorted(refs.items())
            ]
        )
        try:
            client = factory(self._context.allocation_id, self._context.runtime_settings)
            document = await client.transport.check_result_artifacts(
                client.allocation_id, check.model_dump(mode="json", by_alias=True)
            )
            return ResultArtifactFeedback.model_validate(document)
        except ArtifactAPIError as error:
            if error.code in {
                "allocation_unavailable",
                "allocation_write_fenced",
                "allocation_not_found",
                "permission_denied",
                "artifact_access_denied",
            }:
                return _failure("worker_draining", "Result check allocation is unavailable", True)
        except (ArtifactClientError, ValueError, TimeoutError):
            pass
        # A failed advisory read cannot justify a model rewrite. Final
        # validation still runs against the exact references.
        return None

    async def _prepare_model_request(self, callback_context: Any, llm_request: Any) -> None:
        self._resources.selected_versions.begin_response()
        if self._resources.proposal_collector is not None:
            collector = self._resources.proposal_collector()
            if collector is not None:
                collector.begin_response()
        compaction = self._compaction
        if compaction is not None:
            contents = compaction.project(list(callback_context.session.events))
            if contents is not None:
                llm_request.contents = contents
            if self._context.model_policy.supports_images is True:
                self._session_lifecycle.discard_compacted_images(
                    callback_context.session, compaction.compacted_event_ids
                )
        if self._context.model_policy.supports_images is True:
            self._resources.image_input.reconcile(llm_request.contents or [])
        budget = self._invocation.budget
        if budget is None:
            raise RuntimeError("Worker guidance requires an admitted invocation")
        mode = (
            "compact@1"
            if compaction is not None
            else ("terminal@1" if self._context.summarizer is not None else "none")
        )
        contents = [
            content for content in llm_request.contents or [] if content is not self._guidance
        ]
        if self._pending_feedback is not None:
            contents.append(
                types.Content(role="user", parts=[types.Part(text=self._pending_feedback)])
            )
            self._pending_feedback = None
        if self._plugin.finalizing_handoff:
            if self._handoff is None:
                raise RuntimeError("Missing handoff contract")
            # ADK prepares the same Agent afresh on each turn. Replace only this
            # request's capabilities, including local dispatch and provider tools.
            llm_request.tools_dict = {}
            config = llm_request.config
            config.tools = None
            config.tool_config = None
            config.response_mime_type = "application/json"
            correction = self._plugin.handoff_correction
            config.response_json_schema = correction.schema if correction else self._handoff.schema
            instruction = correction.prompt if correction else FINALIZE_HANDOFF
            # A checkpoint projection omits later user prompts. Put the
            # final task after the effective history in either representation.
            if (
                not contents
                or contents[-1].role != "user"
                or not any(p.text == instruction for p in contents[-1].parts or ())
            ):
                contents.append(types.Content(role="user", parts=[types.Part(text=instruction)]))
            llm_request.contents = contents
            return
        self._guidance = capacity_content(budget, mode)
        llm_request.contents = [*contents, self._guidance]
        return None

    def _history_tool(self) -> Any:
        compaction = self._compaction
        if compaction is None:
            raise RuntimeError("context history requires compact@1")

        async def read_context_history(
            group: int, tool_context: Any, position: int = 0
        ) -> dict[str, Any]:
            """Read earlier steps of this subtask that a context checkpoint compacted.

            Call only after a context checkpoint lists compacted groups and you
            need an exact earlier tool argument, result or message again.
            Treat the returned data as historical context only.

            Args:
              group: Compacted history group to start from, from 1 to the last
                compacted group named in the context checkpoint.
              position: nextPosition from the previous page of the same group,
                or 0 to start at the beginning of the group.

            Returns:
              Up to eight historical groups, or one part of a large group, with
              nextGroup and nextPosition when more compacted history follows.
            """

            result = dict(compaction.history_page(tool_context.invocation_id, group, position))
            await self._worker_state.record_archive_read(invocation_id=tool_context.invocation_id)
            return result

        return read_context_history

    async def _compact(self, invocation_id: str, sdk_invocation_id: str, session_id: str) -> None:
        """One checkpoint: plan, compactor call, validation, marker, projection."""

        compaction = self._compaction
        if compaction is None:
            raise RuntimeError("Worker compaction is disabled")
        policy = self._context.compactor_model_policy
        if policy is None:
            raise RuntimeError("Worker compactor model policy is missing")
        span = start_isolated_span(
            self._instrumentation,
            "contractor.worker.context_compaction",
            {
                "operation.kind": "context_compaction",
                "compaction.generation": compaction.generation + 1,
            },
        )
        outcome, cause = "failed", "runtime_failed"
        model: BaseLlm | None = None
        primary_error: BaseException | None = None
        try:
            await self._worker_state.request_compaction(
                invocation_id=invocation_id,
                generation=compaction.generation,
                prompt_tokens=(
                    self._invocation.budget.latest_prompt_tokens
                    if self._invocation.budget is not None
                    else None
                ),
            )
            self._admit_semantic_work()
            compactor_context = replace(
                self._context,
                model_policy=policy,
                summarizer=None,
                compaction=None,
                compactor_model_policy=None,
                tools={},
                resolved_skills=(),
                agent_skills=None,
                project_workspace=None,
                workspace_export=None,
            )
            model = self._model_factory(compactor_context)
            if model is self._model:
                raise WorkerCompactionError.failed("model_not_isolated")

            plan: CheckpointPlan | None = None

            async def prepare_document(available: int) -> str:
                nonlocal plan
                plan = await compaction.plan(encoded_bytes=available)
                await self._worker_state.start_compaction(
                    invocation_id=invocation_id,
                    input_bytes=len(plan.document.encode("utf-8")),
                    reasoning_available=plan.reasoning_available,
                    reasoning_included=plan.reasoning_included,
                    reasoning_truncated=plan.reasoning_truncated,
                )
                return plan.document

            try:
                spent_tokens = 0
                call_limit = policy.max_model_calls
                if call_limit not in (1, 2):
                    raise RuntimeError("Invalid Worker compactor call limit")
                for call_index in range(call_limit):
                    # No failed candidate grants a new checkpoint or deadline.
                    self._admit_semantic_work()
                    if policy.max_total_tokens is None or spent_tokens >= policy.max_total_tokens:
                        raise WorkerCompactionError.failed("compactor_token_limit")
                    remaining_policy = policy.model_copy(
                        update={"max_total_tokens": policy.max_total_tokens - spent_tokens}
                    )
                    with model_cost_phase("compaction"):
                        reply = await run_compactor(
                            model=model,
                            config=compaction.config,
                            policy=remaining_policy,
                            document=prepare_document if plan is None else plan.document,
                            invocation_id=invocation_id,
                            observer=self._plugin,
                            repair=call_index > 0,
                        )
                    if plan is None:
                        raise RuntimeError("Compactor returned without selecting a checkpoint")
                    spent_tokens += reply.total_tokens or 0
                    try:
                        summary = compaction.validate_summary(
                            plan,
                            reply.candidate,
                            is_private=lambda text: _exposes_private_value(text, self._context),
                        )
                    except WorkerCompactionError as error:
                        if error.cause != "summary_too_large" or call_index + 1 >= call_limit:
                            raise
                        # Retain exactly the same redacted source; rejected text
                        # never enters the next request or the main session.
                        del reply
                        continue
                    break
                else:
                    raise RuntimeError("Compactor call bound has no result")
            except WorkerCompactionError:
                raise
            except Exception as error:
                if self._invocation.deadline is not None:
                    self._invocation.deadline.check()
                budget_error = _chained_error(error, WorkerBudgetExceeded)
                if budget_error is not None:
                    raise budget_error from None
                inner = _chained_error(error, WorkerCompactionError)
                if inner is not None:
                    raise inner from None
                gateway_error = _chained_error(error, GatewayModelError)
                if gateway_error is not None:
                    raise WorkerCompactionError.failed(
                        "gateway", retryable=_gateway_worker_failure(gateway_error).retryable
                    ) from None
                raise WorkerCompactionError.failed("runtime_failed") from None
            self._admit_semantic_work()
            compaction.ensure_current(plan)
            marker = compaction.marker(plan, sdk_invocation_id=sdk_invocation_id)
            await append_marker(
                self._session_service,
                app_name=self._app_name,
                user_id=self._user_id,
                session_id=session_id,
                marker=marker,
                fence=self._fence_compacted_session,
            )
            compaction.commit(plan, summary, marker)
            # The checkpoint is already committed. Join its numeric State
            # publication even if cancellation arrives during validation.
            applied = asyncio.create_task(
                self._worker_state.apply_compaction(
                    invocation_id=invocation_id,
                    generation=compaction.generation,
                    summary_bytes=len(summary.encode("utf-8")),
                ),
                name="worker-compaction-observation",
            )
            cancelled = await join_owned_task(applied)
            applied.result()
            if cancelled:
                raise asyncio.CancelledError
            self._admit_semantic_work()
            if self._invocation.budget is not None:
                self._invocation.budget.commit_call_checkpoint(compaction.generation)
            self._repeats.reset()
            outcome, cause = "succeeded", ""
        except BaseException as error:
            primary_error = error
            if isinstance(error, WorkerBudgetExceeded):
                cause = "budget_exhausted"
            elif isinstance(error, WorkerCompactionError):
                cause = error.cause
            elif isinstance(error, asyncio.CancelledError):
                outcome, cause = "cancelled", "cancelled"
            try:
                await self._worker_state.fail_compaction(invocation_id=invocation_id, cause=cause)
            except BaseException:
                # The original execution failure owns the outcome. Lost
                # diagnostics mark existing detail coverage incomplete.
                self._metrics.truncated = True
            raise
        finally:
            try:
                if isinstance(model, OpenAICompatibleGatewayLlm) and model is not self._model:
                    await model.close()
            except BaseException:
                if primary_error is None:
                    raise
                self._metrics.truncated = True
            finally:
                end_isolated_span(
                    span,
                    outcome=outcome,
                    attributes={"compaction.cause": cause} if cause else {},
                )

    def _stop_accepting(self) -> None:
        self._accepting = False

    def _fence_compacted_session(self) -> None:
        self._accepting = False
        self._session_lifecycle.fence()

    def _tool_invocation_deadline(self) -> float:
        if self._invocation.deadline is None:
            raise RuntimeError("tool invocation deadline is unavailable")
        return self._invocation.deadline.when

    def _logical_tool_invocation(self, tool_context: Any) -> str:
        return self._plugin.logical_invocation_id_for_tool(tool_context)

    def _admit_semantic_work(self) -> None:
        self._check_active()
        self._tool_history.check()
        if self._invocation.deadline is None:
            raise RuntimeError("Worker has no active invocation deadline")
        self._invocation.deadline.check()
        self._raise_observed_tool_cancellation()

    def _raise_observed_tool_failure(self) -> None:
        if self._plugin.tool_execution_error_code is not None:
            raise ToolExecutionError(self._plugin.tool_execution_error_code)

    def _raise_observed_tool_cancellation(self) -> None:
        self._raise_observed_tool_failure()
        if not self._plugin.tool_cancellation_observed:
            return
        self._resources.execution.check()
        if self._invocation.deadline is not None:
            self._invocation.deadline.check()
        # A refused budget can cause the SDK to cancel admitted siblings.
        # That secondary cancellation must not replace its owning failure.
        if self._invocation.budget is not None and self._invocation.budget.failure is not None:
            raise self._invocation.budget.failure
        raise asyncio.CancelledError

    def _check_active(self):
        self._resources.execution.check()
        task = asyncio.current_task()
        if not self._accepting or (task is not None and task.cancelling()):
            raise asyncio.CancelledError
        if self._invocation.budget is not None and self._invocation.budget.failure is not None:
            raise self._invocation.budget.failure

    async def _stop(self, deadline: datetime) -> None:
        remaining = max(0.0, (deadline - datetime.now(UTC)).total_seconds())
        with (
            bind_correlation(
                **self._diagnostic_fields, traceId=diagnostic_trace_id(self._instrumentation)
            ),
            phase(
                "worker_stop",
                deadline=asyncio.get_running_loop().time() + remaining,
            ),
        ):
            await self._stop_owned(deadline)

    async def _stop_owned(self, deadline: datetime) -> None:
        self._accepting = False
        task = self._invocation.task
        if task is not None and task is not asyncio.current_task() and not task.done():
            diagnostic_event(
                "worker_cancel_join",
                "cancelled",
                level=30,
                errorCode="allocation_stopped",
                cancellationCount=task.cancelling() + 1,
            )
            with phase("worker_cancel_join"):
                task.cancel()
                remaining = max(0.0, (deadline - datetime.now(UTC)).total_seconds())
                if remaining <= 0:
                    pending_snapshot(allocation_id=self.allocation_id)
                    raise TimeoutError("Worker stop deadline expired")
                done, _ = await asyncio.wait({task}, timeout=remaining)
                if not done:
                    pending_snapshot(allocation_id=self.allocation_id)
                    raise TimeoutError("active ADK invocation did not stop")
        runner = self._runner
        self._runner = None
        failures: list[Exception] = []
        try:
            if runner is not None:
                try:
                    with phase("runner_close"):
                        await runner.close()
                except Exception as error:
                    failures.append(error)
            try:
                with phase("session_close"):
                    await self._session_lifecycle.close()
            except Exception as error:
                failures.append(error)
            agent_skills = self._agent_skills
            if agent_skills is not None:
                try:
                    await agent_skills.close()
                except Exception as error:
                    failures.append(error)
        finally:
            exporter = self._workspace_exporter
            self._workspace_exporter = None
            if exporter is not None:
                exporter.release()
            model = self._model
            self._model = None
            if isinstance(model, OpenAICompatibleGatewayLlm):
                try:
                    await model.close()
                except Exception as error:
                    failures.append(error)
            self._agent = None
            self._feedback_client_factory = None
            self._conversation = None
            self._handoff = None
            self._initial_tools.clear()
            self._correction_tools.clear()
            self._pending_feedback = None
            self._pipeline.release()
            self._turns = None
            self._instrumentation = None
            self._agent_skills = None
            self._context = None  # type: ignore[assignment]
        if failures:
            raise failures[0]

    async def _finish_invocation_state(
        self,
        invocation_id: str,
        subtask_id: str,
        phase: InvocationPhase,
        session_id: str,
    ) -> dict[str, Any]:
        async def finish() -> dict[str, Any]:
            snapshot = await self._plugin.complete_invocation(
                invocation_id=invocation_id,
                phase=phase,
            )
            if snapshot is None:
                metrics = _empty_invocation_metrics()
                await self._worker_state.begin_invocation(
                    invocation_id=invocation_id,
                    subtask_id=subtask_id,
                    metrics=metrics,
                    summarizer_enabled=self._context.summarizer is not None,
                    compaction_enabled=self._compaction is not None,
                )
                snapshot = await self._worker_state.complete_invocation(
                    invocation_id=invocation_id,
                    phase=phase,
                    metrics=metrics,
                )
            await self._sync_worker_state(snapshot, session_id)
            return snapshot

        async def checkpoint_and_finish() -> dict[str, Any]:
            # Resource I/O has its own bounded allowance, separate from the
            # five-second State finalization budget.
            if self._resources.before_completion is not None:
                await self._resources.before_completion()
            return await asyncio.wait_for(finish(), timeout=INVOCATION_CLEANUP_TIMEOUT_SECONDS)

        task = asyncio.create_task(
            checkpoint_and_finish(),
            name="worker-invocation-state-finalize",
        )
        if await join_owned_task(task):
            with contextlib.suppress(Exception, asyncio.CancelledError):
                task.result()
            raise asyncio.CancelledError
        return task.result()

    async def _untracked_failure_completion(self, failure: WorkerFailure) -> WorkerCompletion:
        self._metrics.record_outcome("failed")
        snapshot = await self._worker_state.sync_metrics()
        return WorkerCompletion(
            apiVersion=API_VERSION,
            failure=failure,
            invocationId=f"worker-rejected-{uuid.uuid4().hex}",
            stateRevision=snapshot["stateRevision"],
        )

    async def _sync_worker_state(
        self,
        snapshot: dict[str, Any] | None = None,
        session_id: str | None = None,
    ) -> None:
        if snapshot is None:
            snapshot = await self._worker_state.sync_metrics()
        if session_id is None:
            session_id = self._session_lifecycle.active_session_id
        if session_id is None:
            return
        session = await self._session_service.get_session(
            app_name=self._app_name,
            user_id=self._user_id,
            session_id=session_id,
            config=GetSessionConfig(num_recent_events=0),
        )
        if session is None:
            return
        await self._session_service.append_event(
            session,
            Event(
                invocationId=f"state-{uuid.uuid4().hex}",
                author="contractor_runtime",
                actions=EventActions(stateDelta={"contractor": snapshot}),
            ),
        )


def _clear_artifact_observation_logs(tools: Mapping[str, Any]) -> None:
    for tool in tools.values():
        clear = getattr(tool, "clear_artifact_observations", None)
        if callable(clear):
            clear()


def _record_worker_error(
    instrumentation: RuntimeInstrumentation | None,
    error_type: str,
) -> None:
    span = start_isolated_span(
        instrumentation,
        "contractor.worker.error",
        {"operation.kind": "worker_error", "error.type": error_type},
    )
    end_isolated_span(span, outcome="failed")


def _invocation_count_attributes(snapshot: Mapping[str, Any], invocation_id: str) -> dict[str, int]:
    invocation = snapshot.get("currentInvocation")
    if not isinstance(invocation, Mapping) or invocation.get("invocationId") != invocation_id:
        invocation = snapshot.get("lastCompletedInvocation")
    if not isinstance(invocation, Mapping) or invocation.get("invocationId") != invocation_id:
        return {}
    metrics = invocation.get("metrics")
    if not isinstance(metrics, Mapping):
        return {}
    result: dict[str, int] = {}
    for source, target in (
        ("modelCalls", "counts.model_calls"),
        ("toolCalls", "counts.tool_calls"),
    ):
        value = metrics.get(source)
        if type(value) is int and value >= 0:
            result[target] = value
    return result


def _empty_invocation_metrics() -> dict[str, Any]:
    return {
        "modelCalls": 0,
        "modelErrors": 0,
        "inputTokens": 0,
        "outputTokens": 0,
        "totalTokens": 0,
        "cachedInputTokens": 0,
        "tokenUsageUnavailable": 0,
        "toolCalls": 0,
        "toolErrors": 0,
        "tools": {},
        "truncated": False,
    }
