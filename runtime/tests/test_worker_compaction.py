"""compact@1 through the production ADK Worker coordinator (V417-003)."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fakes.model import json_result, scripted_model, text_result, tool_call
from fakes.worker_state import WorkerState
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event, EventActions
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from test_adk_runtime import (
    SECRET,
    CapturingScriptedLlm,
    FeedbackModel,
    assert_balanced_tool_calls,
    build_context,
    stage_request,
)

from contractor_runtime.contracts.base import WorkerSessionMode
from contractor_runtime.contracts.settings import (
    CompactWorkerContextManagement,
    ModelPolicyRef,
    ResolvedInstructions,
    ResolvedModelPolicy,
)
from contractor_runtime.core.input_errors import ToolInputError
from contractor_runtime.factories import WorkerBuildContext
from contractor_runtime.llm.request import encode_request
from contractor_runtime.reasoning import (
    MAX_REASONING_PART_BYTES,
    MAX_REASONING_TOTAL_BYTES,
    REASONING_TRUNCATED_MEMBER,
    TRUNCATION_MARKER,
    tagged_size,
)
from contractor_runtime.worker import compaction as compaction_module
from contractor_runtime.worker.compaction import (
    HISTORY_TOOL_NAME,
    MARKER_AUTHOR,
    MARKER_METADATA_KEY,
    MAX_COMPACTION_SUMMARY_BYTES,
    MAX_HISTORY_PAGE_BYTES,
    MAX_HISTORY_PAGE_GROUPS,
    MAX_RECENT_GROUPS_BYTES,
    MAX_RETAINED_HISTORY_BYTES,
    MAX_RETAINED_HISTORY_GROUPS,
    CompactionCoordinator,
    ContextArchive,
    WorkerCompactionError,
    _history_page,
    compaction_boundary,
)
from contractor_runtime.worker.factory import AdkWorkerRuntimeFactory
from contractor_runtime.worker.runtime import AdkWorkerRuntime

COMPACTOR_MODEL = "worker-compactor-model"
# min(floor(1000 * 0.5), 1000 - 100)
BOUNDARY = 500


def usage(response: LlmResponse, prompt: int | None) -> LlmResponse:
    response.usage_metadata = (
        None
        if prompt is None
        else types.GenerateContentResponseUsageMetadata(
            prompt_token_count=prompt, candidates_token_count=3, total_token_count=prompt + 3
        )
    )
    return response


def step(tag: str, prompt: int | None, *, call_id: str | None = None) -> LlmResponse:
    return usage(tool_call("step", {"tag": tag}, call_id=call_id or f"call-{tag}"), prompt)


def summary(text: str) -> LlmResponse:
    return json_result({"summary": text})


def compactor_policy() -> ResolvedModelPolicy:
    return ResolvedModelPolicy(
        ref=ModelPolicyRef(policyId="compactor", version="1", digest="sha256:" + "c" * 64),
        model=COMPACTOR_MODEL,
        contextWindowTokens=131_072,
        maxOutputTokens=2048,
        maxModelCalls=1,
        maxTotalTokens=140_000,
        temperature=0.0,
    )


def compaction(
    *,
    keep: int = 1,
    max_compactions: int = 8,
    ratio: float = 0.5,
    include_reasoning: bool = False,
) -> CompactWorkerContextManagement:
    return CompactWorkerContextManagement(
        strategy="compact@1",
        instructions=ResolvedInstructions(
            ref="instructions/worker-compaction.md",
            digest="sha256:" + "d" * 64,
            text='Keep {decisions} and exact references; JSON: {"summary": "text"}.',
        ),
        includeReasoning=include_reasoning,
        contextWindowRatio=ratio,
        keepRecentGroups=keep,
        maxCompactions=max_compactions,
    )


def compact_context(
    tmp_path: Path,
    state: WorkerState,
    tools: dict[str, object],
    *,
    keep: int = 1,
    max_compactions: int = 8,
    max_model_calls: int = 32,
    max_tool_calls: int = 32,
    max_total_tokens: int = 1_000_000,
    compactor_calls: int = 1,
    compactor_tokens: int = 140_000,
) -> WorkerBuildContext:
    tmp_path.mkdir(parents=True, exist_ok=True)
    context = build_context(tmp_path, state, tools)
    return replace(
        context,
        worker_session_mode=WorkerSessionMode.ISOLATED,
        model_policy=context.model_policy.model_copy(
            update={
                "context_window_tokens": 1000,
                "max_output_tokens": 100,
                "max_model_calls": max_model_calls,
                "max_tool_calls": max_tool_calls,
                "max_total_tokens": max_total_tokens,
            }
        ),
        compaction=compaction(keep=keep, max_compactions=max_compactions),
        compactor_model_policy=compactor_policy().model_copy(
            update={"max_model_calls": compactor_calls, "max_total_tokens": compactor_tokens}
        ),
    )


async def compact_runtime(
    tmp_path: Path,
    state: WorkerState,
    tools: dict[str, object],
    model: object,
    compactor: object,
    **options: Any,
) -> AdkWorkerRuntime:
    context = compact_context(tmp_path, state, tools, **options)

    def select_model(build: WorkerBuildContext) -> object:
        return compactor if build.model_policy.model == COMPACTOR_MODEL else model

    runtime = await AdkWorkerRuntimeFactory(select_model).create(context)  # type: ignore[arg-type]
    assert isinstance(runtime, AdkWorkerRuntime)
    return runtime


def test_instruction_deduplication_across_compaction(tmp_path: Path) -> None:
    async def run() -> None:
        model = CapturingScriptedLlm(
            model="worker-model",
            responses=[step("a", 100), step("b", 500), usage(text_result("done"), 100)],
        )
        compactor = scripted_model([summary("Step a complete")])
        runtime = await compact_runtime(
            tmp_path, WorkerState(), {"step": recording_step([])}, model, compactor
        )
        try:
            instruction = runtime._context.instruction
            request = stage_request().model_copy(update={"instructions": instruction})
            assert (await runtime.invoke(request)).failure is None
            (compressed,) = compactor.requests
            assert (
                instruction
                in json.loads(compressed["contentText"].split("\n", 1)[1])["checkpoint"]["subtask"]
            )
            last = model.requests[-1]
            assert "Context checkpoint 1" in last["contentText"]
            assert instruction in last["systemInstruction"]
            assert instruction not in last["contentText"]
            assert "input-r1" in last["contentText"]
        finally:
            await finish(runtime)

    asyncio.run(run())


def recording_step(effects: list[str]):
    async def step(tag: str) -> dict[str, Any]:
        """Record one externally visible effect for the tag."""
        effects.append(tag)
        return {"recorded": tag, "ordinal": len(effects)}

    return step


async def session_events(runtime: AdkWorkerRuntime) -> list[Event]:
    session_id = runtime._session_lifecycle.active_session_id
    if session_id is None:
        raise AssertionError("no active session")
    session = await runtime._session_service.get_session(
        app_name=runtime._app_name, user_id=runtime._user_id, session_id=session_id
    )
    assert session is not None
    return list(session.events)


def markers(events: list[Event]) -> list[Event]:
    return [
        event
        for event in events
        if event.author == MARKER_AUTHOR and MARKER_METADATA_KEY in (event.custom_metadata or {})
    ]


def tool_ids(payload: dict[str, Any]) -> list[str]:
    return [message["tool_call_id"] for message in payload["messages"] if message["role"] == "tool"]


def page_bytes(page: dict[str, Any]) -> int:
    return len(json.dumps(page, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def finish(runtime: AdkWorkerRuntime) -> Any:
    return runtime.finalize(datetime.now(UTC) + timedelta(seconds=10))


def test_result_feedback_survives_checkpoint_once(tmp_path: Path) -> None:
    async def run() -> None:
        effects: list[str] = []
        model = CapturingScriptedLlm(
            model="worker-model",
            responses=[
                step("one", 100),
                step("two", 100),
                usage(text_result("Ready."), 500),
                usage(text_result("No further changes."), 100),
            ],
        )
        compactor = scripted_model([summary("Two records completed.")], model=COMPACTOR_MODEL)
        runtime = await compact_runtime(
            tmp_path, WorkerState(), {"step": recording_step(effects)}, model, compactor
        )
        checks = []

        async def check(allocation_id, body):
            checks.append((allocation_id, body))
            return {"kind": "missing_required", "slot": "report"}

        runtime._feedback_client_factory = lambda *_: SimpleNamespace(
            allocation_id="test", transport=SimpleNamespace(check_result_artifacts=check)
        )
        request = stage_request().model_copy(update={"check_result_artifacts": True})
        try:
            result = await runtime.invoke(request)
            assert result.failure is None
            assert len(checks) == 2
            assert effects == ["one", "two"]
            assert len(compactor.requests) == 1
            assert all(
                "required deliverable" not in item["contentText"] for item in compactor.requests
            )
            delivered = [
                item for item in model.requests if "required deliverable" in item["contentText"]
            ]
            assert len(delivered) == 1
            assert "Context checkpoint 1" in delivered[0]["contentText"]
            assert delivered[0]["toolNames"] == [HISTORY_TOOL_NAME]
            assert not model.requests[-1]["hasResponseSchema"]
        finally:
            await finish(runtime)

    asyncio.run(run())


def test_boundary_uses_ratio_and_output_reserve() -> None:
    policy = compactor_policy().model_copy(
        update={"context_window_tokens": 1000, "max_output_tokens": 100}
    )
    assert compaction_boundary(policy, 0.5) == 500
    assert compaction_boundary(policy, 0.95) == 900


@pytest.mark.parametrize("total", [140_000, 80_000])
def test_checkpoint_selects_only_the_prefix_that_fits_the_request(
    tmp_path: Path, total: int
) -> None:
    async def run() -> None:
        effects: list[str] = []
        tags = ["first", "second", "recent"]
        responses = []
        for tag in tags:
            response = step(tag, 500 if tag == "recent" else 100)
            assert response.content is not None and response.content.parts is not None
            if tag != "recent":
                response.content.parts.insert(0, types.Part(text=tag + 'я"\\' * 9000))
            responses.append(response)
        model = CapturingScriptedLlm(
            model="worker-model", responses=[*responses, usage(text_result("done"), 100)]
        )
        compactor = CapturingScriptedLlm(
            model=COMPACTOR_MODEL, responses=[summary("First step complete")]
        )
        runtime = await compact_runtime(
            tmp_path,
            WorkerState(),
            {"step": recording_step(effects)},
            model,
            compactor,
            compactor_tokens=total,
        )
        try:
            result = await runtime.invoke(stage_request())
            assert effects == tags
            if total == 80_000:
                assert result.failure is not None and not result.failure.retryable
                assert "input_capacity" in result.failure.message
                assert not compactor.payloads
                return
            assert result.failure is None
            (payload,) = compactor.payloads
            assert len(encode_request(payload)) + 1024 + 2048 <= 131_072
            document = json.loads(compactor.requests[0]["contentText"].split("\n", 1)[1])
            (group,) = document["history"]
            assert group["group"] == 1
            assert len(group["events"]) == 2
            assert "first" in group["events"][0]["parts"][0]["text"]
            continuation = next(
                item for item in model.payloads if "Context checkpoint 1" in json.dumps(item)
            )
            assert tool_ids(continuation) == ["call-second", "call-recent"]
            assert_balanced_tool_calls(continuation)
        finally:
            await finish(runtime)

    asyncio.run(run())


@pytest.mark.parametrize("groups", [1, 2, 3, 4, 5, 6])
def test_early_checkpoint_preserves_the_entire_recent_window(tmp_path: Path, groups: int) -> None:
    async def run() -> None:
        effects: list[str] = []
        tags = [f"step-{index}" for index in range(groups)]
        model = CapturingScriptedLlm(
            model="worker-model",
            responses=[
                *(step(tag, 500 if index == groups - 1 else 100) for index, tag in enumerate(tags)),
                usage(text_result("done"), 100),
            ],
        )
        compactor = scripted_model([summary("Earlier steps recorded")], model=COMPACTOR_MODEL)
        runtime = await compact_runtime(
            tmp_path, WorkerState(), {"step": recording_step(effects)}, model, compactor, keep=4
        )
        try:
            result = await runtime.invoke(stage_request())
            assert effects == tags
            if groups <= 4:
                assert result.failure is not None
                assert result.failure.code == "worker_compaction_failed"
                assert "ineffective" in result.failure.message
                assert compactor.requests == []
            else:
                assert result.failure is None
                assert len(compactor.requests) == 1
                continuation = next(
                    payload
                    for payload in model.payloads
                    if "Context checkpoint 1" in json.dumps(payload)
                )
                retained = [
                    json.loads(message["content"])["recorded"]
                    for message in continuation["messages"]
                    if message["role"] == "tool"
                ]
                assert retained == tags[-4:]
                assert_balanced_tool_calls(continuation)
        finally:
            await finish(runtime)

    asyncio.run(run())


@pytest.mark.parametrize("prompt", [100, None])
def test_tool_windows_compact_after_parallel_settlement(
    tmp_path: Path, prompt: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    sdk_calls: list[tuple[str, int, int]] = []
    increment = InvocationContext.increment_llm_call_count

    def observe_sdk_counter(context: InvocationContext) -> None:
        increment(context)
        if context.agent.name == "contractor_worker":
            sdk_calls.append(
                (
                    context.invocation_id,
                    context._invocation_cost_manager._number_of_llm_calls,
                    context.run_config.max_llm_calls,
                )
            )

    monkeypatch.setenv("ADK_MAX_LLM_CALLS", "1")
    monkeypatch.setattr(InvocationContext, "increment_llm_call_count", observe_sdk_counter)

    async def scenario() -> None:
        effects: list[str] = []
        state = WorkerState()
        parallel = step("b", prompt)
        parallel.content.parts.extend(step("overflow", prompt).content.parts)
        model = CapturingScriptedLlm(
            model="worker-model",
            responses=[
                step("a", prompt),
                parallel,
                step("c", prompt),
                step("d", prompt),
                usage(text_result("done"), prompt),
            ],
        )
        compactor = scripted_model(
            [summary("a recorded"), summary("a, b and c recorded; overflow not executed")],
            model=COMPACTOR_MODEL,
        )
        runtime = await compact_runtime(
            tmp_path, state, {"step": recording_step(effects)}, model, compactor, max_tool_calls=2
        )
        try:
            result = await runtime.invoke(stage_request())
            assert result.failure is None, result.failure
            assert result.result.result == "done"
            assert result.result.summarized is False
            assert effects == ["a", "b", "c", "d"]
            assert len(compactor.requests) == 2
            assert "tool_call_not_executed" in compactor.requests[1]["contentText"]
            for payload in model.payloads:
                assert_balanced_tool_calls(payload)
            assert tool_ids(model.payloads[2]) == ["call-b", "call-overflow"]
            report = state.metrics.build_report(
                report_id="worker-report", duration_ms=1, compaction=state.compaction_progress()
            )
            budget = report.metrics.worker_budget
            assert budget.max_tool_calls == 2
            assert budget.observed_tool_calls == 4
            assert budget.observed_model_calls == 7
            progress = report.compaction
            assert progress is not None and progress.phase == "applied"
            assert progress.after_prompt.prompt_tokens == prompt
            assert progress.before_prompt.prompt_tokens == prompt
            assert report.metrics.model_phases.main.model_calls == 5
            assert report.metrics.model_phases.main.token_usage_unavailable == (
                5 if prompt is None else 0
            )
            assert budget.exhausted is None
            # Each new SDK turn owns a fresh LLM counter; the logical budget above
            # still charges all main and compactor calls cumulatively.
            assert [count for _, count, _ in sdk_calls] == [1, 2, 1, 2, 1]
            assert len({identifier for identifier, _, _ in sdk_calls}) == 3
            assert {limit for _, _, limit in sdk_calls} == {32}
        finally:
            await finish(runtime)

    asyncio.run(scenario())


def test_isolated_worker_continues_through_two_checkpoints(tmp_path: Path) -> None:
    """A2: one logical invocation, side effects once, one terminal result."""

    async def scenario() -> None:
        effects: list[str] = []
        state = WorkerState()
        model = CapturingScriptedLlm(
            model="worker-model",
            responses=[
                step("a", 100),
                step("b", 200),
                step("c", 600),
                step("d", 150),
                step("e", 650),
                usage(text_result("done"), 120),
            ],
        )
        compactor = scripted_model(
            [summary("S1: a and b recorded"), summary("S2: a to d recorded")],
            model=COMPACTOR_MODEL,
        )
        runtime = await compact_runtime(
            tmp_path, state, {"step": recording_step(effects)}, model, compactor
        )
        try:
            task = asyncio.current_task()
            result = await runtime.invoke(stage_request())
            assert asyncio.current_task() is task
            assert result.failure is None, result.failure
            assert result.result is not None
            assert result.result.result == "done"
            assert result.result.summarized is False
            assert effects == ["a", "b", "c", "d", "e"]

            assert len(compactor.requests) == 2
            assert compactor.requests[0]["toolNames"] == []
            assert compactor.requests[0]["hasResponseSchema"] is True
            assert compaction().instructions.text in compactor.requests[0]["systemInstruction"]
            for request in compactor.requests:
                assert (
                    f"at most {MAX_COMPACTION_SUMMARY_BYTES} bytes of UTF-8"
                    in request["systemInstruction"]
                )
            first_input = compactor.requests[0]["contentText"]
            assert '"tag":"a"' in first_input and '"tag":"b"' in first_input
            assert '"tag":"c"' not in first_input
            second_input = compactor.requests[1]["contentText"]
            assert "S1: a and b recorded" in second_input
            assert '"tag":"c"' in second_input and '"tag":"d"' in second_input
            assert '"tag":"a"' not in second_input

            # Main requests: 6 normal; the projection replaces
            # compacted groups by the checkpoint and keeps calls balanced.
            payloads = model.payloads
            assert len(payloads) == 6
            for payload in payloads:
                assert_balanced_tool_calls(payload)
            assert tool_ids(payloads[3]) == ["call-c"]
            assert tool_ids(payloads[4]) == ["call-c", "call-d"]
            assert tool_ids(payloads[5]) == ["call-e"]
            checkpoint = payloads[5]["messages"]
            first_user = next(message for message in checkpoint if message["role"] == "user")
            text = json.dumps(first_user["content"])
            assert "Build a report" in text and "S2: a to d recorded" in text
            assert HISTORY_TOOL_NAME in text
            assert "S1: a and b recorded" not in json.dumps(checkpoint)
            assert HISTORY_TOOL_NAME in {
                tool["function"]["name"] for tool in payloads[0].get("tools", [])
            }

            report = state.metrics.build_report(
                report_id="worker-report", duration_ms=1, compaction=state.compaction_progress()
            )
            assert report.metrics.worker_budget is not None
            # 6 main + 2 compactor, each counted once.
            phases = report.metrics.model_phases
            assert phases is not None
            assert (
                phases.main.model_calls,
                phases.compaction.model_calls,
                phases.finalization.model_calls,
            ) == (6, 2, 0)
            assert (
                sum(v.total_tokens for v in (phases.main, phases.compaction, phases.finalization))
                == report.metrics.total_tokens
            )
            progress = report.compaction
            assert progress is not None
            assert (
                progress.phase,
                progress.generation,
                progress.attempts,
                progress.failures,
            ) == ("applied", 2, 2, 0)
            assert progress.before_prompt.generation == 1
            assert progress.before_prompt.prompt_tokens == 650
            assert progress.after_prompt.generation == 2
            assert progress.after_prompt.prompt_tokens == 120
            assert phases.compaction.model_calls == 2
            exported = await runtime._worker_state.snapshot()
            assert exported["lastCompletedInvocation"]["compaction"] == progress.model_dump(
                by_alias=True, exclude_none=True
            )
            assert "S2: a to d recorded" not in json.dumps(exported)
            assert "S1: a and b recorded" not in report.model_dump_json()
            assert report.metrics.worker_budget.observed_model_calls == 8
            assert report.metrics.worker_budget.observed_tool_calls == 5
            assert runtime._compaction is not None and not runtime._compaction.active
        finally:
            await finish(runtime)

    asyncio.run(scenario())


def test_checkpoint_markers_commit_once_per_cycle(tmp_path: Path) -> None:
    async def scenario() -> None:
        effects: list[str] = []
        model = scripted_model(
            [step("a", 100), step("b", 600), step("c", 100), usage(text_result("ok"), 90)],
            model="worker-model",
        )
        compactor = scripted_model([summary("S1")], model=COMPACTOR_MODEL)
        runtime = await compact_runtime(
            tmp_path, WorkerState(), {"step": recording_step(effects)}, model, compactor
        )
        observed: list[list[Event]] = []
        original = runtime._compaction.end  # type: ignore[union-attr]

        def capture_end() -> None:
            observed.append([])
            original()

        try:
            events_before_end: list[Event] = []

            runtime._compaction.end = capture_end  # type: ignore[method-assign,union-attr]
            complete = runtime._pipeline.finish

            async def capture_before_completion(**kwargs: Any):
                events_before_end.extend(await session_events(runtime))
                return await complete(**kwargs)

            runtime._pipeline.finish = capture_before_completion  # type: ignore[method-assign]
            result = await runtime.invoke(stage_request())
            assert result.result is not None, result.failure
            committed = markers(events_before_end)
            assert len(committed) == 1
            metadata = committed[0].custom_metadata[MARKER_METADATA_KEY]  # type: ignore[index]
            assert metadata == {"generation": 1, "firstGroup": 1, "lastGroup": 1}
            assert committed[0].content is None
            assert observed == [[]]
        finally:
            await finish(runtime)

    asyncio.run(scenario())


def test_missing_usage_never_triggers_an_estimated_compaction(tmp_path: Path) -> None:
    async def scenario() -> None:
        effects: list[str] = []
        model = scripted_model(
            [step("a", None), step("b", None), usage(text_result("ok"), None)],
            model="worker-model",
        )
        compactor = scripted_model([], model=COMPACTOR_MODEL)
        runtime = await compact_runtime(
            tmp_path, WorkerState(), {"step": recording_step(effects)}, model, compactor
        )
        try:
            result = await runtime.invoke(stage_request())
            assert result.result is not None, result.failure
            assert compactor.requests == []
            assert effects == ["a", "b"]
        finally:
            await finish(runtime)

    asyncio.run(scenario())


@pytest.mark.parametrize("tool_boundary", [False, True])
def test_high_usage_without_eligible_prefix_fails_explicitly(
    tmp_path: Path, tool_boundary: bool
) -> None:
    async def scenario() -> None:
        effects: list[str] = []
        model = scripted_model([step("a", 100 if tool_boundary else 900)], model="worker-model")
        compactor = scripted_model([], model=COMPACTOR_MODEL)
        runtime = await compact_runtime(
            tmp_path,
            WorkerState(),
            {"step": recording_step(effects)},
            model,
            compactor,
            keep=4,
            max_tool_calls=1 if tool_boundary else 32,
        )
        try:
            result = await runtime.invoke(stage_request())
            assert result.failure is not None
            assert result.failure.code == "worker_compaction_failed"
            assert "ineffective" in result.failure.message
            assert compactor.requests == []
            assert len(model.requests) == 1
        finally:
            await finish(runtime)

    asyncio.run(scenario())


def test_ineffective_checkpoint_keeps_marker_and_stops_before_dispatch(tmp_path: Path) -> None:
    async def scenario() -> None:
        effects: list[str] = []
        model = scripted_model(
            [step("a", 100), step("b", 600), step("c", 700)], model="worker-model"
        )
        compactor = scripted_model([summary("S1")], model=COMPACTOR_MODEL)
        state = WorkerState()
        runtime = await compact_runtime(
            tmp_path, state, {"step": recording_step(effects)}, model, compactor
        )
        appended: list[Event] = []
        append = runtime._session_service.append_event

        async def recording_append(session: Any, event: Event) -> Event:
            stored = await append(session, event)
            appended.append(event)
            return stored

        runtime._session_service.append_event = recording_append  # type: ignore[method-assign]
        try:
            result = await runtime.invoke(stage_request())
            assert result.failure is not None
            assert result.failure.code == "worker_compaction_failed"
            assert "ineffective" in result.failure.message
            # The response that proved ineffectiveness requested c; it never ran.
            assert effects == ["a", "b"]
            assert len(markers(appended)) == 1
            report = state.metrics.build_report(
                report_id="worker-report", duration_ms=1, compaction=state.compaction_progress()
            )
            assert report.metrics.worker_budget is not None
            assert report.metrics.worker_budget.observed_model_calls == 4
        finally:
            await finish(runtime)

    asyncio.run(scenario())


def oversized_summary() -> LlmResponse:
    return summary("x" * (MAX_COMPACTION_SUMMARY_BYTES + 1))


def output_limited() -> LlmResponse:
    response = summary("cut")
    response.finish_reason = types.FinishReason.MAX_TOKENS
    return response


@pytest.mark.parametrize(
    ("response", "cause"),
    [
        (text_result(""), "empty_output"),
        (text_result("not json"), "invalid_output"),
        (text_result('{"summary":"A","summary":"B"}'), "invalid_output"),
        (json_result({"summary": "S", "refs": []}), "invalid_output"),
        (json_result({"summary": "   "}), "invalid_output"),
        (oversized_summary(), "summary_too_large"),
        (output_limited(), "output_limit_exceeded"),
        (summary(SECRET), "unsafe_output"),
    ],
)
def test_rejected_compactor_output_adds_no_marker_and_no_later_calls(
    tmp_path: Path, response: LlmResponse, cause: str
) -> None:
    async def scenario() -> None:
        effects: list[str] = []
        model = scripted_model([step("a", 100), step("b", 600)], model="worker-model")
        compactor = scripted_model([response], model=COMPACTOR_MODEL)
        runtime = await compact_runtime(
            tmp_path, WorkerState(), {"step": recording_step(effects)}, model, compactor
        )
        budgets = []
        appended: list[Event] = []
        append = runtime._session_service.append_event

        async def recording_append(session: Any, event: Event) -> Event:
            budgets.append(runtime._invocation.budget)
            appended.append(event)
            return await append(session, event)

        runtime._session_service.append_event = recording_append  # type: ignore[method-assign]
        try:
            result = await runtime.invoke(stage_request())
            assert result.failure is not None
            assert result.failure.code == "worker_compaction_failed"
            report = runtime._context.state.metrics.build_report(
                report_id="report",
                duration_ms=1,
                compaction=runtime._worker_state.compaction_progress(),
            )
            assert report.compaction is not None
            assert (
                report.compaction.phase,
                report.compaction.attempts,
                report.compaction.failures,
            ) == ("failed", 1, 1)
            assert report.compaction.last_cause == cause
            assert report.compaction.after_prompt is None
            assert f"({cause})" in result.failure.message
            assert result.failure.retryable
            assert markers(appended) == []
            assert budgets and all(b.checkpoint_generation == 0 for b in budgets)
            assert all(b.checkpoint_model_calls == b.checkpoint_tool_calls == 0 for b in budgets)
            assert len(model.requests) == 2
            assert effects == ["a", "b"]
        finally:
            await finish(runtime)

    asyncio.run(scenario())


@pytest.mark.parametrize("tool_boundary", [False, True])
def test_cycle_ceiling_is_a_non_retryable_context_limit(
    tmp_path: Path, tool_boundary: bool
) -> None:
    async def scenario() -> None:
        effects: list[str] = []
        model = scripted_model(
            [
                step("a", 100),
                step("b", 100 if tool_boundary else 600),
                step("c", 100),
                step("d", 100 if tool_boundary else 600),
            ],
            model="worker-model",
        )
        compactor = scripted_model([summary("S1")], model=COMPACTOR_MODEL)
        runtime = await compact_runtime(
            tmp_path,
            WorkerState(),
            {"step": recording_step(effects)},
            model,
            compactor,
            max_compactions=1,
            max_tool_calls=2 if tool_boundary else 32,
        )
        try:
            result = await runtime.invoke(stage_request())
            assert result.failure is not None
            assert result.failure.code == "worker_context_limit_exceeded"
            assert not result.failure.retryable
            assert len(compactor.requests) == 1
            assert effects == ["a", "b", "c", "d"]
        finally:
            await finish(runtime)

    asyncio.run(scenario())


@pytest.mark.parametrize("tool_boundary", [False, True])
def test_compactor_call_exhausting_the_worker_budget_keeps_budget_code(
    tmp_path: Path, tool_boundary: bool
) -> None:
    async def scenario() -> None:
        model = scripted_model(
            [step("a", 100), step("b", 100 if tool_boundary else 600)], model="worker-model"
        )
        compactor = scripted_model([summary("S1")], model=COMPACTOR_MODEL)
        runtime = await compact_runtime(
            tmp_path,
            WorkerState(),
            {"step": recording_step([])},
            model,
            compactor,
            max_model_calls=2,
            max_tool_calls=2 if tool_boundary else 32,
            max_total_tokens=206 if tool_boundary else 706,
        )
        try:
            result = await runtime.invoke(stage_request())
            assert result.failure is not None
            assert result.failure.code == "worker_budget_exhausted"
            assert compactor.requests == []
        finally:
            await finish(runtime)

    asyncio.run(scenario())


def test_history_tool_reads_compacted_groups_with_tool_budget(tmp_path: Path) -> None:
    async def scenario() -> None:
        async def secret_step(tag: str) -> dict[str, Any]:
            """Return a value that carries a private setting."""
            return {"recorded": tag, "token": SECRET}

        model = CapturingScriptedLlm(
            model="worker-model",
            responses=[
                step("a", 100),
                step("b", 600),
                usage(tool_call(HISTORY_TOOL_NAME, {"group": 1}, call_id="history-1"), 100),
                usage(tool_call(HISTORY_TOOL_NAME, {"group": 2}, call_id="history-2"), 100),
                usage(text_result("ok"), 100),
            ],
        )
        compactor = scripted_model([summary("S1")], model=COMPACTOR_MODEL)
        state = WorkerState()
        runtime = await compact_runtime(tmp_path, state, {"step": secret_step}, model, compactor)
        try:
            result = await runtime.invoke(stage_request())
            assert result.result is not None, result.failure
            history = {
                message["tool_call_id"]: json.loads(message["content"])
                for message in model.payloads[4]["messages"]
                if message["role"] == "tool"
            }
            page = history["history-1"]
            assert page["historical"] is True
            assert page["lastCompactedGroup"] == 1
            assert [item["group"] for item in page["groups"]] == [1]
            assert {"tag": "a"} in [
                part["functionCall"]["args"]
                for event in page["groups"][0]["events"]
                for part in event["parts"]
                if "functionCall" in part
            ]
            assert SECRET not in json.dumps(page)
            assert history["history-2"]["error"]["code"] == "invalid_history_group"
            report = state.metrics.build_report(
                report_id="worker-report", duration_ms=1, compaction=state.compaction_progress()
            )
            assert report.metrics.worker_budget is not None
            assert report.metrics.worker_budget.observed_tool_calls == 4
        finally:
            await finish(runtime)

    asyncio.run(scenario())


@pytest.mark.parametrize("stored", [True, False])
def test_lost_marker_acknowledgement_reconciles_or_fails_before_continuation(
    tmp_path: Path, stored: bool
) -> None:
    async def scenario() -> None:
        effects: list[str] = []
        model = scripted_model(
            [step("a", 100), step("b", 600), step("c", 100), usage(text_result("ok"), 90)],
            model="worker-model",
        )
        compactor = scripted_model([summary("S1")], model=COMPACTOR_MODEL)
        runtime = await compact_runtime(
            tmp_path,
            WorkerState(),
            {"step": recording_step(effects)},
            model,
            compactor,
            max_model_calls=3,
            max_tool_calls=2,
        )
        budgets = []
        append = runtime._session_service.append_event

        async def lossy_append(session: Any, event: Event) -> Event:
            if not markers([event]):
                return await append(session, event)
            budgets.append(runtime._invocation.budget)
            if stored:
                await append(session, event)
            raise ConnectionError("acknowledgement lost")

        runtime._session_service.append_event = lossy_append  # type: ignore[method-assign]
        try:
            result = await runtime.invoke(stage_request())
            if stored:
                assert result.result is not None, result.failure
                assert effects == ["a", "b", "c"]
            else:
                assert result.failure is not None
                assert result.failure.code == "worker_compaction_failed"
                assert "(marker_not_committed)" in result.failure.message
                assert effects == ["a", "b"]
                assert len(model.requests) == 2
            assert len(budgets) == 1
            assert budgets[0].checkpoint_generation == int(stored)
            assert budgets[0].checkpoint_model_calls == (3 if stored else 0)
            assert budgets[0].checkpoint_tool_calls == (2 if stored else 0)
            assert not runtime._session_lifecycle.failed
        finally:
            await finish(runtime)

    asyncio.run(scenario())


def test_conflicting_marker_identity_fences_the_session(tmp_path: Path) -> None:
    async def scenario() -> None:
        model = scripted_model([step("a", 100), step("b", 600)], model="worker-model")
        compactor = scripted_model([summary("S1")], model=COMPACTOR_MODEL)
        runtime = await compact_runtime(
            tmp_path, WorkerState(), {"step": recording_step([])}, model, compactor
        )
        append = runtime._session_service.append_event

        async def conflicting_append(session: Any, event: Event) -> Event:
            if not markers([event]):
                return await append(session, event)
            # Same ID, different content: an equal ID never proves the append.
            await append(session, event.model_copy(update={"author": "other"}))
            raise ConnectionError("acknowledgement lost")

        runtime._session_service.append_event = conflicting_append  # type: ignore[method-assign]
        try:
            result = await runtime.invoke(stage_request())
            assert result.failure is not None
            assert result.failure.code == "worker_compaction_failed"
            assert "(marker_unverified)" in result.failure.message
            assert runtime._session_lifecycle.failed
            assert not runtime._accepting
        finally:
            await finish(runtime)

    asyncio.run(scenario())


@pytest.mark.parametrize("tool_boundary", [False, True])
def test_cancellation_during_compactor_call_adds_no_marker(
    tmp_path: Path, tool_boundary: bool
) -> None:
    async def scenario() -> None:
        effects: list[str] = []
        model = scripted_model(
            [step("a", 100), step("b", 100 if tool_boundary else 600)], model="worker-model"
        )
        compactor = scripted_model([summary("S1")], model=COMPACTOR_MODEL, block=True)
        runtime = await compact_runtime(
            tmp_path,
            WorkerState(),
            {"step": recording_step(effects)},
            model,
            compactor,
            max_tool_calls=2 if tool_boundary else 32,
        )
        appended: list[Event] = []
        append = runtime._session_service.append_event

        async def recording_append(session: Any, event: Event) -> Event:
            appended.append(event)
            return await append(session, event)

        runtime._session_service.append_event = recording_append  # type: ignore[method-assign]
        try:
            task = asyncio.create_task(runtime.invoke(stage_request()))
            await asyncio.wait_for(compactor.blocked.wait(), timeout=10)
            runtime.cancel_active(task)
            with pytest.raises(asyncio.CancelledError):
                await task
            assert markers(appended) == []
            assert effects == ["a", "b"]
            assert runtime._compaction is not None and not runtime._compaction.active
            assert runtime._invocation.task is None
            assert not runtime._invocation.lock.locked()
        finally:
            await finish(runtime)

    asyncio.run(scenario())


# Archive, projection and page bounds on the production structures.


def model_event(event_id: str, parts: list[types.Part], **fields: Any) -> Event:
    return Event(
        id=event_id,
        author="contractor_worker",
        invocation_id="sdk-1",
        content=types.Content(role="model", parts=parts),
        **fields,
    )


def call_event(event_id: str, *call_ids: str, name: str = "step") -> Event:
    return model_event(
        event_id,
        [
            types.Part(function_call=types.FunctionCall(id=call_id, name=name, args={}))
            for call_id in call_ids
        ],
    )


def reply_event(event_id: str, *call_ids: str, name: str = "step", value: Any = None) -> Event:
    return Event(
        id=event_id,
        author="contractor_worker",
        invocation_id="sdk-1",
        content=types.Content(
            role="user",
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id=call_id, name=name, response={"value": value}
                    )
                )
                for call_id in call_ids
            ],
        ),
    )


def archive() -> ContextArchive:
    return ContextArchive(secrets=(SECRET,), skill_tools=frozenset({"load_skill"}))


@pytest.mark.parametrize(
    ("events", "reason"),
    [
        ([call_event("e1", "c1"), call_event("e1", "c2")], "duplicate_event"),
        ([model_event("e1", [types.Part(text="x")], partial=True)], "partial_event"),
        ([model_event("e1", [types.Part(text="x")], error_code="ERR")], "error_event"),
        ([model_event("e1", [types.Part(text="x")], branch="other")], "foreign_scope"),
        (
            [
                model_event(
                    "e1",
                    [types.Part(text="x")],
                    actions=EventActions(
                        compaction={
                            "start_timestamp": 0.0,
                            "end_timestamp": 1.0,
                            "compacted_content": types.Content(
                                role="model", parts=[types.Part(text="native")]
                            ),
                        }
                    ),
                )
            ],
            "native_compaction",
        ),
        ([call_event("e1", "c1"), call_event("e2", "c2")], "interleaved_calls"),
        ([reply_event("e1", "c1")], "foreign_response"),
        ([call_event("e1", "c1"), model_event("e2", [types.Part(text="x")])], "split_group"),
    ],
)
def test_unsafe_history_fails_before_any_compactor_call(events: list[Event], reason: str) -> None:
    async def scenario() -> None:
        index = archive()
        for event in events:
            await index.observe(event)
        assert index.unsafe == reason
        coordinator = CompactionCoordinator(
            compaction(keep=1),
            worker_policy=compactor_policy().model_copy(
                update={"context_window_tokens": 1000, "max_output_tokens": 100}
            ),
            skill_tools=frozenset(),
        )
        coordinator.begin(
            invocation_id="inv-1", task_prompt="task", compactor_prompt="task", secrets=()
        )
        coordinator._archive = index
        with pytest.raises(WorkerCompactionError) as raised:
            await coordinator.plan()
        assert raised.value.code == "worker_compaction_failed"
        assert raised.value.cause == reason

    asyncio.run(scenario())


def test_incomplete_group_fails_before_compactor_call() -> None:
    async def scenario() -> None:
        coordinator = new_coordinator()
        await coordinator.observe(call_event("e1", "c1", "c2"))
        await coordinator.observe(reply_event("e2", "c1"))
        with pytest.raises(WorkerCompactionError) as raised:
            await coordinator.plan()
        assert raised.value.cause == "incomplete_history"

    asyncio.run(scenario())


def new_coordinator(*, keep: int = 1, include_reasoning: bool = False) -> CompactionCoordinator:
    coordinator = CompactionCoordinator(
        compaction(keep=keep, include_reasoning=include_reasoning),
        worker_policy=compactor_policy().model_copy(
            update={"context_window_tokens": 1000, "max_output_tokens": 100}
        ),
        skill_tools=frozenset({"load_skill"}),
    )
    coordinator.begin(
        invocation_id="inv-1", task_prompt="task", compactor_prompt="task", secrets=(SECRET,)
    )
    return coordinator


async def add_group(coordinator: CompactionCoordinator, ordinal: int, value: Any = None) -> None:
    await coordinator.observe(call_event(f"call-{ordinal}", f"c{ordinal}"))
    await coordinator.observe(reply_event(f"reply-{ordinal}", f"c{ordinal}", value=value))


def test_parallel_calls_form_one_group_and_markers_cover_exact_ids() -> None:
    async def scenario() -> None:
        coordinator = new_coordinator()
        await coordinator.observe(call_event("p", "c1", "c2"))
        await coordinator.observe(reply_event("r1", "c1"))
        await coordinator.observe(reply_event("r2", "c2"))
        await add_group(coordinator, 2)
        plan = await coordinator.plan()
        assert (plan.first_group, plan.last_group) == (1, 1)
        assert plan.event_ids == frozenset({"p", "r1", "r2"})
        marker = coordinator.marker(plan, sdk_invocation_id="sdk-1")
        coordinator.commit(plan, "S1", marker)
        events = [
            Event(id="u", author="user", content=types.Content(role="user", parts=[])),
            call_event("p", "c1", "c2"),
            reply_event("r1", "c1"),
            reply_event("r2", "c2"),
            call_event("call-2", "c2x"),
            marker,
        ]
        projected = coordinator.project(events)
        assert projected is not None
        assert projected[0].role == "user" and "S1" in (projected[0].parts[0].text or "")
        assert len(projected) == 2
        with pytest.raises(WorkerCompactionError) as raised:
            coordinator.project([*events, call_event("foreign", "f1")])
        assert raised.value.cause == "foreign_event"

    asyncio.run(scenario())


def test_skill_content_and_secrets_never_reach_history_pages() -> None:
    async def scenario() -> None:
        coordinator = new_coordinator()
        await coordinator.observe(call_event("s", "c1", name="load_skill"))
        await coordinator.observe(
            reply_event("sr", "c1", name="load_skill", value="SKILL-BODY " + SECRET)
        )
        await add_group(coordinator, 2, value="token " + SECRET)
        await add_group(coordinator, 3)
        plan = await coordinator.plan()
        coordinator.commit(plan, "S1", coordinator.marker(plan, sdk_invocation_id="sdk-1"))
        assert "SKILL-BODY" not in plan.document and SECRET not in plan.document
        page = coordinator.history_page("inv-1", 1, 0)
        rendered = json.dumps(page)
        assert "SKILL-BODY" not in rendered and SECRET not in rendered
        assert [item["group"] for item in page["groups"]] == [1, 2]
        with pytest.raises(ValueError):
            coordinator.history_page("inv-2", 1, 0)
        with pytest.raises(ValueError):
            coordinator.history_page("inv-1", 3, 0)
        coordinator.end()
        with pytest.raises(ValueError):
            coordinator.history_page("inv-1", 1, 0)

    asyncio.run(scenario())


def test_history_pages_split_large_multibyte_groups_and_resume_exactly() -> None:
    async def scenario() -> None:
        coordinator = new_coordinator()
        # 3-byte characters across several 64-KiB bounded text values.
        large = "€" * 30_000
        await coordinator.observe(call_event("big", "c1"))
        await coordinator.observe(
            reply_event("big-r", "c1", value={"a": large, "b": large, "c": large})
        )
        for ordinal in range(2, 12):
            await add_group(coordinator, ordinal)
        plan = await coordinator.plan()
        coordinator.commit(plan, "S1", coordinator.marker(plan, sdk_invocation_id="sdk-1"))
        projection = coordinator._archive.groups[0].projection  # type: ignore[union-attr]
        with pytest.raises(ToolInputError) as error:
            coordinator.history_page("inv-1", 1, 1)
        assert error.value.code == "invalid_history_position"
        rebuilt, position, pages = "", 0, 0
        while True:
            page = coordinator.history_page("inv-1", 1, position)
            if position:
                assert coordinator.history_page("inv-1", 1, position) == page
                with pytest.raises(ToolInputError):
                    coordinator.history_page("inv-1", 2, position)
            pages += 1
            assert page_bytes(page) <= MAX_HISTORY_PAGE_BYTES
            [item] = page["groups"]
            assert item["group"] == 1 and item["position"] == position
            rebuilt += item["fragment"]
            if item["complete"]:
                break
            assert page["nextGroup"] == 1
            position = page["nextPosition"]
        assert rebuilt == projection
        assert pages > 2
        assert page["nextGroup"] == 2 and page["nextPosition"] == 0
        small = coordinator.history_page("inv-1", 2, 0)
        assert len(small["groups"]) == MAX_HISTORY_PAGE_GROUPS
        assert small["nextGroup"] == 2 + MAX_HISTORY_PAGE_GROUPS

    asyncio.run(scenario())


def test_history_page_never_exceeds_byte_and_group_bounds_for_unit_pages() -> None:
    groups = tuple(
        compaction_module._Group(
            ordinal=index + 1,
            event_ids=(f"e{index}",),
            projection=json.dumps([{"role": "model", "parts": [{"text": "é" * 3000}]}]),
            size=0,
        )
        for index in range(20)
    )
    page = _history_page(groups, 1, 0, last=len(groups))
    assert page_bytes(page) <= MAX_HISTORY_PAGE_BYTES
    assert 1 <= len(page["groups"]) <= MAX_HISTORY_PAGE_GROUPS
    assert page["nextGroup"] == 1 + len(page["groups"])


def test_history_reads_do_not_copy_the_full_4096_group_archive() -> None:
    class CountedGroups(list):
        visited = 0

        def __iter__(self):
            for group in super().__iter__():
                self.visited += 1
                yield group

        def __getitem__(self, key):
            self.visited += len(range(*key.indices(len(self)))) if isinstance(key, slice) else 1
            return super().__getitem__(key)

    async def scenario() -> None:
        coordinator = new_coordinator()
        for ordinal in range(1, MAX_RETAINED_HISTORY_GROUPS + 1):
            await coordinator.observe(model_event(f"t{ordinal}", [types.Part(text="note")]))
        plan = await coordinator.plan()
        coordinator.commit(plan, "S1", coordinator.marker(plan, sdk_invocation_id="sdk-1"))
        index = coordinator._archive
        assert index is not None
        counted = CountedGroups(index.groups)
        index._groups = counted
        for first in (1, 2000, 4088, 4095):
            counted.visited = 0
            page = coordinator.history_page("inv-1", first, 0)
            assert page["lastCompactedGroup"] == 4095
            assert [item["group"] for item in page["groups"]] == list(
                range(first, min(first + MAX_HISTORY_PAGE_GROUPS, 4096))
            )
            assert page_bytes(page) <= MAX_HISTORY_PAGE_BYTES
            assert counted.visited <= MAX_HISTORY_PAGE_GROUPS + 2
        assert "nextGroup" not in page

    asyncio.run(scenario())


def test_large_history_fragments_copy_and_encode_only_a_page() -> None:
    class CountedText(str):
        largest_slice = 0
        largest_encode = 0

        def __getitem__(self, key):
            if isinstance(key, slice):
                self.largest_slice = max(self.largest_slice, len(range(*key.indices(len(self)))))
            return super().__getitem__(key)

        def encode(self, *args, **kwargs):
            self.largest_encode = max(self.largest_encode, len(self))
            return super().encode(*args, **kwargs)

    async def scenario() -> None:
        coordinator = new_coordinator()
        await coordinator.observe(call_event("large", "c1"))
        await coordinator.observe(
            reply_event("large-reply", "c1", value={str(i): "x" * 65536 for i in range(64)})
        )
        await add_group(coordinator, 2)
        plan = await coordinator.plan()
        coordinator.commit(plan, "S1", coordinator.marker(plan, sdk_invocation_id="sdk-1"))
        index = coordinator._archive
        assert index is not None
        original = index.groups[0]
        text = CountedText(original.projection)
        assert len(text) > 4 * 1024 * 1024
        index._groups[0] = replace(original, projection=text)
        position = 0
        for _ in range(3):
            page = coordinator.history_page("inv-1", 1, position)
            assert page_bytes(page) <= MAX_HISTORY_PAGE_BYTES
            assert page["nextGroup"] == 1
            assert page["nextPosition"] > position
            assert (
                page["groups"][0]["fragment"]
                == original.projection[position : page["nextPosition"]]
            )
            assert text.largest_slice <= MAX_HISTORY_PAGE_BYTES
            assert text.largest_encode <= MAX_HISTORY_PAGE_BYTES
            position = page["nextPosition"]

    asyncio.run(scenario())


def test_recent_tail_over_its_byte_ceiling_fails_without_dropping_groups() -> None:
    async def scenario() -> None:
        coordinator = new_coordinator(keep=2)
        await add_group(coordinator, 1)
        # Two protected groups of about 64 KiB each exceed 128 KiB together.
        await add_group(coordinator, 2, value="x" * (64 * 1024))
        await add_group(coordinator, 3, value="y" * (64 * 1024))
        tail = sum(group.size for group in coordinator._archive.groups[1:])  # type: ignore[union-attr]
        assert tail > MAX_RECENT_GROUPS_BYTES
        with pytest.raises(WorkerCompactionError) as raised:
            await coordinator.plan()
        assert raised.value.code == "worker_context_limit_exceeded"
        assert raised.value.cause == "recent_groups"
        assert not raised.value.retryable

    asyncio.run(scenario())


def test_retained_history_accepts_its_group_ceiling_and_rejects_one_more() -> None:
    async def scenario() -> None:
        index = archive()
        for ordinal in range(1, MAX_RETAINED_HISTORY_GROUPS + 1):
            await index.observe(model_event(f"t{ordinal}", [types.Part(text="n")]))
        assert len(index.groups) == MAX_RETAINED_HISTORY_GROUPS
        with pytest.raises(WorkerCompactionError) as raised:
            await index.observe(model_event("one-more", [types.Part(text="n")]))
        assert raised.value.cause == "retained_history"
        assert raised.value.code == "worker_context_limit_exceeded"

    asyncio.run(scenario())


def test_retained_history_bytes_stop_at_the_ceiling() -> None:
    async def scenario() -> None:
        index = archive()
        # Each group carries one 64-KiB bounded text value.
        text = "z" * (64 * 1024)
        accepted = 0
        with pytest.raises(WorkerCompactionError) as raised:
            for ordinal in range(1, 1024):
                await index.observe(model_event(f"t{ordinal}", [types.Part(text=text)]))
                accepted += 1
        assert raised.value.cause == "retained_history"
        retained = sum(group.size for group in index.groups)
        assert retained <= MAX_RETAINED_HISTORY_BYTES
        assert retained + index.groups[0].size > MAX_RETAINED_HISTORY_BYTES
        assert accepted == len(index.groups)

    asyncio.run(scenario())


def thought_call_event(event_id: str, call_id: str, thought: str) -> Event:
    return model_event(
        event_id,
        [
            types.Part(text=thought, thought=True),
            types.Part(function_call=types.FunctionCall(id=call_id, name="step", args={})),
        ],
    )


async def add_thought_group(coordinator: CompactionCoordinator, ordinal: int, thought: str) -> None:
    await coordinator.observe(thought_call_event(f"call-{ordinal}", f"c{ordinal}", thought))
    await coordinator.observe(reply_event(f"reply-{ordinal}", f"c{ordinal}"))


def reasoning_parts(document: str) -> list[str]:
    payload = json.loads(document.split("\n", 1)[1])
    return [
        part["reasoning"]
        for group in payload["history"]
        for event in group["events"]
        for part in event["parts"]
        if "reasoning" in part
    ]


def test_checkpoint_wire_budget_keeps_evidence_and_advances_only_committed_groups() -> None:
    async def scenario() -> None:
        coordinator = new_coordinator(include_reasoning=True)
        await add_thought_group(coordinator, 1, 'я"\\' * 400)
        await add_group(coordinator, 2, {"text": 'ф"\\' * 50})
        await add_group(coordinator, 3)
        initial = await coordinator.plan()
        body = initial.document.split("\n", 1)[1]
        exact = len(json.dumps(body, ensure_ascii=False).encode()) - 2
        assert (await coordinator.plan(encoded_bytes=exact)).document == initial.document
        evidence = await coordinator.plan(encoded_bytes=exact - 1)
        assert evidence.last_group == 2
        assert reasoning_parts(evidence.document) == []
        assert evidence.reasoning_truncated == 1
        assert json.loads(evidence.document.split("\n", 1)[1])["checkpoint"]["reasoningTruncated"]
        # The conservative false marker used during selection costs one more byte.
        body = evidence.document.split("\n", 1)[1]
        minimum = len(json.dumps(body, ensure_ascii=False).encode()) - 2 + 1
        assert (await coordinator.plan(encoded_bytes=minimum)).last_group == 2
        prefix = await coordinator.plan(encoded_bytes=minimum - 1)
        assert prefix.last_group == 1
        assert prefix.event_ids == {"call-1", "reply-1"}
        marker = coordinator.marker(prefix, sdk_invocation_id="sdk-1")
        coordinator.commit(prefix, "S1", marker)
        second = await coordinator.plan()
        assert (second.first_group, second.last_group) == (2, 2)
        assert (
            json.loads(second.document.split("\n", 1)[1])["checkpoint"]["previousSummary"] == "S1"
        )

    asyncio.run(scenario())


@pytest.mark.parametrize("include_reasoning", [False, True])
def test_reasoning_enters_compactor_input_only_when_selected(include_reasoning: bool) -> None:
    async def scenario() -> None:
        coordinator = new_coordinator(include_reasoning=include_reasoning)
        await add_thought_group(coordinator, 1, "consider the parser " + SECRET)
        await add_thought_group(coordinator, 2, "r" * (9 * 1024))
        await add_group(coordinator, 3)
        plan = await coordinator.plan()
        header = json.loads(plan.document.split("\n", 1)[1])["checkpoint"]
        parts = reasoning_parts(plan.document)
        assert SECRET not in plan.document
        if not include_reasoning:
            assert parts == []
            assert REASONING_TRUNCATED_MEMBER not in header
            return
        assert parts[0] == "consider the parser [REDACTED]"
        assert parts[1].endswith(TRUNCATION_MARKER)
        assert tagged_size(parts[1]) <= MAX_REASONING_PART_BYTES
        assert header[REASONING_TRUNCATED_MEMBER] is True
        # Reasoning is never replayed to the main model.
        coordinator.commit(plan, "S1", coordinator.marker(plan, sdk_invocation_id="sdk-1"))
        projected = coordinator.project(
            [
                thought_call_event("call-1", "c1", "x"),
                reply_event("reply-1", "c1"),
                thought_call_event("call-2", "c2", "y"),
                reply_event("reply-2", "c2"),
                call_event("call-3", "c3"),
                reply_event("reply-3", "c3"),
            ]
        )
        assert projected is not None
        assert not any(part.thought for content in projected for part in content.parts or [])

    asyncio.run(scenario())


def test_compactor_input_keeps_newest_reasoning_within_its_total_bound() -> None:
    async def scenario() -> None:
        coordinator = new_coordinator(include_reasoning=True)
        for ordinal in range(1, 13):
            await add_thought_group(coordinator, ordinal, f"{ordinal:02d}" + "q" * 7000)
        await add_group(coordinator, 13)
        plan = await coordinator.plan()
        parts = reasoning_parts(plan.document)
        assert sum(tagged_size(part) for part in parts) <= MAX_REASONING_TOTAL_BYTES
        assert 0 < len(parts) < 12
        # The newest groups keep their reasoning; evidence of every group stays.
        assert parts[-1].startswith("12")
        assert plan.document.count('"functionCall"') == 12
        header = json.loads(plan.document.split("\n", 1)[1])["checkpoint"]
        assert header[REASONING_TRUNCATED_MEMBER] is True
        expected = json.loads(plan.document.split("\n", 1)[1])["history"]
        assert (await coordinator.plan()).document == plan.document
        coordinator.commit(plan, "S1", coordinator.marker(plan, sdk_invocation_id="sdk-1"))
        await add_group(coordinator, 14)
        second = await coordinator.plan()
        coordinator.commit(second, "S2", coordinator.marker(second, sdk_invocation_id="sdk-2"))
        expected.extend(json.loads(second.document.split("\n", 1)[1])["history"])
        for group in expected:
            assert coordinator.history_page("inv-1", group["group"], 0)["groups"][0] == group

    asyncio.run(scenario())


def test_reasoning_does_not_count_against_the_protected_tail() -> None:
    async def scenario() -> None:
        coordinator = new_coordinator(keep=16, include_reasoning=True)
        await add_group(coordinator, 1)
        for ordinal in range(2, 18):
            await add_thought_group(coordinator, ordinal, "t" * 8000)
        tail = coordinator._archive.groups[1:]  # type: ignore[union-attr]
        assert sum(group.size for group in tail) > MAX_RECENT_GROUPS_BYTES
        plan = await coordinator.plan()
        assert (plan.first_group, plan.last_group) == (1, 1)

    asyncio.run(scenario())


def test_cancel_after_checkpoint_joins_numeric_state_publication(tmp_path: Path) -> None:
    async def scenario() -> None:
        state = WorkerState()
        effects: list[str] = []
        model = scripted_model([step("a", 100), step("b", 600)], model="worker-model")
        compactor = scripted_model([summary("S1")], model=COMPACTOR_MODEL)
        runtime = await compact_runtime(
            tmp_path, state, {"step": recording_step(effects)}, model, compactor
        )
        entered, release = asyncio.Event(), asyncio.Event()
        original = runtime._worker_state.apply_compaction

        async def delayed(**kwargs: Any) -> dict[str, Any]:
            entered.set()
            await release.wait()
            return await original(**kwargs)

        runtime._worker_state.apply_compaction = delayed  # type: ignore[method-assign]
        try:
            task = asyncio.create_task(runtime.invoke(stage_request()))
            await asyncio.wait_for(entered.wait(), timeout=10)
            budget = runtime._invocation.budget
            runtime.cancel_active(task)
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            progress = (
                await runtime.agent_state_snapshot()
            ).state.last_completed_invocation.compaction
            assert (progress.phase, progress.generation, progress.failures) == ("applied", 1, 0)
            assert effects == ["a", "b"] and len(model.requests) == 2
            assert budget.checkpoint_generation == 0
            assert budget.checkpoint_model_calls == budget.checkpoint_tool_calls == 0
        finally:
            release.set()
            await finish(runtime)

    asyncio.run(scenario())


def test_failed_diagnostic_does_not_replace_compaction_error_or_skip_model_close(
    tmp_path: Path,
) -> None:
    import httpx

    from contractor_runtime.llm.client import new_gateway_client
    from contractor_runtime.llm.openai import OpenAICompatibleGatewayLlm

    async def scenario() -> None:
        state = WorkerState()
        effects: list[str] = []
        model = scripted_model([step("a", 100), step("b", 600)], model="worker-model")

        def respond(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": '{"summary":""}'},
                        }
                    ]
                },
            )

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(respond), trust_env=False
        ) as client:
            compactor = OpenAICompatibleGatewayLlm(
                model=COMPACTOR_MODEL,
                client_handle=new_gateway_client(
                    base_url="https://gateway.example/v1",
                    api_key=SECRET,
                    timeout_seconds=5,
                    http_client=client,
                ),
            )
            runtime = await compact_runtime(
                tmp_path, state, {"step": recording_step(effects)}, model, compactor
            )

            async def fail_diagnostic(**_kwargs: Any) -> dict[str, Any]:
                raise RuntimeError("diagnostic-bug-canary")

            runtime._worker_state.fail_compaction = fail_diagnostic  # type: ignore[method-assign]
            try:
                result = await runtime.invoke(stage_request())
                assert result.failure is not None
                assert result.failure.code == "worker_compaction_failed"
                assert "invalid_output" in result.failure.message
                assert "diagnostic-bug-canary" not in result.failure.message
                assert compactor.closed
                assert state.metrics.truncated
                assert effects == ["a", "b"]
            finally:
                await finish(runtime)

    asyncio.run(scenario())


def test_shared_compaction_boundaries() -> None:
    fixture = json.loads(
        (
            Path(__file__).resolve().parents[2] / "api/testdata/compaction-boundary-cases.json"
        ).read_text(encoding="utf-8")
    )

    async def scenario() -> None:
        for case in fixture["tails"]:
            coordinator = new_coordinator(keep=case["keep"])
            for ordinal in range(1, case["groups"] + 1):
                await add_group(coordinator, ordinal)
                if case["covered"] and ordinal == case["covered"] + case["keep"]:
                    first = await coordinator.plan()
                    coordinator.commit(
                        first, "memory", coordinator.marker(first, sdk_invocation_id="sdk-1")
                    )
            if not case["eligible"]:
                with pytest.raises(WorkerCompactionError) as raised:
                    await coordinator.plan()
                assert raised.value.cause == "ineffective"
            else:
                plan = await coordinator.plan()
                assert plan.last_group - case["covered"] == case["eligible"]

        for case in fixture["summaries"]:
            coordinator = new_coordinator(keep=1)
            await add_group(coordinator, 1, value="a" * 2000)
            await add_group(coordinator, 2, value="new fact")
            first = await coordinator.plan()
            previous = case["previous"] * case["repeat"]
            previous = coordinator.validate_summary(first, json.dumps({"summary": previous}))
            coordinator.commit(
                first, previous, coordinator.marker(first, sdk_invocation_id="sdk-1")
            )
            await add_group(coordinator, 3, value="protected tail")
            second = await coordinator.plan()
            raw_bytes = second.source_bytes - len(previous.encode("utf-8"))
            candidate = json.dumps({"summary": "x" * (raw_bytes + case["extraRawBytes"])})
            if case["valid"]:
                assert coordinator.validate_summary(second, candidate)
            else:
                with pytest.raises(WorkerCompactionError) as raised:
                    coordinator.validate_summary(second, candidate)
                assert raised.value.cause == "ineffective"

    asyncio.run(scenario())


@pytest.mark.parametrize("trigger", ["model", "tools", "context", "missing_usage"])
def test_both_call_windows_renew_only_once_at_confirmed_generation(tmp_path, monkeypatch, trigger):
    from contractor_runtime.worker.budget import _InvocationBudget

    committed = []
    original_commit = _InvocationBudget.commit_call_checkpoint
    original_admit = _InvocationBudget.before_model_call

    def commit(budget, generation):
        original_commit(budget, generation)
        committed.append((generation, budget.model_calls, budget.tool_calls, budget.total_tokens))

    def admit(budget):
        # Repeated observation of the same generation after later work must
        # never move its baseline or create capacity.
        if budget.checkpoint_generation:
            original_commit(budget, budget.checkpoint_generation)
        original_admit(budget)

    monkeypatch.setattr(_InvocationBudget, "commit_call_checkpoint", commit)
    monkeypatch.setattr(_InvocationBudget, "before_model_call", admit)

    async def scenario():
        state, effects = WorkerState(), []
        prompt = None if trigger == "missing_usage" else 100
        high = 600 if trigger == "context" else prompt
        model = scripted_model(
            [
                step("a", prompt),
                step("b", high),
                step("c", prompt),
                step("d", high),
                usage(text_result("done"), prompt),
            ],
            model="worker-model",
        )
        compactor = scripted_model(
            [summary("a recorded"), summary("a, b and c recorded")],
            model=COMPACTOR_MODEL,
        )
        runtime = await compact_runtime(
            tmp_path,
            state,
            {"step": recording_step(effects)},
            model,
            compactor,
            max_model_calls=2 if trigger in {"model", "missing_usage"} else 3,
            max_tool_calls=2 if trigger == "tools" else 3,
        )
        try:
            result = await runtime.invoke(stage_request())
            assert result.result is not None, result.failure
            assert effects == ["a", "b", "c", "d"]
            assert [row[:3] for row in committed] == [(1, 3, 2), (2, 6, 4)]
            assert committed[1][3] >= committed[0][3]
            snapshot = await runtime.agent_state_snapshot()
            report = state.metrics.build_report(report_id="windows", duration_ms=0)
            for budget in (snapshot.state.metrics.worker_budget, report.metrics.worker_budget):
                assert budget.observed_model_calls == 7
                assert budget.observed_tool_calls == 4
                assert budget.exhausted is None
            phases = report.metrics.model_phases
            assert (
                phases.main.model_calls,
                phases.compaction.model_calls,
                phases.finalization.model_calls,
            ) == (5, 2, 0)
            assert phases.main.token_usage_unavailable == (5 if prompt is None else 0)
        finally:
            await finish(runtime)

    asyncio.run(scenario())


def test_ordinary_result_needs_no_capacity_after_compaction(tmp_path):
    async def scenario():
        state = WorkerState()
        model = scripted_model(
            [step("a", 100), step("b", 100), step("c", 100), usage(text_result("done"), 100)],
            model="worker-model",
        )
        compactor = scripted_model([summary("a recorded")], model=COMPACTOR_MODEL)
        runtime = await compact_runtime(
            tmp_path, state, {"step": recording_step([])}, model, compactor, max_model_calls=2
        )
        try:
            outcome = await runtime.invoke(stage_request())
            assert outcome.failure is None and outcome.result.result == "done"
            report = state.metrics.build_report(report_id="terminal-window", duration_ms=0)
            assert report.metrics.worker_budget.exhausted is None
            assert report.metrics.worker_budget.observed_model_calls == 5
            assert report.metrics.model_phases.finalization.model_calls == 0
            assert len(compactor.requests) == 1
        finally:
            await finish(runtime)

    asyncio.run(scenario())


@pytest.mark.parametrize("limit", ["tokens", "cycles", "deadline"])
def test_renewed_windows_keep_cumulative_limits_and_original_deadline(tmp_path, limit):
    from fakes.clock import advance_clock, run_with_advanceable_clock

    async def scenario():
        state, effects = WorkerState(), []

        async def record(tag: str) -> dict:
            """Record an admitted effect, advancing the injected clock when selected."""
            effects.append(tag)
            if limit == "deadline" and tag == "e":
                advance_clock(61)
            return {"recorded": tag}

        model = scripted_model(
            [
                usage(tool_call("record", {"tag": tag}, call_id=f"call-{tag}"), 100)
                for tag in "abcdefg"
            ],
            model="worker-model",
        )
        compactor = scripted_model(
            [summary("a recorded"), summary("a, b and c recorded")],
            model=COMPACTOR_MODEL,
        )
        runtime = await compact_runtime(
            tmp_path,
            state,
            {"step": record},
            model,
            compactor,
            max_model_calls=2,
            max_tool_calls=3,
            max_compactions=2,
            max_total_tokens=500 if limit == "tokens" else 1_000_000,
        )
        try:
            request = stage_request().model_copy(
                update={"deadline": datetime.now(UTC) + timedelta(seconds=60)}
            )
            result = await runtime.invoke(request)
            assert (
                result.failure.code
                == {
                    "tokens": "worker_budget_exhausted",
                    "cycles": "worker_context_limit_exceeded",
                    "deadline": "worker_timeout",
                }[limit]
            )
            assert len(compactor.requests) == 2
            assert effects == list(
                "abcdef" if limit == "cycles" else "abcde" if limit == "deadline" else "abcd"
            )
            report = state.metrics.build_report(report_id="bounded-windows", duration_ms=0)
            assert report.metrics.worker_budget.observed_model_calls >= 7
            assert report.metrics.worker_budget.observed_total_tokens >= 515
        finally:
            await finish(runtime)

    run_with_advanceable_clock(scenario())


def test_reused_isolated_worker_starts_fresh_call_windows(tmp_path):
    async def scenario():
        state, effects = WorkerState(), []
        responses = [step("a", 100), step("b", 100), usage(text_result("done"), 100)]
        model = scripted_model(responses * 2, model="worker-model")
        compactor = scripted_model(
            [summary("a recorded"), summary("a recorded")],
            model=COMPACTOR_MODEL,
        )
        runtime = await compact_runtime(
            tmp_path,
            state,
            {"step": recording_step(effects)},
            model,
            compactor,
            max_model_calls=2,
            max_tool_calls=3,
        )
        try:
            for subtask in ["0", "1"]:
                result = await runtime.invoke(
                    stage_request().model_copy(update={"subtask_id": subtask})
                )
                assert result.result is not None, result.failure
                snapshot = await runtime.agent_state_snapshot()
                assert snapshot.state.last_completed_invocation.compaction.generation == 1
                assert snapshot.state.metrics.worker_budget.observed_model_calls == 4
                assert runtime._invocation.budget is None
            assert effects == ["a", "b", "a", "b"]
        finally:
            await finish(runtime)

    asyncio.run(scenario())


def test_compactor_rejects_complete_request_before_admission_or_provider(caplog) -> None:
    from fakes.admission import rejected_request_ceiling, rejections

    async def scenario() -> None:
        model = scripted_model([summary("unused")], model=COMPACTOR_MODEL)

        class Observer:
            async def before_context_compactor_call(self, **kwargs):
                pytest.fail("capacity rejection must precede call admission")

            async def after_context_compactor_call(self, **kwargs):
                pytest.fail("unstarted call must not charge usage")

            async def on_context_compactor_error(self, **kwargs):
                pytest.fail("unstarted call has no observer attempt")

        with pytest.raises(WorkerCompactionError) as caught:
            await compaction_module.run_compactor(
                model=model,
                config=compaction(),
                policy=compactor_policy(),
                document="история " * 20_000,
                invocation_id="oversized-compactor",
                observer=Observer(),
            )
        assert caught.value.cause == "input_capacity"
        exact = rejected_request_ceiling(caplog, "worker_checkpoint_admission")
        assert not caught.value.retryable
        assert model.requests == []
        caplog.clear()
        observed = []

        class Admitted(Observer):
            async def before_context_compactor_call(self, **kwargs):
                observed.append("started")

            async def after_context_compactor_call(self, **kwargs):
                observed.append(kwargs["usage"].total_token_count)

        await compaction_module.run_compactor(
            model=model,
            config=compaction(),
            policy=compactor_policy().model_copy(
                update={"context_window_tokens": exact, "max_total_tokens": exact}
            ),
            document="история " * 20_000,
            invocation_id="exact-compactor",
            observer=Admitted(),
        )
        assert observed == ["started", 10]
        assert len(model.requests) == 1
        assert rejections(caplog) == []

    asyncio.run(scenario())


@pytest.mark.parametrize("character", ["x", "é", "界", "😀"])
def test_summary_24k_utf8_boundary_and_private_check_precedes_repair(character):
    from contractor_runtime.worker.compaction import CheckpointPlan

    coordinator = CompactionCoordinator(
        compaction(), worker_policy=compactor_policy(), skill_tools=frozenset()
    )
    plan = CheckpointPlan(0, 1, 1, frozenset(), "{}", 64 * 1024, 1)
    width = len(character.encode())
    text = character * (MAX_COMPACTION_SUMMARY_BYTES // width)
    assert len(text.encode()) == 24 * 1024
    assert coordinator.validate_summary(plan, json.dumps({"summary": text})) == text
    with pytest.raises(WorkerCompactionError, match="summary_too_large"):
        coordinator.validate_summary(plan, json.dumps({"summary": text + character}))
    with pytest.raises(WorkerCompactionError, match="unsafe_output"):
        coordinator.validate_summary(
            plan, json.dumps({"summary": text + character}), is_private=lambda _: True
        )


def test_oversized_summary_repairs_once_from_same_history_and_commits_once(tmp_path):
    async def scenario():
        effects = []
        state = WorkerState()
        model = scripted_model(
            [step("a", 100), step("b", 600), usage(text_result("done"), 100)], model="worker-model"
        )
        compactor = scripted_model(
            [usage(oversized_summary(), 100), usage(summary("recovered"), 200)],
            model=COMPACTOR_MODEL,
        )
        runtime = await compact_runtime(
            tmp_path, state, {"step": recording_step(effects)}, model, compactor, compactor_calls=2
        )
        appended = []
        append = runtime._session_service.append_event

        async def record(session, event):
            appended.append(event)
            return await append(session, event)

        runtime._session_service.append_event = record
        try:
            result = await runtime.invoke(stage_request())
            assert result.failure is None, result.failure
            assert effects == ["a", "b"]
            assert len(compactor.requests) == 2
            first, second = compactor.requests
            assert first["contentText"] == second["contentText"]
            assert "Aim for at most 8192 UTF-8 bytes" in second["systemInstruction"]
            assert first["systemInstruction"] != second["systemInstruction"]
            assert "x" * 100 not in second["contentText"]
            assert len(markers(appended)) == 1
            report = state.metrics.build_report(
                report_id="repair",
                duration_ms=1,
                compaction=runtime._worker_state.compaction_progress(),
            )
            assert report.compaction.generation == 1
            assert report.compaction.attempts == 1
            assert report.compaction.failures == 0
            assert report.compaction.summary_bytes == len("recovered")
            assert report.metrics.model_phases.compaction.model_calls == 2
            assert report.metrics.model_phases.compaction.total_tokens == 306
        finally:
            await finish(runtime)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "second,cause",
    [
        (oversized_summary(), "summary_too_large"),
        (text_result("not json"), "invalid_output"),
        (text_result('{"summary":"A","summary":"B"}'), "invalid_output"),
        (output_limited(), "output_limit_exceeded"),
        (summary(SECRET), "unsafe_output"),
    ],
)
def test_failed_size_repair_never_calls_third_time_or_commits(tmp_path, second, cause):
    async def scenario():
        effects = []
        model = scripted_model([step("a", 100), step("b", 600)], model="worker-model")
        compactor = scripted_model(
            [oversized_summary(), second, summary("forbidden third")],
            model=COMPACTOR_MODEL,
        )
        runtime = await compact_runtime(
            tmp_path,
            WorkerState(),
            {"step": recording_step(effects)},
            model,
            compactor,
            compactor_calls=2,
        )
        try:
            result = await runtime.invoke(stage_request())
            assert result.failure is not None
            assert "(" + cause + ")" in result.failure.message
            assert len(compactor.requests) == 2
            assert len(model.requests) == 2
            assert effects == ["a", "b"]
            assert runtime._worker_state.compaction_progress().generation == 0
        finally:
            await finish(runtime)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "response,cause",
    [
        (text_result("not json"), "invalid_output"),
        (text_result('{"summary":"A","summary":"B"}'), "invalid_output"),
        (output_limited(), "output_limit_exceeded"),
        (summary(SECRET + "x" * MAX_COMPACTION_SUMMARY_BYTES), "unsafe_output"),
    ],
)
def test_policy_two_does_not_repair_non_size_or_private_failures(tmp_path, response, cause):
    async def scenario():
        model = scripted_model([step("a", 100), step("b", 600)], model="worker-model")
        compactor = scripted_model(
            [response, summary("forbidden repair")],
            model=COMPACTOR_MODEL,
        )
        runtime = await compact_runtime(
            tmp_path,
            WorkerState(),
            {"step": recording_step([])},
            model,
            compactor,
            compactor_calls=2,
        )
        try:
            result = await runtime.invoke(stage_request())
            assert result.failure is not None
            assert "(" + cause + ")" in result.failure.message
            assert len(compactor.requests) == 1
            assert runtime._worker_state.compaction_progress().generation == 0
        finally:
            await finish(runtime)

    asyncio.run(scenario())


@pytest.mark.parametrize("limit,expected_calls", [(10003, 1), (25000, 2)])
def test_size_repair_compactor_token_limit_is_cumulative(tmp_path, limit, expected_calls):
    async def scenario():
        model = scripted_model([step("a", 100), step("b", 600)], model="worker-model")
        compactor = scripted_model(
            [usage(oversized_summary(), 10000), usage(summary("short"), 20000)],
            model=COMPACTOR_MODEL,
        )
        runtime = await compact_runtime(
            tmp_path,
            WorkerState(),
            {"step": recording_step([])},
            model,
            compactor,
            compactor_calls=2,
            compactor_tokens=limit,
        )
        try:
            result = await runtime.invoke(stage_request())
            assert result.failure is not None
            assert "(compactor_token_limit)" in result.failure.message
            assert len(compactor.requests) == expected_calls
            assert runtime._worker_state.compaction_progress().generation == 0
        finally:
            await finish(runtime)

    asyncio.run(scenario())


def test_cancellation_during_size_repair_leaves_no_checkpoint(tmp_path):
    async def scenario():
        model = scripted_model([step("a", 100), step("b", 600)], model="worker-model")
        compactor = scripted_model(
            [oversized_summary(), summary("never committed")],
            model=COMPACTOR_MODEL,
        )
        second_entered = asyncio.Event()
        original = compactor.generate_content_async
        calls = 0

        async def generate(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                second_entered.set()
                await asyncio.Event().wait()
            async for response in original(*args, **kwargs):
                yield response

        object.__setattr__(compactor, "generate_content_async", generate)
        runtime = await compact_runtime(
            tmp_path,
            WorkerState(),
            {"step": recording_step([])},
            model,
            compactor,
            compactor_calls=2,
        )
        appended = []
        append = runtime._session_service.append_event

        async def record(session, event):
            appended.append(event)
            return await append(session, event)

        runtime._session_service.append_event = record
        try:
            task = asyncio.create_task(runtime.invoke(stage_request()))
            await asyncio.wait_for(second_entered.wait(), timeout=10)
            runtime.cancel_active(task)
            with pytest.raises(asyncio.CancelledError):
                await task
            assert calls == 2
            assert markers(appended) == []
            assert not runtime._compaction.active
            assert runtime._invocation.task is None
        finally:
            await finish(runtime)

    asyncio.run(scenario())


def test_two_repaired_checkpoints_keep_tool_effects_and_account_all_calls(tmp_path):
    async def scenario():
        effects = []
        state = WorkerState()
        model = scripted_model(
            [
                step("a", 100),
                step("b", 600),
                step("c", 100),
                step("d", 600),
                usage(text_result("done"), 100),
            ],
            model="worker-model",
        )
        compactor = scripted_model(
            [oversized_summary(), summary("S1"), oversized_summary(), summary("S2")],
            model=COMPACTOR_MODEL,
        )
        runtime = await compact_runtime(
            tmp_path, state, {"step": recording_step(effects)}, model, compactor, compactor_calls=2
        )
        try:
            result = await runtime.invoke(stage_request())
            assert result.failure is None, result.failure
            assert effects == ["a", "b", "c", "d"]
            assert len(compactor.requests) == 4
            assert compactor.requests[0]["contentText"] == compactor.requests[1]["contentText"]
            assert compactor.requests[2]["contentText"] == compactor.requests[3]["contentText"]
            report = state.metrics.build_report(
                report_id="two-repairs",
                duration_ms=1,
                compaction=runtime._worker_state.compaction_progress(),
            )
            assert report.compaction.generation == report.compaction.attempts == 2
            assert report.metrics.model_phases.compaction.model_calls == 4
            assert report.compaction.failures == 0
        finally:
            await finish(runtime)

    asyncio.run(scenario())


@pytest.mark.parametrize("stop", ["deadline", "tokens"])
def test_size_repair_rechecks_original_deadline_and_invocation_budget(tmp_path, stop):
    from fakes.clock import advance_clock, run_with_advanceable_clock

    async def scenario():
        model = scripted_model([step("a", 100), step("b", 600)], model="worker-model")
        compactor = scripted_model(
            [usage(oversized_summary(), 1000), summary("forbidden repair")],
            model=COMPACTOR_MODEL,
        )
        state = WorkerState()
        runtime = await compact_runtime(
            tmp_path,
            state,
            {"step": recording_step([])},
            model,
            compactor,
            compactor_calls=2,
            max_total_tokens=1000 if stop == "tokens" else 1000000,
        )
        after = runtime._plugin.after_context_compactor_call

        async def after_call(**kwargs):
            await after(**kwargs)
            if stop == "deadline":
                advance_clock(61)

        runtime._plugin.after_context_compactor_call = after_call
        try:
            request = stage_request().model_copy(
                update={"deadline": datetime.now(UTC) + timedelta(seconds=60)}
            )
            result = await runtime.invoke(request)
            assert result.failure is not None
            assert result.failure.code == (
                "worker_timeout" if stop == "deadline" else "worker_budget_exhausted"
            )
            assert len(compactor.requests) == 1
            assert runtime._worker_state.compaction_progress().generation == 0
        finally:
            await finish(runtime)

    run_with_advanceable_clock(scenario())


def test_ordinary_terminal_json_with_duplicate_keys_is_opaque(tmp_path):
    async def scenario():
        req = stage_request()
        final = (
            '{"subtaskId":' + json.dumps(req.subtask_id) + ',"result":"First.","result":"Ready."}'
        )
        model = scripted_model(
            [usage(text_result(final), 100)],
            model="worker-model",
        )
        compactor = scripted_model([], model=COMPACTOR_MODEL)
        runtime = await compact_runtime(
            tmp_path,
            WorkerState(),
            {"step": recording_step([])},
            model,
            compactor,
        )
        try:
            result = await runtime.invoke(req)
            assert result.failure is None
            assert result.result.result == final
            assert len(model.requests) == 1
        finally:
            await finish(runtime)

    asyncio.run(scenario())


def test_history_before_first_checkpoint_explains_empty_archive(tmp_path: Path) -> None:
    async def scenario() -> None:
        model = FeedbackModel(
            model="worker-model",
            responses=[
                usage(tool_call(HISTORY_TOOL_NAME, {"group": 1}, call_id="history"), 100),
                usage(text_result("ok"), 100),
            ],
        )
        compact = scripted_model([summary("S1")], model=COMPACTOR_MODEL)
        runtime = await compact_runtime(tmp_path, WorkerState(), {}, model, compact)
        try:
            assert (await runtime.invoke(stage_request())).result is not None
            error = model.tool_responses[1][-1]["error"]
            assert error["code"] == "invalid_history_group"
            assert "checkpoint" in error["message"] and "1 to 0" not in error["message"]
        finally:
            await finish(runtime)

    asyncio.run(scenario())


@pytest.mark.parametrize("room", ["B", "C"])
def test_checkpoint_reopens_assigned_amendment_before_answer(tmp_path: Path, room: str) -> None:
    from test_text_artifacts_toolset import MemoryArtifactClient, make_tools

    class Reader(CapturingScriptedLlm):
        async def generate_content_async(self, llm_request, stream=False):
            if len(self.payloads) == 4:
                reply = next(
                    part.function_response.response
                    for message in reversed(llm_request.contents)
                    for part in message.parts
                    if part.function_response and part.function_response.name == "read_input"
                )
                self.responses.append(usage(text_result(reply["text"]), 120))
            async for response in super().generate_content_async(llm_request, stream=stream):
                yield response

    async def scenario():
        client, state = MemoryArtifactClient(), WorkerState()
        ref = client.seed("inputs", "change", "text/plain", room.encode())
        client.seed("inputs", "change", "text/plain", b"unassigned")
        read = (await make_tools(tmp_path, client, state))["read_artifact"]
        model = Reader(
            model="worker-model",
            responses=[
                step("a", 100),
                step("b", 200),
                step("c", 600),
                usage(tool_call("read_input", {"name": "amendment"}, call_id="verify"), 150),
            ],
        )
        compactor = scripted_model(
            [summary("Verify amendment. Old room A.")], model=COMPACTOR_MODEL
        )
        runtime = await compact_runtime(
            tmp_path, state, {"step": recording_step([]), "read_artifact": read}, model, compactor
        )
        try:
            result = await runtime.invoke(
                stage_request().model_copy(
                    update={"artifacts": {"amendment": ref}, "result_artifacts": {}}
                )
            )
            assert result.failure is None, result.failure
            assert len(compactor.requests) == 1
            assert "Context checkpoint 1" in json.dumps(model.payloads[3])
            assert "read_input" in model.requests[3]["toolNames"]
            assert client.read_calls == 1 and result.result.result == room
        finally:
            await finish(runtime)

    asyncio.run(scenario())
