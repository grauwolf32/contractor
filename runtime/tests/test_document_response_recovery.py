import asyncio
from datetime import UTC, datetime, timedelta

import pytest
from fakes.model import scripted_model, text_result, thought_result
from fakes.worker_state import WorkerState
from google.genai import types
from test_adk_runtime import create_runtime, stage_request


@pytest.mark.parametrize("checkpoint", [False, True])
@pytest.mark.parametrize(
    "reasons", [("length", "length"), ("length", "empty"), ("empty", "length"), ("empty", "empty")]
)
def test_usable_main_reply_renews_document_recovery(tmp_path, checkpoint, reasons):
    from test_worker_compaction import (
        COMPACTOR_MODEL,
        compact_context,
        recording_step,
        step,
        summary,
        usage,
    )

    from contractor_runtime.worker.factory import AdkWorkerRuntimeFactory

    async def scenario():
        def rejected(reason):
            reply = usage(thought_result("private reasoning"), 100)
            reply.finish_reason = (
                types.FinishReason.MAX_TOKENS if reason == "length" else types.FinishReason.STOP
            )
            return reply

        effects = []
        state = WorkerState()
        context = compact_context(tmp_path, state, {"step": recording_step(effects)})
        model = scripted_model(
            [
                step("one", 100),
                step("two", 100),
                rejected(reasons[0]),
                step("three", 500 if checkpoint else 100),
                rejected(reasons[1]),
                text_result("Complete document"),
            ]
        )
        compactor = scripted_model([summary("Three steps recorded.")], model=COMPACTOR_MODEL)
        runtime = await AdkWorkerRuntimeFactory(
            lambda build: compactor if build.model_policy.model == COMPACTOR_MODEL else model
        ).create(context)
        try:
            result = await runtime.invoke(stage_request())
            assert effects == ["one", "two", "three"]
            assert len(compactor.requests) == int(checkpoint)
            assert len(model.requests) == 7  # six main replies and the finalizer
            assert result.failure is None
            for index, reason in zip((3, 5), reasons, strict=True):
                expected = (
                    "complete shorter answer or complete tool call"
                    if reason == "length"
                    else "Provide a usable answer or complete tool call"
                )
                assert model.requests[index]["contentText"].count(expected) == 1
            metrics = (await state.snapshot())["lastCompletedInvocation"]["metrics"]
            assert metrics["modelCalls"] == 7 + int(checkpoint)
            assert metrics["totalTokens"] == 535 + 410 * int(checkpoint)
        finally:
            await runtime.finalize(datetime.now(UTC) + timedelta(seconds=1))

    asyncio.run(scenario())


def test_compactor_alone_does_not_renew_response_recovery(tmp_path):
    from test_worker_compaction import (
        COMPACTOR_MODEL,
        compact_context,
        recording_step,
        step,
        summary,
        usage,
    )

    from contractor_runtime.worker.factory import AdkWorkerRuntimeFactory

    async def scenario():
        def limited(prompt):
            reply = usage(thought_result("private reasoning"), prompt)
            reply.finish_reason = types.FinishReason.MAX_TOKENS
            return reply

        effects = []
        state = WorkerState()
        context = compact_context(tmp_path, state, {"step": recording_step(effects)})
        model = scripted_model([step("one", 100), step("two", 100), limited(500), limited(100)])
        compactor = scripted_model([summary("Two steps recorded.")], model=COMPACTOR_MODEL)
        runtime = await AdkWorkerRuntimeFactory(
            lambda build: compactor if build.model_policy.model == COMPACTOR_MODEL else model
        ).create(context)
        try:
            result = await runtime.invoke(stage_request())
            assert effects == ["one", "two"]
            assert len(compactor.requests) == 1
            assert len(model.requests) == 4
            assert (
                model.requests[3]["contentText"].count(
                    "complete shorter answer or complete tool call"
                )
                == 1
            )
            assert result.failure.code == "worker_output_limit_exceeded"
            metrics = (await state.snapshot())["lastCompletedInvocation"]["metrics"]
            assert metrics["modelCalls"] == 5
            assert metrics["totalTokens"] == 822
        finally:
            await runtime.finalize(datetime.now(UTC) + timedelta(seconds=1))

    asyncio.run(scenario())


@pytest.mark.parametrize("kind", ["empty", "space", "thought"])
@pytest.mark.parametrize("repeated", [False, True])
def test_document_worker_recovers_once(tmp_path, kind, repeated):
    async def scenario():
        def blank():
            response = (
                thought_result("private")
                if kind == "thought"
                else text_result(" " if kind == "space" else "")
            )
            response.finish_reason = types.FinishReason.STOP
            return response

        model = scripted_model([blank(), blank() if repeated else text_result("Complete document")])
        state = WorkerState()
        runtime = await create_runtime(tmp_path, state, {}, model)
        try:
            result = await runtime.invoke(stage_request())
            if repeated:
                assert result.failure.code == "worker_result_missing"
                assert len(model.requests) == 2
            else:
                assert result.failure is None
                assert len(model.requests) == 3  # two main calls and normal finalizer
            snapshot = await state.snapshot()
            metrics = snapshot["lastCompletedInvocation"]["metrics"]
            assert metrics["modelCalls"] == len(model.requests)
            assert metrics["totalTokens"] == 10 * len(model.requests)
        finally:
            await runtime.finalize(datetime.now(UTC) + timedelta(seconds=1))

    asyncio.run(scenario())


def test_document_recovery_honors_original_model_budget(tmp_path):
    async def scenario():
        blank = text_result("")
        blank.finish_reason = types.FinishReason.STOP
        model = scripted_model([blank])
        state = WorkerState()
        runtime = await create_runtime(tmp_path, state, {}, model, max_model_calls=1)
        try:
            result = await runtime.invoke(stage_request())
            assert result.failure.code == "worker_budget_exhausted"
            assert len(model.requests) == 1
        finally:
            await runtime.finalize(datetime.now(UTC) + timedelta(seconds=1))

    asyncio.run(scenario())


def test_shared_model_response_recovery():
    import json
    from pathlib import Path

    import httpx
    from google.adk.models.llm_request import LlmRequest

    from contractor_runtime.llm.client import new_gateway_client
    from contractor_runtime.llm.openai import GatewayModelError, OpenAICompatibleGatewayLlm
    from contractor_runtime.llm.response import (
        empty_stop_response,
        model_response_failed,
        output_limit_reached,
    )

    cases = json.loads(
        (
            Path(__file__).parents[2] / "api" / "testdata" / "model-response-recovery.json"
        ).read_text()
    )

    async def scenario(case):
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json=case["response"]))
        ) as http:
            model = OpenAICompatibleGatewayLlm(
                model="test",
                client_handle=new_gateway_client(
                    base_url="https://gateway.example/v1",
                    api_key="fixture",
                    timeout_seconds=10,
                    http_client=http,
                ),
            )
            empty, accepted, limited = False, False, False
            try:
                replies = [r async for r in model.generate_content_async(LlmRequest())]
                empty = empty_stop_response(replies[0])
                limited = output_limit_reached(replies[0])
                accepted = not empty and not limited and not model_response_failed(replies[0])
            except GatewayModelError as error:
                empty = error.empty_stop
            assert (empty, accepted, limited) == (
                case["emptyStop"],
                case["accepted"],
                case.get("outputLimited", False),
            ), case["name"]

    for case in cases:
        asyncio.run(scenario(case))


def test_document_recovery_cancellation_joins_second_call(tmp_path):
    async def scenario():
        blank = text_result("")
        blank.finish_reason = types.FinishReason.STOP
        model = scripted_model([blank, text_result("blocked")])
        model.block_call_number = 2
        runtime = await create_runtime(tmp_path, WorkerState(), {}, model)
        try:
            task = asyncio.create_task(runtime.invoke(stage_request()))
            await asyncio.wait_for(model.blocked.wait(), 3)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert len(model.requests) == 2
        finally:
            await runtime.finalize(datetime.now(UTC) + timedelta(seconds=1))

    asyncio.run(scenario())


def test_shared_removed_recovery_option_is_forbidden():
    import json
    from pathlib import Path

    from fakes.spec import allocation_spec

    from contractor_runtime.contracts.settings import ResolvedAgentTemplate

    cases = json.loads(
        (
            Path(__file__).parents[2] / "api" / "testdata" / "worker-recovery-template.json"
        ).read_text()
    )
    for case in cases:
        value = allocation_spec().agent_template.model_dump(by_alias=True, exclude_none=True)
        ResolvedAgentTemplate.model_validate(value)
        with pytest.raises(ValueError, match="responseRecovery"):
            ResolvedAgentTemplate.model_validate({**value, **case})


@pytest.mark.parametrize(
    "sequence", [("length",), ("length", "empty"), ("empty", "length"), ("length", "length")]
)
def test_output_limit_shares_the_empty_response_allowance(tmp_path, sequence):
    async def scenario():
        responses = []
        for reason in sequence:
            reply = text_result("partial" if reason == "length" else "")
            reply.finish_reason = (
                types.FinishReason.MAX_TOKENS if reason == "length" else types.FinishReason.STOP
            )
            responses.append(reply)
        if len(sequence) == 1:
            responses.append(text_result("Complete shorter document"))
        model = scripted_model(responses)
        state = WorkerState()
        runtime = await create_runtime(tmp_path, state, {}, model)
        try:
            result = await runtime.invoke(stage_request())
            if len(sequence) == 1:
                assert result.failure is None
                assert len(model.requests) == 3
            else:
                code = (
                    "worker_output_limit_exceeded"
                    if sequence[-1] == "length"
                    else "worker_result_missing"
                )
                assert result.failure.code == code
                assert len(model.requests) == 2
            assert all(r["maxOutputTokens"] == 4096 for r in model.requests)
            snapshot = await state.snapshot()
            assert snapshot["lastCompletedInvocation"]["metrics"]["totalTokens"] == 10 * len(
                model.requests
            )
        finally:
            await runtime.finalize(datetime.now(UTC) + timedelta(seconds=1))

    asyncio.run(scenario())


def test_output_limit_cumulative_budget_precedes_recovery(tmp_path):
    async def scenario():
        reply = text_result("partial")
        reply.finish_reason = types.FinishReason.MAX_TOKENS
        model = scripted_model([reply])
        runtime = await create_runtime(tmp_path, WorkerState(), {}, model, max_total_tokens=9)
        try:
            result = await runtime.invoke(stage_request())
            assert result.failure.code == "worker_budget_exhausted"
            assert len(model.requests) == 1
        finally:
            await runtime.finalize(datetime.now(UTC) + timedelta(seconds=1))

    asyncio.run(scenario())


def test_valid_stop_at_output_token_cap_has_no_recovery(tmp_path):
    async def scenario():
        reply = text_result("Complete document")
        reply.finish_reason = types.FinishReason.STOP
        model = scripted_model([reply])
        runtime = await create_runtime(tmp_path, WorkerState(), {}, model, max_output_tokens=3)
        try:
            result = await runtime.invoke(stage_request())
            assert result.failure is None
            assert len(model.requests) == 2
        finally:
            await runtime.finalize(datetime.now(UTC) + timedelta(seconds=1))

    asyncio.run(scenario())


@pytest.mark.parametrize("reason", ["empty", "length"])
@pytest.mark.parametrize("different_id", [False, True])
def test_recovery_does_not_repeat_actions_in_a_parallel_batch(tmp_path, reason, different_id):
    from fakes.model import tool_call
    from test_adk_runtime import FeedbackModel

    async def scenario():
        effects = []

        async def append_line(label: str, index: int) -> dict:
            """Append one numbered line."""
            effects.append((label, index))
            return {"written": index}

        def write(index, call_id, *, reverse=False):
            args = (
                {"index": index, "label": "line"} if reverse else {"label": "line", "index": index}
            )
            return tool_call("append_line", args, call_id=call_id)

        rejected = thought_result() if reason == "empty" else write(9, "partial")
        rejected.finish_reason = (
            types.FinishReason.STOP if reason == "empty" else types.FinishReason.MAX_TOKENS
        )
        batch = write(1, "retry" if different_id else "one", reverse=True)
        for call in [write(3, "new"), write(3, "parallel-duplicate")]:
            batch.content.parts.extend(call.content.parts)
        model = FeedbackModel(
            model="deterministic-fake",
            responses=[write(1, "one"), write(2, "two"), rejected, batch, text_result("Done")],
        )
        runtime = await create_runtime(tmp_path, WorkerState(), {"append_line": append_line}, model)
        try:
            result = await runtime.invoke(stage_request())
            assert result.failure is None
            assert effects == [("line", 1), ("line", 2), ("line", 3)]
            responses = model.tool_responses[4]
            assert (
                sum(r.get("error", {}).get("code") == "tool_call_not_executed" for r in responses)
                == 2
            )
            assert len(responses) == 5
        finally:
            await runtime.finalize(datetime.now(UTC) + timedelta(seconds=1))

    asyncio.run(scenario())


def test_duplicate_guard_is_limited_to_the_corrective_batch(tmp_path):
    from fakes.model import tool_call

    async def scenario():
        reads = []

        async def read_value(key: str) -> dict:
            """Read the current version of a value."""
            reads.append(key)
            return {"version": len(reads)}

        rejected = thought_result()
        rejected.finish_reason = types.FinishReason.STOP
        calls = [
            tool_call("read_value", {"key": "x"}, call_id=call_id)
            for call_id in ("initial", "correction", "later")
        ]
        model = scripted_model([calls[0], rejected, calls[1], calls[2], text_result("Done")])
        runtime = await create_runtime(tmp_path, WorkerState(), {"read_value": read_value}, model)
        try:
            result = await runtime.invoke(stage_request())
            assert result.failure is None
            assert reads == ["x", "x"]
        finally:
            await runtime.finalize(datetime.now(UTC) + timedelta(seconds=1))

    asyncio.run(scenario())


def test_recovery_keeps_prior_admissions_through_compaction(tmp_path):
    from test_worker_compaction import (
        COMPACTOR_MODEL,
        compact_context,
        recording_step,
        step,
        summary,
        usage,
    )

    from contractor_runtime.worker.factory import AdkWorkerRuntimeFactory

    async def scenario():
        effects = []
        context = compact_context(tmp_path, WorkerState(), {"step": recording_step(effects)})
        rejected = usage(thought_result(), 500)
        rejected.finish_reason = types.FinishReason.MAX_TOKENS
        model = scripted_model(
            [
                step("earlier", 100),
                step("recent", 100),
                rejected,
                step("earlier", 100, call_id="new-id"),
                text_result("Done"),
            ]
        )
        compactor = scripted_model([summary("Two completed operations.")], model=COMPACTOR_MODEL)
        runtime = await AdkWorkerRuntimeFactory(
            lambda build: compactor if build.model_policy.model == COMPACTOR_MODEL else model
        ).create(context)
        try:
            result = await runtime.invoke(stage_request())
            assert result.failure is None
            assert len(compactor.requests) == 1
            assert "complete shorter answer" in model.requests[3]["contentText"]
            assert effects == ["earlier", "recent"]
        finally:
            await runtime.finalize(datetime.now(UTC) + timedelta(seconds=1))

    asyncio.run(scenario())


def test_prior_indeterminate_action_is_not_replayed_and_new_invocation_is_independent(tmp_path):
    from fakes.model import tool_call
    from test_adk_runtime import FeedbackModel

    async def scenario():
        effects = []

        async def submit(value: str) -> dict:
            """Record a value, losing the first acknowledgement."""
            effects.append(value)
            if len(effects) == 1:
                raise TimeoutError("acknowledgement lost")
            return {"ok": True}

        def write(call_id):
            return tool_call("submit", {"value": "test"}, call_id=call_id)

        def rejected():
            response = thought_result()
            response.finish_reason = types.FinishReason.STOP
            return response

        model = FeedbackModel(
            model="deterministic-fake",
            responses=[
                write("first"),
                rejected(),
                write("retry"),
                text_result("Unconfirmed"),
                rejected(),
                write("next-invocation"),
                text_result("Done"),
            ],
        )
        runtime = await create_runtime(tmp_path, WorkerState(), {"submit": submit}, model)
        try:
            first = await runtime.invoke(stage_request())
            assert first.failure is None
            assert effects == ["test"]
            assert model.tool_responses[3][-1]["error"]["code"] == "tool_call_not_executed"
            second = await runtime.invoke(stage_request())
            assert second.failure is None
            assert effects == ["test", "test"]
        finally:
            await runtime.finalize(datetime.now(UTC) + timedelta(seconds=1))

    asyncio.run(scenario())
