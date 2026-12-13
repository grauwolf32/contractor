"""Real ADK continuations retain the existing fact publisher and logical quota."""

import asyncio
from datetime import UTC, datetime, timedelta

import jcs
import pytest
from fakes.model import scripted_model, text_result, tool_call
from google.genai import types
from test_adk_runtime import create_runtime, stage_request
from test_memory_fact_sources import MemorySources, make_tool, snapshot


@pytest.mark.parametrize("reason", ["empty", "length"])
@pytest.mark.parametrize("outcome", ["success", "exhausted", "quota", "cancelled", "budget"])
def test_fact_recovery_preserves_publication_and_quota(tmp_path, reason, outcome):
    async def scenario():
        artifacts = MemorySources()
        source = artifacts.seed(
            "snapshot", "selected", "application/json", jcs.canonicalize(snapshot())
        )
        fact, client, state = make_tool(artifacts, source)

        def publish(index):
            reply = tool_call(
                "fact",
                dict(
                    title=f"Observation {index}", description="Reported", memory_name="technology"
                ),
                call_id=f"fact-{index}",
            )
            reply.finish_reason = types.FinishReason.STOP
            return reply

        def rejected():
            reply = text_result("") if reason == "empty" else publish("truncated")
            reply.finish_reason = (
                types.FinishReason.STOP if reason == "empty" else types.FinishReason.MAX_TOKENS
            )
            return reply

        replies = [publish(i) for i in range(3)] + [rejected()]
        replies += (
            [rejected()]
            if outcome == "exhausted"
            else [publish(i) for i in range(3, 9)] + [text_result("Complete")]
            if outcome == "quota"
            else [text_result("Complete")]
        )
        model = scripted_model(replies, block_call_number=5 if outcome == "cancelled" else None)
        runtime = await create_runtime(
            tmp_path,
            state,
            {"fact": fact},
            model,
            response_recovery="document@1",
            max_model_calls=4 if outcome == "budget" else 16,
        )
        request = stage_request().model_copy(
            update={"artifacts": {"memories": source}, "result_artifacts": {}}
        )
        try:
            pending = asyncio.create_task(runtime.invoke(request))
            if outcome == "cancelled":
                await asyncio.wait_for(model.blocked.wait(), 5)
                pending.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await pending
            else:
                result = await pending
                if outcome == "exhausted":
                    assert result.failure.code == (
                        "worker_result_missing"
                        if reason == "empty"
                        else "worker_output_limit_exceeded"
                    )
                elif outcome == "budget":
                    assert result.failure.code == "worker_budget_exhausted"
                else:
                    assert result.failure is None
            assert len(client.requests) == (8 if outcome == "quota" else 3)
            assert len({r["invocationId"] for r in client.requests}) == 1
            assert len({r["submissionId"] for r in client.requests}) == len(client.requests)
            assert len({str(r["evidenceRefs"]) for r in client.requests}) == 1
            metrics = (await state.snapshot())["lastCompletedInvocation"]["metrics"]
            # A cancelled request has no received reply; rejected replies and
            # finalizer replies count normally. The quota error has no intake.
            received = len(model.requests) - int(outcome == "cancelled")
            assert metrics["modelCalls"] == len(model.requests)
            assert metrics["totalTokens"] == 10 * received
        finally:
            await runtime.finalize(datetime.now(UTC) + timedelta(seconds=1))

    asyncio.run(scenario())
