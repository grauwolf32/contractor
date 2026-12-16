"""Exercise real sequential Worker invocations with an answer-only transport."""

import asyncio
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta

from fakes.model import text_result, tool_call
from fakes.worker_state import WorkerState
from test_adk_runtime import (
    AdkWorkerRuntime,
    CapturingScriptedLlm,
    agent_template,
    assert_balanced_tool_calls,
    build_context,
    stage_request,
)
from test_worker_checkpoint import FIXTURES, Transfer, _ask, _author

from contractor_runtime.contracts.allocation import HumanQuestionPolicy
from contractor_runtime.contracts.base import WorkerSessionMode

REPORT = '# Rivers\n\nRivers run downhill.\n\n{"direction":"downhill"}'


class Transport(Transfer):
    def __init__(self):
        self.writes = []
        self.reads = []

    async def write_artifact(self, ref, **kwargs):
        self.writes.append(len(kwargs["data"]))
        return await super().write_artifact(ref, **kwargs)

    async def read_artifact(self, ref, **kwargs):
        self.reads.append(kwargs["max_bytes"])
        response = await super().read_artifact(ref, **kwargs)
        if kwargs["max_bytes"] == 4096:
            # This is the entire live response. The Server sends no history.
            response.data = (FIXTURES / "worker-live-reply.json").read_bytes()
        return response


async def exercise(path, mode):
    effects = []

    async def read_artifact():
        effects.append("read")
        return {"result": "Rivers run downhill."}

    store = Transport()
    path.mkdir()
    context = build_context(path, WorkerState(), {"read_artifact": read_artifact})
    context = replace(
        context,
        worker_session_mode=WorkerSessionMode.ISOLATED,
        template_ref=agent_template().ref,
        ask_human=HumanQuestionPolicy(
            sourceStageExecutionId=context.stage_execution_id, options=["markdown", "both"]
        ),
    )
    request = stage_request().model_copy(update={"artifacts": {}, "parameters": {}})
    model = CapturingScriptedLlm(
        model="scripted",
        responses=[tool_call("read_artifact", {}, call_id="read-1"), _ask(), text_result(REPORT)],
    )
    worker = AdkWorkerRuntime(context, model, feedback_client_factory=lambda *_: store)
    await worker.start()
    runner = worker._runner
    try:
        paused = await worker.invoke(request)
        assert not paused.failure and paused.pause == store.ref
        assert len(model.payloads) == 2 and effects == ["read"]
        assert len(store.writes) == 1 and not store.reads
        assert store.snapshot["modelCalls"] == store.snapshot["toolCalls"] == 2
        assert store.snapshot["totalTokens"] == 20
        assert not worker._invocation.lock.locked()
        if mode == "live":
            result = await worker.invoke(request)
            assert result.failure is None, result.failure
            assert worker._runner is runner and result.invocation_id == paused.invocation_id
            assert result.result.result == REPORT and result.pause is None
            assert len(model.payloads) == 3 and store.reads == [4096]
            assert len(store.writes) == 1
            final = model.payloads[-1]
            duplicate = await worker.invoke(request)
            assert duplicate.failure and len(model.payloads) == 3
    finally:
        await worker.finalize(datetime.now(UTC) + timedelta(seconds=10))
        assert not worker._session_lifecycle.active_session_id
        assert worker._conversation is None

    if mode == "cancel":
        assert not store.reads
        return None
    if mode == "cold":
        receiver, payloads = await _author(path / "new", store, [text_result(REPORT)], effects)
        assert not receiver.failure and receiver.result.result == REPORT
        assert receiver.invocation_id == paused.invocation_id
        assert len(payloads) == 1 and len(store.reads) == 1 and store.reads[0] > 4096
        final = payloads[0]
    assert_balanced_tool_calls(final)
    body = json.dumps(final["messages"])
    assert body.count("Rivers run downhill.") == body.count("both") == 1
    assert effects == ["read"]
    return final


def test_shared_live_or_replaced_author(tmp_path):
    async def scenario():
        held = await exercise(tmp_path / "live", "live")
        restored = await exercise(tmp_path / "expired", "cold")
        assert held["messages"] == restored["messages"]
        assert held.get("tools") == restored.get("tools")

    asyncio.run(asyncio.wait_for(scenario(), timeout=30))


def test_shared_cancel_held_author(tmp_path):
    asyncio.run(asyncio.wait_for(exercise(tmp_path / "cancel", "cancel"), timeout=30))
