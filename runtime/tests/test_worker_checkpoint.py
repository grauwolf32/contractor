"""Shared binding and resume contract for a single isolated author."""

import asyncio
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from fakes.model import text_result, tool_call
from fakes.worker_state import WorkerState
from test_adk_runtime import (
    AdkWorkerRuntime,
    CapturingScriptedLlm,
    agent_template,
    build_context,
    stage_request,
)

from contractor_runtime.contracts.allocation import (
    AllocationSpec,
    HumanQuestionPolicy,
    WorkerCheckpoint,
)
from contractor_runtime.contracts.base import WorkerSessionMode
from contractor_runtime.contracts.grpc_wire import codec, runtime_pb2
from contractor_runtime.worker.checkpoint import MEDIA_TYPE

FIXTURES = Path(__file__).resolve().parents[2] / "api/testdata/v1alpha1"
CASES = json.loads((FIXTURES / "worker-checkpoint-cases.json").read_text())


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["name"])
def test_shared_worker_checkpoint_artifact_ref(case):
    raw = json.loads((FIXTURES / "valid/allocation-spec.json").read_text()) | case["fields"]
    if not case["valid"]:
        with pytest.raises(ValueError):
            AllocationSpec.model_validate_json(json.dumps(raw))
        return
    spec = AllocationSpec.model_validate_json(json.dumps(raw))
    wire = codec.encode(raw, runtime_pb2.AllocationSpec())
    restored = AllocationSpec.model_validate_json(json.dumps(codec.decode(wire)))
    assert spec.checkpoint == restored.checkpoint
    assert spec.ask_human == restored.ask_human


class Transfer:
    snapshot = None

    async def write_artifact(self, ref, *, data, checkpoint, media_type, expected_revision):
        assert checkpoint and media_type == MEDIA_TYPE and expected_revision is None
        self.snapshot = json.loads(data)
        self.ref = ref.model_copy(update={"revision": "exact"})
        return SimpleNamespace(artifact=self.ref)

    async def read_artifact(self, ref, *, checkpoint, max_bytes):
        assert checkpoint and ref == self.ref
        data = json.dumps(
            {"snapshot": self.snapshot, "answer": "both", "requestId": "req1"}
        ).encode()
        return SimpleNamespace(artifact=ref, media_type=MEDIA_TYPE, data=data)


async def _author(path, transfer, script, effects):
    async def read_artifact():
        effects.append("read")
        return {"result": "Rivers run downhill."}

    path.mkdir()
    context = build_context(path, WorkerState(), {"read_artifact": read_artifact})
    resume = transfer.snapshot is not None
    context = replace(
        context,
        worker_session_mode=WorkerSessionMode.ISOLATED,
        template_ref=agent_template().ref,
        ask_human=HumanQuestionPolicy(
            sourceStageExecutionId=context.stage_execution_id, options=["markdown", "both"]
        ),
        stage_execution_id="resume-1" if resume else context.stage_execution_id,
        allocation_id="allocation-2" if resume else context.allocation_id,
        checkpoint=WorkerCheckpoint(mode="resume", artifact=transfer.ref) if resume else None,
    )
    model = CapturingScriptedLlm(model="scripted", responses=script)
    runtime = AdkWorkerRuntime(context, model, feedback_client_factory=lambda *_: transfer)
    await runtime.start()
    try:
        request = stage_request().model_copy(update={"artifacts": {}, "parameters": {}})
        result = await runtime.invoke(request)
        return result, model.payloads
    finally:
        await runtime.finalize(datetime.now(UTC) + timedelta(seconds=10))


def _ask():
    return tool_call("ask_human", {"question": "Which format?"}, call_id="format-1")


@pytest.mark.parametrize("mixed", [False, True])
def test_shared_resume_question(tmp_path, mixed):
    asyncio.run(_resume_question(tmp_path, mixed))


async def _resume_question(tmp_path, mixed):
    store = Transfer()
    effects = []
    read = tool_call("read_artifact", {}, call_id="read-1")
    if mixed:
        read.content.parts.extend(_ask().content.parts)
    first, requests = await _author(
        tmp_path / "first", store, [read] if mixed else [read, _ask()], effects
    )
    assert first.failure is None and first.pause == store.ref
    assert len(requests) == (1 if mixed else 2) and effects == ["read"]
    assert store.snapshot["toolCalls"] == 2
    resumed, requests = await _author(
        tmp_path / "second", store, [text_result("Report made after both")], effects
    )
    assert resumed.failure is None and resumed.invocation_id == first.invocation_id
    assert len(requests) == 1 and effects == ["read"]
    body = json.dumps(requests[0]["messages"])
    assert body.count("Rivers run downhill.") == body.count("both") == 1
    assert "conversation-" not in body and "adk-session-" not in body


def test_shared_reject_two_questions(tmp_path):
    asyncio.run(_two(tmp_path))


async def _two(tmp_path):
    store = Transfer()
    event = _ask()
    event.content.parts.extend(
        tool_call("ask_human", {"question": "Another?"}, call_id="format-2").content.parts
    )
    result, requests = await _author(tmp_path / "first", store, [event], [])
    assert result.failure and not store.snapshot and len(requests) == 1


@pytest.mark.parametrize(
    "key,bad",
    [
        ("source", "foreign"),
        ("sessionId", "malformed"),
        ("sdkInvocationId", "changed"),
        ("templateDigest", "different"),
        ("modelDigest", "different"),
        ("modelCalls", 1001),
        ("operationId", 0),
        ("totalTokens", 100000001),
        ("events", [{}] * 513),
        ("question", "x" * (4 << 20)),
    ],
)
def test_shared_reject_incompatible_checkpoint_before_inference(tmp_path, key, bad):
    async def scenario():
        store = Transfer()
        effects = []
        first, _ = await _author(tmp_path / "first", store, [_ask()], effects)
        assert first.pause is not None
        store.snapshot[key] = bad
        result, requests = await _author(
            tmp_path / "second", store, [text_result("Unexpected")], effects
        )
        assert result.failure and not requests and not effects

    asyncio.run(scenario())
