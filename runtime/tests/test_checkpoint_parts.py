"""Two long-running tool replies in three actual ADK sessions."""

import asyncio
import hashlib
import json
import logging
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from fakes.model import text_result, tool_call
from fakes.worker_state import WorkerState
from pydantic import TypeAdapter
from test_adk_runtime import (
    AdkWorkerRuntime,
    CapturingScriptedLlm,
    agent_template,
    build_context,
    stage_request,
)
from test_worker_checkpoint import FIXTURES, _ask

from contractor_runtime.contracts.allocation import HumanQuestionPolicy, WorkerCheckpoint
from contractor_runtime.contracts.base import WorkerSessionMode
from contractor_runtime.worker.checkpoint import MEDIA_TYPE, Conversation


def descriptor(snapshot, events):
    data = TypeAdapter(list[dict]).dump_json(events)
    name = (
        "events-"
        + hashlib.sha256((snapshot["runId"] + chr(0) + snapshot["source"]).encode()).hexdigest()
    )
    return dict(
        artifact=dict(
            name=name, namespace="checkpoints", revision="revision-" + snapshot["source"]
        ),
        source=snapshot["source"],
        count=len(events),
        size=len(data),
        digest=hashlib.sha256(data).hexdigest(),
    )


class Store:
    def __init__(self):
        self.parts = []
        self.uploads = []
        self.effects = []
        self.events = []
        self.source = "producer"
        self.ref = None

    async def write_artifact(self, ref, *, data, checkpoint, media_type, expected_revision):
        assert checkpoint and media_type == MEDIA_TYPE and expected_revision is None
        self.uploads.append(data)
        snapshot = json.loads(data)
        self.source = snapshot["source"]
        suffix = snapshot.pop("events")
        if "prefix" in snapshot:
            assert [snapshot.pop("prefix")] == self.parts
        else:
            self.parts = []
            self.events = []
        self.parts.append(descriptor(snapshot, suffix))
        self.events.extend(suffix)
        self.snapshot = {**snapshot, "events": self.events}
        self.ref = ref.model_copy(update={"revision": "root-" + self.source})
        assert self.ref.name == self.parts[-1]["artifact"]["name"].replace(
            "events-", "conversation-"
        )
        return SimpleNamespace(artifact=self.ref)

    async def read_artifact(self, ref, *, checkpoint, max_bytes):
        assert checkpoint and ref == self.ref
        data = json.dumps(
            dict(
                snapshot=self.snapshot,
                answer="both" if len(self.uploads) == 1 else "markdown",
                requestId=f"reply-{len(self.uploads)}",
                parts=self.parts,
            )
        ).encode()
        return SimpleNamespace(artifact=ref, media_type=MEDIA_TYPE, data=data)


async def run(path, store, script):
    async def read_artifact():
        store.effects.append("read")
        return {"result": "private-source-" + "a" * 12000}

    path.mkdir()
    context = build_context(path, WorkerState(), {"read_artifact": read_artifact})
    n = len(store.uploads)
    context = replace(
        context,
        worker_session_mode=WorkerSessionMode.ISOLATED,
        template_ref=agent_template().ref,
        ask_human=HumanQuestionPolicy(
            sourceStageExecutionId=store.source, options=["markdown", "both"]
        ),
        stage_execution_id=["producer", "middle", "last"][n],
        allocation_id=f"allocation-{n}",
        checkpoint=WorkerCheckpoint(
            mode="resume_and_ask" if n == 1 else "resume", artifact=store.ref
        )
        if n
        else None,
    )
    model = CapturingScriptedLlm(model="scripted", responses=script)
    worker = AdkWorkerRuntime(context, model, feedback_client_factory=lambda *_: store)
    await worker.start()
    try:
        result = await worker.invoke(
            stage_request().model_copy(update={"artifacts": {}, "parameters": {}})
        )
        return result, model.payloads
    finally:
        await worker.finalize(datetime.now(UTC) + timedelta(seconds=10))


async def twice(path):
    store = Store()
    first, _ = await run(
        path / "first", store, [tool_call("read_artifact", {}, call_id="read-1"), _ask()]
    )
    assert not first.failure and first.pause == store.ref
    part = deepcopy(store.parts[0])
    second, calls = await run(
        path / "second",
        store,
        [tool_call("ask_human", {"question": "Appendix?"}, call_id="format-2")],
    )
    assert (
        not second.failure
        and second.pause == store.ref
        and first.invocation_id == second.invocation_id
    )
    assert len(calls) == 1 and len(store.parts) == 2 and store.parts[0] == part
    assert b"private-source-" not in store.uploads[1] and len(store.uploads[1]) < len(
        store.uploads[0]
    )
    assert json.loads(store.uploads[1])["coveredReply"] == "reply-1"
    return store


def test_shared_only_suffix_transferred_and_one_piece_control(tmp_path, caplog):
    caplog.set_level(logging.DEBUG, logger="contractor_runtime.core.diagnostics")

    async def scenario():
        store = await twice(tmp_path)
        control = deepcopy(store)
        control.parts = [descriptor(control.snapshot, control.events)]
        final, requests = await run(tmp_path / "final", store, [text_result("Done")])
        baseline, other = await run(tmp_path / "control", control, [text_result("Done")])
        assert not final.failure and not baseline.failure
        assert len(requests) == len(other) == 1
        assert requests[0]["messages"] == other[0]["messages"]
        body = json.dumps(requests[0]["messages"])
        assert body.count("both") == body.count("markdown") == body.count("private-source-") == 1
        assert store.effects == ["read"] and len(store.uploads) == 2
        encoded = [
            record
            for record in caplog.records
            if getattr(record, "phase", None) == "worker_checkpoint_admission"
            and record.outcome == "encoded"
        ]
        assert [r.checkpointParts for r in encoded] == [1, 2]
        assert [r.reusedBytes for r in encoded] == [0, store.parts[0]["size"]]
        assert [r.inputBytes for r in encoded] == list(map(len, store.uploads))
        assert [r.messageCount for r in encoded] == [part["count"] for part in store.parts]
        print(
            "encoded bytes",
            len(store.uploads[0]),
            len(store.uploads[1]),
            "reused",
            store.parts[0]["size"],
        )

    asyncio.run(scenario())


def test_shared_changed_same_length_prefix_rebases(tmp_path, monkeypatch):
    upload = Conversation.upload

    async def change_source(self, session, *args, **kwargs):
        if self.base:
            response = session.events[2].get_function_responses()[0].response
            response["result"] = response["result"].replace("aaaa", "bbbb", 1)
        return await upload(self, session, *args, **kwargs)

    monkeypatch.setattr(Conversation, "upload", change_source)

    async def scenario():
        store = Store()
        first, _ = await run(
            tmp_path / "first", store, [tool_call("read_artifact", {}, call_id="read-1"), _ask()]
        )
        assert not first.failure and first.pause == store.ref
        second, _ = await run(
            tmp_path / "second",
            store,
            [tool_call("ask_human", {"question": "Appendix?"}, call_id="format-2")],
        )
        assert not second.failure and second.pause == store.ref
        assert len(store.parts) == 1 and "prefix" not in json.loads(store.uploads[1])
        assert store.uploads[1].count(b"private-source-") == 1
        final, requests = await run(tmp_path / "finish", store, [text_result("Done")])
        assert not final.failure and len(requests) == 1
        body = json.dumps(requests[0]["messages"])
        assert body.count("both") == body.count("markdown") == body.count("private-source-") == 1
        assert store.effects == ["read"]

    asyncio.run(scenario())


CASES = json.loads((FIXTURES / "worker-checkpoint-parts.json").read_text())


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["name"])
def test_shared_part_contract(tmp_path, case):
    async def scenario():
        store = await twice(tmp_path)
        store.parts = [deepcopy(store.parts[index]) for index in case["order"]]
        for field, value in case.get("first", {}).items():
            if field == "artifact":
                store.parts[0]["artifact"].update(value)
            else:
                store.parts[0][field] = value
        store.snapshot["version"] = case.get("version", 1)
        final, requests = await run(tmp_path / "final", store, [text_result("Done")])
        assert bool(requests) == case["valid"] and bool(final.failure) != case["valid"]
        assert store.effects == ["read"]

    asyncio.run(scenario())


def test_shared_prior_reply_cannot_answer_next_wait(tmp_path):
    async def scenario():
        store = await twice(tmp_path)
        store.snapshot["coveredReply"] = "reply-2"
        final, requests = await run(tmp_path / "final", store, [text_result("Unexpected")])
        assert final.failure and not requests and store.effects == ["read"]

    asyncio.run(scenario())
