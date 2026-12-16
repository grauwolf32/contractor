"""Test-only transfer at the joined ADK boundary, before Contractor seals history."""

from __future__ import annotations

import asyncio
import gzip
import json
import subprocess
import sys
import uuid
from contextlib import aclosing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
from fakes.model import text_result, tool_call
from fakes.worker_state import WorkerState
from google.adk.apps import ResumabilityConfig
from google.adk.events import Event
from google.adk.sessions.session import Session
from google.adk.tools.long_running_tool import LongRunningFunctionTool
from google.genai import types
from test_adk_runtime import (
    CapturingScriptedLlm,
    assert_balanced_tool_calls,
    create_runtime,
    stage_request,
)

from contractor_runtime.contracts.base import WorkerSessionMode
from contractor_runtime.core.diagnostics import bind_correlation
from contractor_runtime.worker import sessions

DOCUMENT = "Rivers run downhill."
REPORT = f"# Notes\n\n{DOCUMENT}"
ANSWER = {"format": "markdown", "operationId": 2}


def _script(case):
    read = tool_call("read_document", {}, call_id="read-1")
    ask = tool_call("ask_human", {}, call_id="format-1")
    if case == "two":
        ask.content.parts.extend(tool_call("ask_human", {}, call_id="format-2").content.parts)
    if case in {"mixed", "cancel"}:
        read.content.parts.extend(ask.content.parts)
        return [read]
    return [read, ask]


def _pending(session):
    closed = {fr.id for e in session.events for fr in e.get_function_responses()}
    return [
        (e, call)
        for e in session.events
        for call in e.get_function_calls()
        if call.id not in closed
    ]


async def _answer(service, session):
    # This is the simulated decision reader. Never feed an already appended
    # FunctionResponse back through new_message on a delivery retry.
    pending = _pending(session)
    if len(pending) != 1:
        raise ValueError("expected exactly one open question")
    source, call = pending[0]
    assert call.name == "ask_human" and call.id in source.long_running_tool_ids
    event = Event(
        id="answer-1",
        author="user",
        invocation_id=source.invocation_id,
        content=types.Content(
            role="user",
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        name=call.name, id=call.id, response=ANSWER
                    )
                )
            ],
        ),
    )
    await service.append_event(session=session, event=event)
    return event


async def _probe(path, case, *, snapshot=None, control=False, native=False):
    effects = []
    entered = asyncio.Event()
    joined = asyncio.Event()

    async def read_document() -> dict:
        """Read the fixed document."""
        effects.append("read")
        if case == "cancel":
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                joined.set()
        return {"text": DOCUMENT}

    async def ask_human():
        """Choose the format of the report."""
        effects.append("ask")
        if control:
            return {"format": "markdown"}
        return None

    script = [] if snapshot else _script(case)
    if control or snapshot or native:
        script.append(text_result(REPORT))
    model = CapturingScriptedLlm(model="scripted", responses=script)
    runtime = await create_runtime(
        path,
        WorkerState(),
        {"read_document": read_document, "ask_human": ask_human},
        model,
        session_mode=WorkerSessionMode.ISOLATED,
    )
    runtime._agent.tools[-1] = LongRunningFunctionTool(ask_human)
    runner = runtime._runner
    runner.resumability_config = ResumabilityConfig(is_resumable=True)
    service = runtime._session_service
    history = runtime._tool_history
    lifecycle = runtime._session_lifecycle
    result = {"effects": effects}
    original_after = runtime._plugin.after_tool_callback
    original_completed = history.completed

    async def defer_question(**kwargs):
        if kwargs["tool"].name == "ask_human" and kwargs["result"] is None:
            # Exercise real accounting while suppressing the ordinary None
            # wrapper that would acknowledge this tool before the owner replies.
            await original_after(**kwargs)
            return None
        return await original_after(**kwargs)

    async def record_completed(context, response):
        if context.function_call_id.startswith("format-") and response["result"] is None:
            return
        await original_completed(context, response)

    if not native and not control:
        runtime._plugin.after_tool_callback = defer_question
        history.completed = record_completed

    run = runner.run_async
    seal = runtime._turns.seal

    async def capture():
        if history.needs_seal and not joined.is_set():
            current = await lifecycle.active_session()
            budget = runtime._invocation.budget
            result["snapshot"] = {
                "session": current.model_dump_json(by_alias=True, exclude_none=True),
                "counts": [budget.model_calls, budget.tool_calls, budget.total_tokens],
            }
            if case == "two":
                with pytest.raises(ValueError, match="exactly one"):
                    await _answer(service, current)
        await seal()
        settled = await lifecycle.active_session()
        result["answer_ids"] = [
            e.id for e in settled.events if e.author == "user" and e.get_function_responses()
        ]
        result["settled"] = {
            r.id: r.response for e in settled.events for r in e.get_function_responses()
        }

    runtime._turns.seal = capture

    async def resume(**kwargs):
        current = await lifecycle.active_session()
        assert old.id == current.id
        # The fixture has no application State. Retain the new Contractor
        # projection and never reapply prior State deltas over it.
        for event in old.events:
            event.actions.state_delta = {}
            await service.append_event(session=current, event=event)
        answer = await _answer(service, current)
        assert answer.invocation_id == kwargs["invocation_id"]
        with pytest.raises(ValueError, match="exactly one"):
            await _answer(service, current)
        budget = runtime._invocation.budget
        budget.model_calls, budget.tool_calls, budget.total_tokens = snapshot["counts"]
        kwargs["new_message"] = None
        async with aclosing(run(**kwargs)) as events:
            async for event in events:
                yield event

    request = stage_request().model_copy(update={"artifacts": {}, "parameters": {}})
    invocation_id = None
    session_uuid = uuid.uuid4()
    if snapshot:
        runner.run_async = resume
        old = Session.model_validate_json(snapshot["session"])
        session_uuid = uuid.UUID(old.id.removeprefix("adk-session-"))
        invocation_id = _pending(old)[0][0].invocation_id
    try:
        # invoke() always mints an invocation ID. Enter its traced body with
        # the old ID on restore. Keep the real session creation and deletion.
        with patch.object(sessions, "uuid") as ids, bind_correlation(invocationId=invocation_id):
            ids.uuid4.return_value = session_uuid
            if case == "cancel":
                task = asyncio.create_task(runtime.invoke(request))
                await asyncio.wait_for(entered.wait(), 10)
                runtime.cancel_active(task)
                with pytest.raises(asyncio.CancelledError):
                    await task
                assert joined.is_set()
            else:
                completion = await (
                    runtime._invoke_traced(request) if snapshot else runtime.invoke(request)
                )
                if snapshot or control:
                    assert completion.result is not None, completion.failure
                    result["report"] = completion.result.result
                elif not native:
                    assert completion.failure is not None
                    result["failure"] = completion.failure.code
        result["requests"] = model.payloads
        assert lifecycle.active_session_id is None
        assert (
            await service.get_session(
                app_name=runtime._app_name,
                user_id=runtime._user_id,
                session_id=f"adk-session-{session_uuid.hex}",
            )
            is None
        )
        return result
    finally:
        await runtime.finalize(datetime.now(UTC) + timedelta(seconds=10))


def _process(path, case, snapshot=None):
    child = subprocess.run(
        [sys.executable, __file__, str(path), case],
        input=json.dumps(snapshot),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert child.returncode == 0, child.stderr
    return json.loads(child.stdout)


@pytest.mark.parametrize("case", ["sequential", "mixed"])
def test_worker_checkpoint_across_processes(tmp_path, case):
    first = _process(tmp_path / "source", case)
    assert sorted(first["effects"]) == ["ask", "read"]
    assert len(first["requests"]) == (2 if case == "sequential" else 1)
    snapshot = first["snapshot"]
    session = Session.model_validate_json(snapshot["session"])
    assert [call.id for _, call in _pending(session)] == ["format-1"]
    assert [r.id for e in session.events for r in e.get_function_responses()] == ["read-1"]
    assert snapshot["counts"] == [len(first["requests"]), 2, 10 * len(first["requests"])]
    assert first["settled"]["format-1"]["error"]["code"] == "tool_call_outcome_unknown"
    assert first["failure"] == "worker_result_missing"
    body = snapshot["session"].encode()
    print(case, len(session.events), len(body), len(gzip.compress(body, compresslevel=1)))
    second = _process(tmp_path / "receiver", case, snapshot)
    control = asyncio.run(_probe(tmp_path / "control", case, control=True))
    assert second["effects"] == []
    assert first["requests"] == control["requests"][:-1]
    assert second["answer_ids"] == ["answer-1"]
    assert second["settled"]["format-1"] == ANSWER
    assert second["report"] == control["report"] == REPORT
    assert second["requests"] == [control["requests"][-1]]
    payload = second["requests"][0]
    assert_balanced_tool_calls(payload)
    tools = [m for m in payload["messages"] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tools] == ["read-1", "format-1"]
    assert json.loads(tools[0]["content"]) == {"text": DOCUMENT, "operationId": 1}
    assert json.loads(tools[1]["content"]) == ANSWER


def test_unmodified_plugin_acknowledges_none(tmp_path):
    result = asyncio.run(_probe(tmp_path, "sequential", native=True))
    assert result["settled"]["format-1"] == {"result": None, "operationId": 2}


def test_two_questions_are_ambiguous(tmp_path):
    result = asyncio.run(_probe(tmp_path, "two"))
    assert len(result["requests"]) == 2
    assert result["effects"].count("ask") == 2
    session = Session.model_validate_json(result["snapshot"]["session"])
    assert {call.id for _, call in _pending(session)} == {"format-1", "format-2"}


def test_cancel_joins_sibling_without_continuation(tmp_path):
    result = asyncio.run(_probe(tmp_path, "cancel"))
    assert len(result["requests"]) == 1
    assert "snapshot" not in result
    assert result["settled"]["read-1"]["error"]["code"] == "tool_call_cancelled"


if __name__ == "__main__":
    from contractor_runtime.contracts.codec import decode_private
    from contractor_runtime.contracts.shared_config import SharedConfig
    from contractor_runtime.shared_config import install_shared_config

    config = decode_private(
        SharedConfig, (Path(__file__).parent / "testdata/shared-config.json").read_bytes()
    )
    install_shared_config(config.snapshot())
    print(
        json.dumps(
            asyncio.run(_probe(Path(sys.argv[1]), sys.argv[2], snapshot=json.load(sys.stdin)))
        )
    )
