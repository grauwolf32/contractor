"""One accepted selection, with no trailing Gateway call even with spare budget."""

import asyncio
import json
from pathlib import Path

import httpx
import pytest
from fakes.model import scripted_model, text_result, tool_call
from fakes.worker_state import WorkerState
from test_adk_gateway_conformance import chat, gateway_model
from test_adk_runtime import create_runtime, stage_request
from test_inquiry import Session
from test_inquiry_completion import close
from test_text_artifacts_toolset import runtime_settings

from contractor_runtime.contracts.actions import ActionMenu
from contractor_runtime.contracts.artifacts import ArtifactRef
from contractor_runtime.contracts.base import WorkerSessionMode
from contractor_runtime.toolsets.text_artifacts.tools import ActionSelectionToolsetFactory

MENU = Path(__file__).parents[2] / "api/testdata/workflow-action-menu.json"


@pytest.mark.parametrize(
    "problem",
    ["ok", "stop", "enum", "mixed", "extra", "type", "missing", "size", "agent", "guard", "bytes"],
)
def test_shared_handoff_stops_after_first_accepted_call(tmp_path, problem, monkeypatch):
    from contractor_runtime.worker.instrumentation import WorkerInstrumentationPlugin

    if problem == "guard":
        # Simulate an SDK that ignores the native stop signal.
        after = WorkerInstrumentationPlugin.after_tool_callback

        async def ignore_native_stop(self, **kwargs):
            response = await after(self, **kwargs)
            kwargs["tool_context"].actions.skip_summarization = False
            return response

        monkeypatch.setattr(WorkerInstrumentationPlugin, "after_tool_callback", ignore_native_stop)
    before = WorkerInstrumentationPlugin.before_model_callback
    attempts = []

    async def count(self, **kwargs):
        attempts.append(self.terminal_settled)
        return await before(self, **kwargs)

    monkeypatch.setattr(WorkerInstrumentationPlugin, "before_model_callback", count)

    async def scenario():
        s = Session(tmp_path)
        state = WorkerState()
        menu = ActionMenu.model_validate_json(MENU.read_bytes())
        if problem == "bytes":
            menu.actions["explain"].max_argument_bytes = 27
        tools = await ActionSelectionToolsetFactory(lambda *_: s.client).create_selected(
            selected=["select_action"],
            namespace="builder",
            allocation_id="allocation-1",
            runtime_settings=runtime_settings(),
            resources=state.resources,
            action_menu=menu,
            stage_execution_id="stage-7",
        )
        request = stage_request().model_copy(
            update={
                "result_artifacts": {"decision": ArtifactRef(namespace="builder", name="decision")}
            }
        )
        alias = "stop" if problem == "stop" else "summarize" if problem == "agent" else "explain"
        args = {
            "stop": {},
            "summarize": {"task": "Edit"},
            "explain": {"audience": "editor", "focus": "Цены"},
        }[alias]
        script = []
        if problem not in {"ok", "agent", "stop", "guard"}:
            bad = {
                "enum": {"audience": "unknown"},
                "bytes": {**args, "focus": "Цены!"},
                "mixed": args,
                "extra": {**args, "ref": "other"},
                "type": {"audience": 3},
                "missing": {},
                "size": {**args, "focus": "123456"},
            }[problem]
            first = tool_call("call_explain", bad, call_id="invalid")
            if problem == "mixed":
                first.content.parts.extend(
                    tool_call("call_stop", {}, call_id="second").content.parts
                )
            script.append(first)
        script.append(tool_call("call_" + alias, args, call_id="valid"))
        calls = len(script)
        model = scripted_model([*script, text_result("unexpected extra request")])
        runtime = await create_runtime(tmp_path, state, dict(tools), model, max_model_calls=6)
        try:
            reply = await runtime.invoke(request)
            assert reply.failure is None, reply.failure
            assert len(model.requests) == calls
            assert attempts == [False] * calls + ([True] if problem == "guard" else [])
            assert s.client.write_calls == 1
            doc = {"schema": "contractor.call-decision.v1", "producer": "stage-7", "kind": "stop"}
            if alias != "stop":
                doc.update(kind="execute", action=alias, arguments=args)
            assert s.doc("builder", "decision") == doc
        finally:
            await close(runtime)

    asyncio.run(scenario())


async def _prepare_handoff(tmp_path):
    s, state = Session(tmp_path), WorkerState()
    tools = await ActionSelectionToolsetFactory(lambda *_: s.client).create_selected(
        selected=["select_action"],
        namespace="builder",
        allocation_id="allocation-1",
        runtime_settings=runtime_settings(),
        resources=state.resources,
        action_menu=ActionMenu.model_validate_json(MENU.read_bytes()),
        stage_execution_id="stage-7",
    )
    request = stage_request().model_copy(
        update={"result_artifacts": {"decision": ArtifactRef(namespace="builder", name="decision")}}
    )
    return s, state, dict(tools), request


def test_shared_handoff_tool_free_continuation_keeps_history(tmp_path, monkeypatch):
    from contractor_runtime.worker.adk_turn import AdkTurnRunner

    reads, requests, turns = [], [], []
    original = AdkTurnRunner.events

    def track_turn(self, logical_id, sdk_id, session_id, prompt):
        turns.append((logical_id, sdk_id, session_id))
        return original(self, logical_id, sdk_id, session_id, prompt)

    monkeypatch.setattr(AdkTurnRunner, "events", track_turn)

    async def read_artifact(key: str) -> dict:
        """Read a test note."""
        reads.append(key)
        return {"evidence": "note-" + key}

    async def gateway(request):
        payload = json.loads(request.content)
        requests.append(payload)
        if len(requests) == 1:
            return httpx.Response(
                200,
                json=chat(
                    {
                        "content": None,
                        "tool_calls": [
                            {
                                "type": "function",
                                "id": key,
                                "function": {
                                    "name": "read_artifact",
                                    "arguments": json.dumps({"key": key}),
                                },
                            }
                            for key in ["one", "two"]
                        ],
                    },
                    finish_reason="tool_calls",
                ),
            )
        if len(requests) == 2:
            return httpx.Response(
                200,
                json=chat(
                    {
                        "content": "I choose explanation for editor.",
                        "reasoning_content": "unshared-thought",
                    }
                ),
            )
        return httpx.Response(
            200,
            json=chat(
                {
                    "content": json.dumps(
                        {
                            "decision": {
                                "action": "explain",
                                "arguments": {"audience": "editor", "focus": None},
                            }
                        }
                    )
                }
            ),
        )

    async def scenario():
        s, state, tools, request = await _prepare_handoff(tmp_path)
        tools["read_artifact"] = read_artifact
        async with httpx.AsyncClient(transport=httpx.MockTransport(gateway)) as http:
            runtime = await create_runtime(
                tmp_path,
                state,
                tools,
                gateway_model(http),
                session_mode=WorkerSessionMode.ISOLATED,
                max_model_calls=3,
            )
            try:
                reply = await runtime.invoke(request)
                assert reply.failure is None, reply.failure
                assert sorted(reads) == ["one", "two"]
                assert len(requests) == 3
                main_turn, final_turn = turns
                assert main_turn[0] == final_turn[0]  # One logical Worker invocation.
                assert main_turn[1] != final_turn[1]  # Two distinct ADK Runner turns.
                assert main_turn[2] == final_turn[2]  # The same session.
                first, second, final = requests
                assert "Call alone." in json.dumps(first["tools"])
                assert "Call alone." not in json.dumps(final["response_format"])
                for earlier in (first, second):
                    assert earlier["tool_choice"] == "auto" and "parallel_tool_calls" not in earlier
                    assert "response_format" not in earlier
                assert "tools" not in final and "tool_choice" not in final
                assert final["model"] == first["model"]
                assert final["response_format"]["json_schema"]["strict"]
                branches = final["response_format"]["json_schema"]["schema"]["properties"][
                    "decision"
                ]["anyOf"]
                assert [v["properties"]["action"]["enum"][0] for v in branches[:-1]] == [
                    "explain",
                    "summarize",
                    "verbatim",
                    "stop",
                ]
                messages = final["messages"]
                msg = json.dumps(messages)
                assert "Build a report" in msg and "I choose explanation for editor." in msg
                assert "unshared-thought" not in msg
                assert {m["tool_call_id"] for m in messages if m["role"] == "tool"} == {
                    "one",
                    "two",
                }
                assert "note-one" in msg and "note-two" in msg
                assert s.client.write_calls == 1
                assert s.doc("builder", "decision")["arguments"] == {"audience": "editor"}
                report = state.metrics.build_report(report_id="r", duration_ms=1).metrics
                assert report.model_phases.finalization.model_calls == 1
                assert report.model_phases.main.model_calls == 2
                assert report.model_calls == 3
            finally:
                await close(runtime)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "case",
    [
        "invalid",
        "unknown",
        "null",
        "extra",
        "duplicate",
        "missing",
        "type",
        "forged",
        "model_budget",
        "tool_budget",
        "stop",
        "loop",
        "blank",
    ],
)
def test_shared_handoff_finalizer_fails_closed(tmp_path, case):
    async def scenario():
        s, state, tools, request = await _prepare_handoff(tmp_path)
        doc = '{"decision":{"action":"summarize","arguments":{"task":"Edit"}}}'
        result = {
            "invalid": "not json",
            "unknown": doc.replace("summarize", "other"),
            "null": '{"decision":null}',
            "extra": doc.replace('"task"', '"x":null,"task"'),
            "duplicate": doc.replace('"task"', '"task":"discard","task"'),
            "missing": doc.replace('"task":"Edit"', ""),
            "type": doc.replace('"Edit"', "null"),
            "forged": doc.replace('"action"', '"producer":"x","action"'),
            "stop": '{"decision":{"action":"stop","arguments":{}}}',
            "blank": "  ",
        }.get(case, doc)
        force = tool_call("call_summarize", {"task": "Edit"}, call_id="unexpected")
        steps = [
            text_result("I choose a summary."),
            force if case == "loop" else text_result(result),
        ]
        if case == "tool_budget":

            async def read_artifact() -> dict:
                """Read a note."""
                return {"value": "note"}

            tools["read_artifact"] = read_artifact
            steps.insert(0, tool_call("read_artifact", {}, call_id="read"))
        model = scripted_model([*steps, force])
        runtime = await create_runtime(
            tmp_path,
            state,
            tools,
            model,
            session_mode=WorkerSessionMode.ISOLATED,
            max_model_calls=1 if case == "model_budget" else 4,
            max_tool_calls=1,
        )
        try:
            reply = await runtime.invoke(request)
            assert len(model.requests) == (
                len(steps) - int(case in {"model_budget", "tool_budget"})
            )
            if case == "stop":
                assert reply.failure is None
                assert s.doc("builder", "decision")["kind"] == "stop"
            else:
                assert reply.failure is not None, case
                assert s.client.write_calls == 0
        finally:
            await close(runtime)

    asyncio.run(scenario())


def test_shared_handoff_mixed_calls_reject_read_before_execution(tmp_path):
    async def scenario():
        s, state, tools, request = await _prepare_handoff(tmp_path)
        reads = []

        async def read_artifact() -> dict:
            """Read a note."""
            reads.append("ran")
            return {}

        tools["read_artifact"] = read_artifact
        mixed = tool_call("read_artifact", {}, call_id="sibling")
        mixed.content.parts.extend(tool_call("call_stop", {}, call_id="stop").content.parts)
        model = scripted_model(
            [mixed, tool_call("call_summarize", {"task": "Edit"}, call_id="fixed")]
        )
        runtime = await create_runtime(
            tmp_path, state, tools, model, session_mode=WorkerSessionMode.ISOLATED
        )
        try:
            reply = await runtime.invoke(request)
            assert reply.failure is None
            assert not reads and s.client.write_calls == 1 and len(model.requests) == 2
            assert s.doc("builder", "decision")["action"] == "summarize"
        finally:
            await close(runtime)

    asyncio.run(scenario())


@pytest.mark.parametrize("repair", [False, True])
def test_shared_handoff_uses_current_checkpoint_and_every_retained_result(tmp_path, repair):
    from test_worker_compaction import COMPACTOR_MODEL, compact_context

    from contractor_runtime.worker.factory import AdkWorkerRuntimeFactory

    requests = []

    async def read_artifact(key: str) -> dict:
        """Read a note."""
        return {"value": key}

    async def gateway(request):
        payload = json.loads(request.content)
        if payload["model"] == COMPACTOR_MODEL:
            return httpx.Response(200, json=chat({"content": '{"summary":"Saved earlier work"}'}))
        requests.append(payload)
        i = len(requests)
        if i <= 2:
            reply = chat(
                {
                    "content": None,
                    "tool_calls": [
                        {
                            "type": "function",
                            "id": f"id-{i}",
                            "function": {
                                "name": "read_artifact",
                                "arguments": json.dumps({"key": f"note-key-{i}"}),
                            },
                        }
                    ],
                },
                finish_reason="tool_calls",
            )
            if i == 2:
                reply["usage"].update(prompt_tokens=600, total_tokens=607)
            return httpx.Response(200, json=reply)
        if i == 3:
            return httpx.Response(200, json=chat({"content": "Now summarize the notes."}))
        if repair:
            text = _explanation("larger") if i == 4 else '{"focus":"topic"}'
            return httpx.Response(200, json=chat({"content": text}))
        return httpx.Response(
            200,
            json=chat(
                {"content": '{"decision":{"action":"summarize","arguments":{"task":"Edit"}}}'}
            ),
        )

    async def scenario():
        s, state, tools, request = await _prepare_handoff(tmp_path)
        tools["read_artifact"] = read_artifact
        async with httpx.AsyncClient(transport=httpx.MockTransport(gateway)) as http:
            runtime = await AdkWorkerRuntimeFactory(
                lambda build: gateway_model(http, model=build.model_policy.model)
            ).create(compact_context(tmp_path, state, tools))
            try:
                reply = await runtime.invoke(request)
                assert reply.failure is None, reply.failure
                assert len(requests) == 4 + int(repair)
                final = requests[-1]
                assert "response_format" in final and "tools" not in final
                text = json.dumps(final["messages"])
                for key in [
                    "Build a report",
                    "Context checkpoint 1",
                    "Saved earlier work",
                    "note-key-2",
                    "Now summarize the notes.",
                ]:
                    assert key in text
                if repair:
                    assert "larger" in text and "Maximum 5 characters" in text
                assert "note-key-1" not in text
                assert s.client.write_calls == 1
            finally:
                await close(runtime)

    asyncio.run(scenario())


@pytest.mark.parametrize("block", [2, 3])
def test_shared_handoff_cancellation_while_finalizing_never_publishes(tmp_path, block):
    async def scenario():
        s, state, tools, request = await _prepare_handoff(tmp_path)
        model = scripted_model(
            [
                text_result("Stop here."),
                text_result(_explanation("larger")),
                text_result('{"focus":"note"}'),
            ],
            block_call_number=block,
        )
        runtime = await create_runtime(
            tmp_path, state, tools, model, session_mode=WorkerSessionMode.ISOLATED
        )
        try:
            task = asyncio.create_task(runtime.invoke(request))
            await asyncio.wait_for(model.blocked.wait(), timeout=5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert len(model.requests) == block and not s.client.write_calls
        finally:
            model.release()
            await close(runtime)

    asyncio.run(scenario())


def _explanation(focus, audience="editor"):
    return json.dumps(
        {"decision": {"action": "explain", "arguments": {"audience": audience, "focus": focus}}}
    )


def test_shared_handoff_correction_narrows_schema_preserves_history_and_stops_at_success(tmp_path):
    payloads = []
    replies = [
        "Keep the editor's perspective.",
        _explanation("too long", "visitor"),
        '{"audience":"editor","focus":"longer"}',
        '{"focus":"123456"}',
        '{"focus":"price"}',
    ]

    async def gateway(request):
        payloads.append(json.loads(request.content))
        return httpx.Response(200, json=chat({"content": replies[len(payloads) - 1]}))

    async def scenario():
        s, state, tools, request = await _prepare_handoff(tmp_path)
        async with httpx.AsyncClient(transport=httpx.MockTransport(gateway)) as http:
            runtime = await create_runtime(
                tmp_path,
                state,
                tools,
                gateway_model(http),
                session_mode=WorkerSessionMode.ISOLATED,
                max_model_calls=7,
                max_tool_calls=1,
            )
            try:
                reply = await runtime.invoke(request)
                assert reply.failure is None, reply.failure
                assert len(payloads) == 5
                for i, payload in enumerate(payloads[2:], 1):
                    assert "tools" not in payload and "tool_choice" not in payload
                    assert payload["model"] == payloads[0]["model"]
                    fmt = payload["response_format"]["json_schema"]
                    assert fmt["strict"]
                    schema = fmt["schema"]
                    keys = ["audience", "focus"] if i == 1 else ["focus"]
                    assert sorted(schema["properties"]) == schema["required"] == keys
                    assert schema["additionalProperties"] is False
                    assert schema["properties"]["focus"]["anyOf"][0]["maxLength"] == 5
                    messages = payload["messages"]
                    assert [m["content"] for m in messages if m["role"] == "assistant"] == replies[
                        : i + 1
                    ]
                    assert f"attempt {i} of 3" in messages[-1]["content"]
                    assert "Maximum 5 characters" in messages[-1]["content"]
                    assert f"focus has {8 if i == 1 else 6} characters" in messages[-1]["content"]
                doc = s.doc("builder", "decision")
                assert doc["action"] == "explain"
                assert doc["arguments"] == {"audience": "editor", "focus": "price"}
                assert s.client.write_calls == 1
                metrics = state.metrics.build_report(report_id="r", duration_ms=1).metrics
                assert metrics.model_phases.finalization.model_calls == 4
                assert metrics.model_calls == 5 and metrics.tools["select_action"].calls == 1
            finally:
                await close(runtime)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("patches", "expected", "budget"),
    [
        (['{"focus":"price"}'], "ok", 6),
        (['{"focus":null}'], "omit", 6),
        (['{"focus":"too long"}'] * 3, "invalid", 7),
        (['{"focus":"too long"}'], "budget", 3),
        ([], "budget", 2),
        (['{"decision":null}'], "invalid", 6),
        (['{"action":"stop","focus":"x"}'], "invalid", 6),
        (['{"focus":"x","audience":"developer"}'], "invalid", 6),
        (['{"focus":"x","focus":"y"}'], "invalid", 6),
        (['{"focus":1}'], "invalid", 6),
        (["{}"], "invalid", 6),
        (["not json"], "invalid", 6),
    ],
)
def test_shared_handoff_correction_is_bounded_and_cannot_reopen_choice(
    tmp_path, patches, expected, budget
):
    async def scenario():
        s, state, tools, request = await _prepare_handoff(tmp_path)
        steps = ["Explain for editors.", _explanation("sixsix"), *patches]
        model = scripted_model([text_result(t) for t in [*steps, '{"focus":"extra"}']])
        runtime = await create_runtime(
            tmp_path,
            state,
            tools,
            model,
            session_mode=WorkerSessionMode.ISOLATED,
            max_model_calls=budget,
            max_tool_calls=1,
        )
        try:
            result = await runtime.invoke(request)
            assert len(model.requests) == len(steps)
            assert all(not q["toolNames"] for q in model.requests[1:])
            if expected in {"ok", "omit"}:
                assert result.failure is None
                assert s.client.write_calls == 1
                doc = s.doc("builder", "decision")
                assert doc["action"] == "explain"
                args = {"audience": "editor"}
                if expected == "ok":
                    args["focus"] = "price"
                assert doc["arguments"] == args
            else:
                assert result.failure is not None
                if expected == "invalid":
                    assert result.failure.code == "worker_result_invalid"
                assert s.client.write_calls == 0
        finally:
            await close(runtime)

    asyncio.run(scenario())


def test_shared_handoff_correction_after_write_admission_is_forbidden(tmp_path, monkeypatch):
    from contractor_runtime.core.input_errors import ToolInputError

    async def scenario():
        s, state, tools, request = await _prepare_handoff(tmp_path)
        write = s.client.write_artifact

        async def unconfirmed(*args, **kwargs):
            await write(*args, **kwargs)
            raise ToolInputError("publication rejected")

        monkeypatch.setattr(s.client, "write_artifact", unconfirmed)
        model = scripted_model(
            [
                text_result(t)
                for t in [
                    "Explain.",
                    _explanation("too long"),
                    '{"focus":"price"}',
                    '{"focus":"again"}',
                ]
            ]
        )
        runtime = await create_runtime(
            tmp_path,
            state,
            tools,
            model,
            session_mode=WorkerSessionMode.ISOLATED,
            max_model_calls=6,
        )
        try:
            result = await runtime.invoke(request)
            assert result.failure is not None
            assert len(model.requests) == 3 and s.client.write_calls == 1
        finally:
            await close(runtime)

    asyncio.run(scenario())


def test_shared_handoff_aggregate_bytes_are_rechecked_before_writing(tmp_path):
    async def scenario():
        s, state, tools, request = await _prepare_handoff(tmp_path)
        tools["select_action"]._menu.actions["explain"].max_argument_bytes = 24
        model = scripted_model(
            [
                text_result(t)
                for t in ["Explain.", _explanation("Цены"), '{"audience":"editor","focus":"cost"}']
            ]
        )
        runtime = await create_runtime(
            tmp_path,
            state,
            tools,
            model,
            session_mode=WorkerSessionMode.ISOLATED,
            max_model_calls=5,
            max_tool_calls=1,
        )
        try:
            result = await runtime.invoke(request)
            assert result.failure is None, result.failure
            assert len(model.requests) == 3 and s.client.write_calls == 1
            assert "at most 24 bytes" in model.requests[-1]["contentText"]
            assert s.doc("builder", "decision")["arguments"]["focus"] == "cost"
        finally:
            await close(runtime)

    asyncio.run(scenario())
