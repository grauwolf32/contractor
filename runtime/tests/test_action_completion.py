"""One accepted selection, with no trailing Gateway call even with spare budget."""

import asyncio
from pathlib import Path

import pytest
from fakes.model import scripted_model, text_result, tool_call
from fakes.worker_state import WorkerState
from test_adk_runtime import create_runtime, stage_request
from test_inquiry import Session
from test_inquiry_completion import close
from test_text_artifacts_toolset import runtime_settings

from contractor_runtime.contracts.actions import ActionMenu
from contractor_runtime.contracts.artifacts import ArtifactRef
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
