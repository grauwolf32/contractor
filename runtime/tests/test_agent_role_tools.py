"""Reproduce the role table with pytest -s. Never print a prompt or tool arguments."""

import asyncio
import json
from collections import Counter
from dataclasses import replace

from fakes.mcp import MCPFixture, remote_tool
from fakes.model import text_result, tool_call
from fakes.worker_state import WorkerState
from test_action_completion import _prepare_handoff
from test_adk_runtime import CapturingScriptedLlm, create_runtime, stage_request
from test_agent_skill_toolset import FakeSkillClient, build_context, resolved_value, skill_package
from test_inquiry_completion import close
from test_mcp_toolset import prepared_tools
from test_planner_loop import planner_input, planner_policy
from test_text_artifacts_toolset import MemoryArtifactClient, make_tools

from contractor_runtime.contracts.base import API_VERSION, WorkerSessionMode
from contractor_runtime.contracts.planner import PlannerOperationResult
from contractor_runtime.planner.loop import PlannerLoop
from contractor_runtime.worker.factory import AdkWorkerRuntimeFactory

READ = {"read_input", "read_artifact"}
SKILL = {"list_skills", "load_skill", "load_skill_resource"}


def report(role, model, expected, required):
    # Measure just the compact JSON tools array. Model-specific tokenization
    # and request headers are deliberately outside this comparison.
    tools = model.payloads[0]["tools"]
    encoded = json.dumps(tools, ensure_ascii=False, separators=(",", ":")).encode()
    functions = {t["function"]["name"]: t["function"] for t in tools}
    assert set(functions) == expected
    assert len(functions) == len(tools)
    counts = Counter(fn["description"] for fn in functions.values())
    assert all(counts)
    keys = {name: sorted(fn["parameters"].get("properties", {})) for name, fn in functions.items()}
    for name in READ & expected:
        desc = functions[name]["description"]
        assert name + "(" in desc and "name" in keys[name]
        assert ("namespace" in keys[name]) == (name == "read_artifact")
        assert "revision" not in keys[name]
    missing = required - functions.keys()
    print(
        json.dumps(
            {
                "role": role,
                "keys": keys,
                "missing": sorted(missing),
                "bytes": len(encoded),
                "duplicate_descriptions": len(tools) - len(counts),
            },
            sort_keys=True,
        )
    )
    return missing


def test_prepared_readers_and_worker(tmp_path):
    async def run(role, remote, server):
        state, client = WorkerState(), MemoryArtifactClient()
        ref = client.seed("inputs", "timetable", "text/plain", b"14 A\n16 B")
        directory = tmp_path / role
        tools = await make_tools(directory, client, state)
        broad = role == "worker"
        selected = {} if role == "missing" else {"read_artifact": tools["read_artifact"]}
        script = []
        expected = set()
        if selected:
            expected.update(READ)
            script.extend(
                [
                    ("read_input", {"name": "schedule", "limit": 1}),
                    ("read_input", {"name": "schedule", "offset": 2}),
                    ("read_artifact", {"namespace": "builder", "name": "memory.secret"}),
                ]
            )
        if broad:
            selected.update(remote)
            selected["write_text_artifact"] = tools["write_text_artifact"]
            expected.update({"docs-lookup", "write_text_artifact"})
            script.extend(
                [
                    ("docs-lookup", {"query": {"day": "Mon", "extra": "never-display"}}),
                    ("docs-lookup", {"query": {"day": "Mon"}}),
                ]
            )
        if role != "reader":
            expected.update(SKILL)
            script.extend(
                [
                    ("load_skill", {"skill_name": "demo"}),
                    (
                        "load_skill_resource",
                        {"skill_name": "demo", "file_path": "references/guide.md"},
                    ),
                ]
            )
        model = CapturingScriptedLlm(
            model="worker-model",
            responses=[
                *(
                    tool_call(name, args, call_id=f"step-{i}")
                    for i, (name, args) in enumerate(script)
                ),
                text_result("Done"),
            ],
        )
        if role == "reader":
            runtime = await create_runtime(directory, state, selected, model)
        else:
            skill, value = resolved_value(
                skill_package(
                    instructions="Use read_input for timetable and docs-lookup for exceptions.",
                    reference=b"Verify the day before using a room.",
                )
            )
            context = replace(build_context(directory, state, skill), tools=selected)
            factory = AdkWorkerRuntimeFactory(
                lambda _: model, lambda *_: FakeSkillClient({"demo": value})
            )
            runtime = await factory.create(context)
        try:
            result = await runtime.invoke(
                stage_request().model_copy(
                    update={"artifacts": {"schedule": ref}, "result_artifacts": {}}
                )
            )
            assert result.failure is None, result.failure
            missing = report(role, model, expected, {"read_input"})
            assert missing == ({"read_input"} if role == "missing" else set())
            replies = [
                json.loads(m["content"])
                for m in model.payloads[-1]["messages"]
                if m["role"] == "tool"
            ]
            assert len(replies) == len(script)
            if selected:
                assert replies[0]["nextOffset"] == 2 and replies[1]["nextOffset"] is None
                assert replies[0]["text"] + replies[1]["text"] == "14 A\n16 B"
                assert replies[2]["error"]["code"] == "artifact_access_denied"
            if role != "reader":
                assert "read_input" in str(replies[-2])
                assert "Verify the day" in str(replies[-1])
            if broad:
                error = replies[3]["error"]
                assert error["code"] == "invalid_arguments"
                assert 0 < len(error["message"]) <= 512 and "never-display" not in str(error)
                assert replies[4]["result"]["structuredContent"] == {"found": True}
                assert len(server.calls) == 1 and "never-display" not in str(server.calls)
            else:
                assert not server.calls
        finally:
            await close(runtime)

    async def scenario():
        lookup = remote_tool("docs-lookup")
        lookup["inputSchema"]["properties"]["query"] = {
            "type": "object",
            "properties": {"day": {"type": "string"}},
            "required": ["day"],
            "additionalProperties": False,
        }
        async with (
            MCPFixture(pages=[[lookup, remote_tool("docs-lookup-history")]]) as server,
            prepared_tools(server, ["docs-lookup"]) as tools,
        ):
            for role in ("reader", "missing", "worker"):
                await run(role, tools, server)

    asyncio.run(scenario())


def test_shared_selector_and_planner_have_their_own_menus(tmp_path):
    class Host:
        async def execute(self, name, arguments):
            return PlannerOperationResult(
                apiVersion=API_VERSION,
                result={"accepted": True},
                stop=name == "finish",
                escalate=name == "finish",
            )

    async def scenario():
        model = CapturingScriptedLlm(
            model=planner_policy().model,
            responses=[
                tool_call("finish", {}, call_id="finish"),
            ],
        )
        await PlannerLoop(model, Host(), planner_policy()).run(planner_input(), "Finish")
        assert not report("planner", model, {"finish"}, {"finish"})
        session, state, tools, request = await _prepare_handoff(tmp_path)
        model = CapturingScriptedLlm(
            model="worker-model",
            responses=[
                tool_call("call_stop", {}, call_id="stop"),
            ],
        )
        runtime = await create_runtime(
            tmp_path, state, tools, model, session_mode=WorkerSessionMode.ISOLATED
        )
        try:
            reply = await runtime.invoke(request)
            assert reply.failure is None and session.client.write_calls == 1
            assert not report(
                "selector",
                model,
                {"call_stop", "call_explain", "call_summarize", "call_verbatim"},
                {"call_stop"},
            )
        finally:
            await close(runtime)

    asyncio.run(scenario())
