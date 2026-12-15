import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fakes.model import text_result, tool_call
from fakes.worker_state import WorkerState
from google.genai import types
from test_adk_runtime import FeedbackModel, create_runtime, stage_request
from test_text_artifacts_toolset import MemoryArtifactClient, runtime_settings

from contractor_runtime.contracts.artifacts import ArtifactRef
from contractor_runtime.core.input_errors import ToolInputError
from contractor_runtime.llm.request import _tools
from contractor_runtime.toolsets.text_artifacts.tools import TextArtifactsToolsetFactory
from contractor_runtime.worker.function_tools import ContractorFunctionTool
from contractor_runtime.workspace import AllocationWorkspace

FIXTURE = Path(__file__).resolve().parents[2] / "api/testdata/research-forecast"


async def session(tmp_path, *, assigned=True, native=False, conditional=False):
    fixture = FIXTURE.parent / "research-table" if conditional else FIXTURE
    client = MemoryArtifactClient()
    state = WorkerState()
    ref = client.seed(
        "registry", "snapshot", "application/json", (fixture / "registry.json").read_bytes()
    )
    if assigned:
        state.resources.selected_versions.assign([ref])
        state.resources.invocation_artifacts = {"registry": ref}
        if conditional:
            vocab = client.seed(
                "inputs",
                "vocabulary",
                "application/json",
                (fixture / "vocabulary.json").read_bytes(),
            )
            state.resources.selected_versions.assign([ref, vocab])
            state.resources.invocation_artifacts = {"registry": ref, "vocabulary": vocab}
    # Never consult the current head of the binding.
    client.seed("registry", "snapshot", "application/json", b"{}")
    created = await TextArtifactsToolsetFactory(lambda *_: client).create_selected(
        selected=[
            "next_hypothesis",
            "record_expectations" if conditional else "record_rule",
            "leave_open",
        ],
        allocation_id="allocation-1",
        run_id="run-1",
        namespace="interpreter",
        runtime_settings=runtime_settings(),
        workspace=AllocationWorkspace(root=tmp_path, path=tmp_path),
        resources=state.resources,
    )
    if native:
        return state, created, client, ref
    return {
        k: ContractorFunctionTool(t, logical_invocation_id=lambda _: "one")
        for k, t in created.items()
    }, client


def test_shared_native_tool_arguments_and_forecast_contract(tmp_path):
    async def scenario():
        tools, client = await session(tmp_path)
        declarations = [t._get_declaration() for t in tools.values()]
        schemas = {
            item["function"]["name"]: item["function"]["parameters"]
            for item in _tools([types.Tool(function_declarations=declarations)])
        }
        schema = schemas["record_rule"]
        assert set(schema["properties"]) == {"key", "terms", "mode"}
        assert schema["properties"]["terms"]["type"] == "array"
        assert set(schema["$defs"]["Term"]["properties"]) == {"field", "op", "value"}
        assert schema["$defs"]["Term"]["additionalProperties"] is False

        async def call(name, **args):
            return await tools[name].run_async(args=args, tool_context=object())

        card = await call("next_hypothesis")
        assert card["key"] == "H1" and set(card) == {
            "fields",
            "key",
            "statement",
            "scope",
            "remaining",
        }
        assert await call("next_hypothesis") == card
        with pytest.raises(ToolInputError):
            await call("record_rule", key="H1", terms=[], predictions=[1])
        with pytest.raises(ToolInputError):
            await call("leave_open", key="H2", reason="wrong")
        args = {"key": "H1", "reason": "Missing threshold"}
        second = await call("leave_open", **args)
        assert second["key"] == "H2" and second == await call("leave_open", **args)
        with pytest.raises(ToolInputError):
            await call("leave_open", key="H1", reason="changed")
        with pytest.raises(ToolInputError):
            await call("record_rule", key="H2", terms=[{"field": "price", "op": "gt", "value": 10}])
        assert await call("next_hypothesis") == second
        expected = json.loads((FIXTURE / "rules.json").read_bytes())
        for row in expected["rules"][1:]:
            assert client.write_calls == 0
            result = await call("record_rule", key=row["key"], terms=row["terms"])
        assert result == {"done": True, "translated": 3, "open": 1}
        assert await call("record_rule", key="H4", terms=expected["rules"][-1]["terms"]) == result
        assert client.write_calls == 1 and client.read_calls == 1
        assert json.loads(client.bindings["interpreter", "rules"].data) == expected

    asyncio.run(scenario())


def test_shared_unassigned_snapshot_and_all_open(tmp_path):
    async def scenario():
        missing, client = await session(tmp_path, assigned=False)
        with pytest.raises(ToolInputError):
            await missing["next_hypothesis"].run_async(args={}, tool_context=object())
        assert not client.read_calls
        tools, client = await session(tmp_path)
        await tools["next_hypothesis"].run_async(args={}, tool_context=object())
        for i in range(1, 5):
            result = await tools["leave_open"].run_async(
                args={"key": f"H{i}", "reason": "unclear"}, tool_context=object()
            )
        assert result == {"done": True, "translated": 0, "open": 4}
        assert client.write_calls == 1

    asyncio.run(scenario())


def test_shared_research_worker_recovers_one_field(tmp_path):
    async def scenario():
        state, tools, client, ref = await session(tmp_path, native=True)
        args = json.loads((FIXTURE / "rules.json").read_bytes())["rules"]
        model = FeedbackModel(
            model="worker-model",
            responses=[
                tool_call("next_hypothesis", {}, call_id="read"),
                tool_call(
                    "leave_open", {"key": "H1", "reason": "Missing threshold"}, call_id="open"
                ),
                tool_call(
                    "record_rule",
                    {"key": "H2", "terms": [{"field": "price", "op": "gt", "value": 10}]},
                    call_id="mistake",
                ),
                *(
                    tool_call(
                        "record_rule", {"key": r["key"], "terms": r["terms"]}, call_id=r["key"]
                    )
                    for r in args[1:]
                ),
                text_result("Done"),
            ],
        )
        runtime = await create_runtime(tmp_path, state, tools, model, max_model_calls=8)
        try:
            request = stage_request().model_copy(
                update={
                    "artifacts": {"registry": ref},
                    "result_artifacts": {
                        "rules": ArtifactRef(namespace="interpreter", name="rules")
                    },
                }
            )
            result = await runtime.invoke(request)
            assert result.failure is None, (result.failure, model.tool_responses)
            assert model.tool_responses[3][-1]["error"]["code"] == "tool_input_invalid"
            assert any(x.get("done") is True for batch in model.tool_responses for x in batch), (
                model.tool_responses
            )
            assert client.write_calls == 1
            assert json.loads(client.bindings["interpreter", "rules"].data)["rules"] == args
        finally:
            await runtime.finalize(datetime.now(UTC) + timedelta(seconds=2))

    asyncio.run(scenario())


def test_shared_research_draft_stays_with_its_invocation(tmp_path):
    async def scenario():
        state, tools, client, ref = await session(tmp_path, native=True)
        assert (await tools["next_hypothesis"]())["key"] == "H1"
        assert (await tools["leave_open"]("H1", "unknown"))["key"] == "H2"
        state.resources.invocation_artifacts = {"registry": ref.model_copy()}
        with pytest.raises(ToolInputError):
            await tools["leave_open"]("H2", "stale")
        assert (await tools["next_hypothesis"]())["key"] == "H1"
        assert client.write_calls == 0

    asyncio.run(scenario())


def test_shared_research_table_expectations(tmp_path):
    async def scenario():
        tools, client = await session(tmp_path, conditional=True)
        declarations = [t._get_declaration() for t in tools.values()]
        schemas = {
            item["function"]["name"]: item["function"]["parameters"]
            for item in _tools([types.Tool(function_declarations=declarations)])
        }
        schema = schemas["record_expectations"]
        assert set(schema["properties"]) == {"key", "cases", "applies_if"}
        assert set(schema["$defs"]["Condition"]["properties"]) == {"field", "op", "value"}
        assert set(schema["$defs"]["Consequence"]["properties"]) == {"when", "expect"}

        async def call(name, **args):
            return await tools[name].run_async(args=args, tool_context=object())

        expected = json.loads((FIXTURE.parent / "research-table/rules.json").read_bytes())
        card = await call("next_hypothesis")
        assert set(card) == {
            "types",
            "goal",
            "outcomes",
            "fields",
            "key",
            "statement",
            "scope",
            "remaining",
        }
        assert card["types"] == {"zone": "string", "urgent": "boolean"}
        await call("leave_open", key="H1", reason=expected["rules"][0]["reason"])
        for x in [0, "true", None]:
            with pytest.raises(ToolInputError):
                await call(
                    "record_expectations",
                    key="H2",
                    cases=[
                        {"when": [{"field": "urgent", "op": "eq", "value": x}], "expect": "air"}
                    ],
                )
        with pytest.raises(ToolInputError):
            await call("record_expectations", key="H2", cases=[{"when": [], "expect": "truck"}])
        for r in expected["rules"][1:]:
            assert client.write_calls == 0
            args = {"key": r["key"], "cases": r["cases"], "applies_if": r["appliesIf"]}
            result = await call("record_expectations", **args)
            assert result == await call("record_expectations", **args)
        assert result == {"done": True, "translated": 3, "open": 1}
        assert client.write_calls == 1 and client.read_calls == 2
        assert json.loads(client.bindings["interpreter", "rules"].data) == expected

    asyncio.run(scenario())


@pytest.mark.parametrize("conditional", [False, True], ids=["rules", "expectations"])
def test_shared_leave_open_declares_and_enforces_reason_limit(tmp_path, conditional):
    async def scenario():
        tools, client = await session(tmp_path, conditional=conditional)
        declaration = tools["leave_open"]._get_declaration()
        (rendered,) = _tools([types.Tool(function_declarations=[declaration])])
        description = rendered["function"]["description"]
        assert "nonblank" in description and "1-160 Unicode characters" in description
        assert set(rendered["function"]["parameters"]["properties"]) == {"key", "reason"}

        async def call(name, **args):
            return await tools[name].run_async(args=args, tool_context=object())

        first = await call("next_hypothesis")
        assert first["key"] == "H1"
        reason = "\U0001f7e2" * 160
        for invalid in ("", " \t\n", reason + "x", "\ud800", "\udfff"):
            with pytest.raises(ToolInputError, match=r"nonblank.*1-160 Unicode characters"):
                await call("leave_open", key="H1", reason=invalid)
            assert await call("next_hypothesis") == first
            assert client.write_calls == 0

        second = await call("leave_open", key="H1", reason=reason)
        assert second["key"] == "H2"
        assert await call("leave_open", key="H1", reason=reason) == second
        assert client.write_calls == 0
        for index in range(2, first["remaining"] + 1):
            result = await call("leave_open", key=f"H{index}", reason="?")
        assert result == {"done": True, "translated": 0, "open": first["remaining"]}
        assert client.write_calls == 1
        rows = json.loads(client.bindings["interpreter", "rules"].data)["rules"]
        assert [row["reason"] for row in rows] == [reason] + ["?"] * (first["remaining"] - 1)

    asyncio.run(scenario())
