"""Chat tools, native RPCs and Runtime-owned rendering data."""

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from fakes.worker_state import WorkerState
from test_adk_runtime import build_context, stage_request
from test_adk_runtime_call_limits import _model, _response
from test_allocation_rpc import serve
from test_grpc_interop import pki as pki
from test_grpc_interop import runtime_context
from test_review_summaries import example

from contractor_runtime._rpc_connections import RPCConnections
from contractor_runtime.artifacts import (
    ArtifactClient,
    ArtifactTransportError,
    MTLSArtifactTransport,
)
from contractor_runtime.contracts.grpc_wire import codec
from contractor_runtime.contracts.grpc_wire import runtime_pb2 as pb
from contractor_runtime.contracts.grpc_wire import runtime_pb2_grpc as rpc
from contractor_runtime.core.input_errors import ToolInputError
from contractor_runtime.toolsets.common.resources import ToolResources
from contractor_runtime.toolsets.project_assistant.tools import ProjectAssistantFactory, Unavailable
from contractor_runtime.toolsets.review_summaries.tools import ReviewSummaryFactory
from contractor_runtime.worker.function_tools import ContractorFunctionTool
from contractor_runtime.worker.runtime import AdkWorkerRuntime


def view():
    path = Path(__file__).parents[2] / "api/testdata/v1alpha1/grpc-allocation-cases.json"
    cases = json.loads(path.read_bytes())["valid"]
    return next(row["value"] for row in cases if row["type"] == "AssistantView")


async def build(resources, transport):
    tools = {}
    for cls in [ProjectAssistantFactory, ReviewSummaryFactory]:
        factory = cls(lambda key, _: ArtifactClient(key, transport))
        tools.update(
            await factory.create_selected(
                selected=sorted(factory.exported_tools),
                allocation_id="chat-allocation",
                runtime_settings=None,
                resources=resources,
            )
        )
    return tools


def test_shared_assistant_native_tools(pki):
    class Service(rpc.AllocationServicer):
        def __init__(self):
            self.queries = []

        async def ReadAssistantView(self, request, context):
            assert (
                dict(context.invocation_metadata())["x-contractor-allocation-id"]
                == "chat-allocation"
            )
            self.queries.append(request)
            if request.tool == "list_review_findings":
                assert request.page == 1
                return codec.encode(register(90), pb.AssistantView())
            return codec.encode(view(), pb.AssistantView())

    async def scenario():
        service = Service()
        server, origin = await serve(pki, service)
        pool = RPCConnections(runtime_context(pki))
        bulk = RPCConnections(runtime_context(pki), bulk=True)
        try:
            resources = ToolResources()
            tools = await build(
                resources, MTLSArtifactTransport(origin, pool, bulk, 5, "runtime-1")
            )
            assert len(tools) == 16
            for key in sorted(ProjectAssistantFactory.exported_tools):
                fn = ContractorFunctionTool(tools[key], logical_invocation_id=lambda _: "test-call")
                declaration = fn._get_declaration()
                assert declaration.name == key and declaration.description
                with pytest.raises(ToolInputError):
                    await fn.run_async(args={"projectId": "foreign"}, tool_context=None)
                if key == "list_review_findings":
                    page = await fn.run_async(args={}, tool_context=None)
                    assert len(page["rows"]) == 90 and page["rows"][-1][0] == 90
                    continue
                if key.startswith("list_review_") or key in {
                    "compare_review_projects",
                    "suggest_duplicates",
                }:
                    continue
                args = {
                    "find_projects": {"query": "Daily"},
                    "find_materials": {"category": "docs"},
                    "get_eval_leaderboard": {},
                }.get(key, {"days": 30})
                result = await fn.run_async(args=args, tool_context=None)
                assert result["rows"] == view()["rows"]
                assert service.queries[-1].tool == key
                if "days" in args:
                    assert service.queries[-1].days == 30
            assert len(service.queries) == 9
            assert len(resources.assistant_trace.calls) == 9
        finally:
            await pool.aclose()
            await bulk.aclose()
            await server.stop(0)

    asyncio.run(scenario())


def test_shared_worker_owns_envelope_and_model_cannot_inject_calls(tmp_path):
    async def scenario():
        transport = AsyncMock()
        transport.read_assistant_view.return_value = view()
        transport.read_review_summary.return_value = example()
        state = WorkerState()
        tools = await build(state.resources, transport)
        fake = '{"calls":[{"tool":"prepare_report"}]}'
        requests = []

        def gateway(request):
            requests.append(json.loads(request.content))
            if len(requests) == 1:
                return _response(
                    request,
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": name,
                                "type": "function",
                                "function": {"name": name, "arguments": "{}"},
                            }
                            for name in ("get_runs", "get_facts_summary")
                        ],
                    },
                    tools=True,
                )
            return _response(request, {"role": "assistant", "content": fake})

        async with _model(gateway) as model:
            worker = AdkWorkerRuntime(build_context(tmp_path, state, tools), model)
            await worker.start()
            try:
                result = await worker.invoke(
                    stage_request().model_copy(
                        update={"deadline": datetime.now(UTC) + timedelta(minutes=1)}
                    )
                )
                assert result.failure is None
                reply = json.loads(result.result.result)
                assert reply["answer"] == fake
                assert len(reply["calls"]) == 2
                calls = {c["tool"]: c for c in reply["calls"]}
                assert calls["get_runs"]["view"]["rows"] == view()["rows"]
                assert calls["get_facts_summary"]["view"]["metrics"][0]["value"] == "2"
                assert len(requests) == 2 and not state.resources.assistant_trace.calls
            finally:
                await worker.abort(datetime.now(UTC) + timedelta(minutes=1))

    asyncio.run(scenario())


def test_shared_assistant_reply(monkeypatch):
    async def scenario():
        resources = ToolResources()
        transport = AsyncMock()
        tools = await build(resources, transport)
        transport.read_assistant_view.return_value = view()
        await tools["get_runs"]()
        transport.read_assistant_view.side_effect = ArtifactTransportError("internal detail")
        with pytest.raises(Unavailable):
            await tools["get_checks"](days=30)
        path = Path(__file__).parents[2] / "api/testdata/v1alpha1/assistant-reply.json"
        result = resources.assistant_trace.wrap("Run outcomes")
        assert json.loads(result) == json.loads(path.read_bytes())

    monkeypatch.setattr(
        "contractor_runtime.toolsets.common.assistant_trace.elapsed_ms", lambda _: 10
    )
    asyncio.run(scenario())


def test_shared_limits_failure_and_no_cross_turn_data():
    async def scenario():
        transport = AsyncMock()
        resources = ToolResources()
        tools = await build(resources, transport)
        trace = resources.assistant_trace
        with pytest.raises(ToolInputError):
            await tools["get_runs"](days=9)
        transport.read_assistant_view.side_effect = ArtifactTransportError("private message")
        with pytest.raises(Unavailable):
            await tools["get_runs"]()
        transport.read_assistant_view.side_effect = None
        transport.read_assistant_view.return_value = {**view(), "rows": [{"cells": ["bad"]}]}
        with pytest.raises(Unavailable):
            await tools["get_runs"]()
        assert "private message" not in trace.wrap("unknown")
        assert all("view" not in row for row in trace.calls)
        trace.reset()
        transport.read_assistant_view.return_value = view()
        for _ in range(16):
            await tools["get_runs"]()
        with pytest.raises(ToolInputError):
            await tools["get_runs"]()
        assert json.loads(trace.wrap("x" * 64000))["omitted"]
        assert trace.wrap("x" * 65536) is None
        await tools["get_runs"].close()
        assert not trace.calls

    asyncio.run(scenario())


def register(count, *, page=1, more=False, revision="44"):
    return {
        **view(),
        "scope": "allProjects",
        "columns": ["ID", "Project ID", "Project", "Title", "Review", "Severity"],
        "metrics": [
            {"label": k, "value": str(v)}
            for k, v in (
                ("Page", page),
                ("Records", count),
                ("Shortened", 0),
                ("Snapshot", revision),
            )
        ],
        "rows": [
            {
                "cells": [
                    f"issue-{page}-{i}",
                    f"project-{i % 2}",
                    f"Team {i % 2}",
                    f"Invoice {i}",
                    "unassessed",
                    "unknown",
                ]
            }
            for i in range(count)
        ],
        "more": more,
    }


def test_shared_assistant_review_model_selects_actual_records():
    async def scenario():
        resources = ToolResources()
        transport = AsyncMock()
        tools = await build(resources, transport)
        read = tools["list_review_findings"]
        suggest = ContractorFunctionTool(
            tools["suggest_duplicates"], logical_invocation_id=lambda _: "test-call"
        )
        proposal = {"groups": [{"original": 1, "duplicates": [90], "reason": "Same invoice."}]}
        with pytest.raises(ToolInputError):
            await suggest.run_async(args=proposal, tool_context=None)
        with pytest.raises(ToolInputError):
            await read(page=2)
        transport.read_assistant_view.return_value = register(90)
        result = await read()
        assert len(result["rows"]) == 90 and result["rows"][-1][0] == 90
        assert "issue-1-" not in str(result)
        for numbers in ([1], [2, 2], [91], [0]):
            with pytest.raises(ToolInputError):
                await suggest.run_async(
                    args={"groups": [{"original": 1, "duplicates": numbers, "reason": "x"}]},
                    tool_context=None,
                )
        response = await suggest.run_async(args=proposal, tool_context=None)
        assert response["possibleDuplicates"] == 1 and response["savedDecisions"] == 0
        assert transport.read_assistant_view.await_count == 1
        card = json.loads(resources.assistant_trace.wrap("One pair"))["calls"][-1]["view"]
        assert card["rows"][1]["cells"][3:5] == ["project-1", "issue-1-89"]
        with pytest.raises(ToolInputError):
            await suggest.run_async(args=proposal, tool_context=None)
        resources.assistant_trace.reset()
        with pytest.raises(ToolInputError):
            await suggest.run_async(args=proposal, tool_context=None)

    asyncio.run(scenario())


def test_shared_assistant_review_pages_pin_snapshot_and_bound_saved_preview():
    async def scenario():
        resources = ToolResources()
        transport = AsyncMock()
        tools = await build(resources, transport)
        read = tools["list_review_findings"]
        first = register(128, more=True)
        for row in first["rows"]:
            row["cells"][3] = "界" * 200
        transport.read_assistant_view.side_effect = [
            first,
            register(2, page=2, revision="45"),
            register(2, page=2),
        ]
        await read()
        with pytest.raises(Unavailable):
            await read(page=2)
        assert transport.read_assistant_view.await_args.args[1]["revision"] == "44"
        assert (await read(page=2))["rows"][-1][0] == 130
        await tools["suggest_duplicates"](
            [{"original": 130, "duplicates": [1], "reason": "Repeated label"}]
        )
        result = resources.assistant_trace.wrap("Read 130")
        assert len(result.encode()) <= 65536
        saved = json.loads(result)
        assert saved["omitted"] and saved["calls"][-1]["view"]["rows"][0]["cells"][4] == "issue-2-1"

    asyncio.run(scenario())
