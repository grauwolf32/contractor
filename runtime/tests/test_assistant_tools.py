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
            assert len(tools) == 11
            for key in sorted(ProjectAssistantFactory.exported_tools):
                fn = ContractorFunctionTool(tools[key], logical_invocation_id=lambda _: "test-call")
                declaration = fn._get_declaration()
                assert declaration.name == key and declaration.description
                with pytest.raises(ToolInputError):
                    await fn.run_async(args={"projectId": "foreign"}, tool_context=None)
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
            assert len(service.queries) == 8
            assert len(resources.assistant_trace.calls) == 8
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
