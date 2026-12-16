"""Model declarations, private transport and allocation-local review totals."""

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from test_allocation_rpc import serve
from test_grpc_interop import pki as pki
from test_grpc_interop import runtime_context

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
from contractor_runtime.factories import built_in_factories
from contractor_runtime.toolsets.common.resources import ToolResources
from contractor_runtime.toolsets.review_summaries.tools import (
    ReviewSummaryFactory,
    SummaryUnavailable,
)
from contractor_runtime.worker.function_tools import ContractorFunctionTool


def example():
    path = Path(__file__).parents[2] / "api/testdata/v1alpha1/grpc-allocation-cases.json"
    cases = json.loads(path.read_bytes())["valid"]
    return next(row["value"] for row in cases if row["type"] == "ReviewSummaryResponse")


async def build_tools(transport, selected=None):
    factory = ReviewSummaryFactory(lambda key, _: ArtifactClient(key, transport))
    resources = ToolResources()
    tools = await factory.create_selected(
        selected=selected or sorted(factory.exported_tools),
        allocation_id="chat-allocation",
        runtime_settings=None,
        resources=resources,
    )
    return tools, resources.metrics


def test_shared_summary_tools_make_one_scoped_native_call_through_adk(pki, tmp_path):
    class Service(rpc.AllocationServicer):
        calls = 0

        async def ReadReviewSummary(self, request, context):
            self.calls += 1
            assert not request.ListFields()
            metadata = dict(context.invocation_metadata())
            assert metadata["x-contractor-allocation-id"] == "chat-allocation"
            return codec.encode(example(), pb.ReviewSummaryResponse())

    async def scenario():
        service = Service()
        server, origin = await serve(pki, service)
        pool = RPCConnections(runtime_context(pki))
        bulk = RPCConnections(runtime_context(pki), bulk=True)
        try:
            transport = MTLSArtifactTransport(origin, pool, bulk, 5, "runtime-1")
            tools, metrics = await build_tools(transport)
            assert service.calls == 0
            assert set(tools) == set(
                built_in_factories(tmp_path).toolsets["review-summaries@1"].exported_tools
            )
            wrapped = {}
            for name, tool in tools.items():
                fn = ContractorFunctionTool(tool, logical_invocation_id=lambda _: "test-call")
                declaration = fn._get_declaration()
                assert declaration.name == name and declaration.description
                with pytest.raises(ToolInputError):
                    await fn.run_async(args={"projectId": "other"}, tool_context=None)
                wrapped[name] = fn
            assert service.calls == 0
            facts, findings, hypotheses = await asyncio.gather(
                *(wrapped[key].run_async(args={}, tool_context=None) for key in sorted(wrapped))
            )
            expected = example()
            for result, keys in (
                (facts, {"facts"}),
                (findings, {"findings", "severity"}),
                (hypotheses, {"hypotheses"}),
            ):
                assert result == {k: expected[k] for k in keys | {"scope", "asOf"}}
            facts["facts"]["total"] = 0
            assert (await tools["get_facts_summary"]())["facts"]["total"] == 2
            assert service.calls == 1 and len(metrics.tool_calls) == 4
            for tool in tools.values():
                await tool.close()
            with pytest.raises(SummaryUnavailable):
                await tools["get_facts_summary"]()
        finally:
            await pool.aclose()
            await bulk.aclose()
            await server.stop(0)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "damage", ["rpc", "total", "negative", "missing", "extra", "type", "scope"]
)
def test_shared_failed_summary_never_returns_zero_or_replays(damage):
    async def scenario():
        transport = AsyncMock()
        value = example()
        if damage == "rpc":
            transport.read_review_summary.side_effect = ArtifactTransportError("private detail")
        elif damage == "total":
            value["severity"]["high"] += 1
        elif damage == "negative":
            value["hypotheses"]["total"] = -1
        elif damage == "missing":
            del value["facts"]
        elif damage == "extra":
            value["facts"]["title"] = "private detail"
        elif damage == "type":
            value["findings"]["needsReview"] = True
        else:
            value["scope"] = "unrecognized"
        transport.read_review_summary.return_value = value
        tools, _ = await build_tools(transport)
        for tool in tools.values():
            with pytest.raises(SummaryUnavailable) as error:
                await tool()
            assert "private detail" not in str(error.value)
        transport.read_review_summary.assert_awaited_once()

    asyncio.run(scenario())


def test_shared_allocation_boundary_and_cancellation():
    async def scenario():
        transport = AsyncMock()
        transport.read_review_summary.side_effect = asyncio.CancelledError
        tools, _ = await build_tools(transport)
        with pytest.raises(asyncio.CancelledError):
            await tools["get_facts_summary"]()
        transport.read_review_summary.side_effect = None
        blank = {k: 0 for k in example()["facts"]}
        transport.read_review_summary.return_value = {
            "scope": "allProjects",
            "asOf": example()["asOf"],
            "facts": blank,
        }
        next_tools, _ = await build_tools(transport, ["get_facts_summary"])
        assert set(next_tools) == {"get_facts_summary"}
        assert (await next_tools["get_facts_summary"]())["facts"] == blank
        assert transport.read_review_summary.await_count == 2

    asyncio.run(scenario())
