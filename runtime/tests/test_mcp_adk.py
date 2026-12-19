from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from fakes.mcp import MCPFixture, remote_tool
from fakes.worker_state import WorkerState
from test_adk_runtime import create_runtime, stage_request
from test_mcp_session import SECRET
from test_mcp_toolset import prepared_tools

from contractor_runtime.llm.client import new_gateway_client
from contractor_runtime.llm.openai import OpenAICompatibleGatewayLlm


@pytest.mark.parametrize("case", ["success", "business", "lost", "arguments", "budget"])
def test_real_adk_mixed_functions_use_normal_callbacks_and_exact_usage(tmp_path, case):
    async def scenario():
        async with (
            MCPFixture(pages=[[remote_tool("docs-lookup"), remote_tool("excluded")]]) as server,
            prepared_tools(server, ["docs-lookup"]) as tools,
        ):
            if case == "business":
                server.result["isError"] = True
            if case == "lost":
                server.drop_call = True
            native = []

            async def local_lookup(query: str) -> dict:
                """Look up a local fixture value."""
                native.append(query)
                return {"source": "native"}

            requests = []

            async def gateway(request):
                payload = json.loads(request.content)
                requests.append(payload)
                assert SECRET not in request.content.decode()
                assert SECRET not in str(request.headers)
                if len(requests) == 1:
                    assert not server.calls
                    declarations = {x["function"]["name"]: x["function"] for x in payload["tools"]}
                    assert set(declarations) == {"local_lookup", "docs-lookup"}
                    assert (
                        declarations["docs-lookup"]["parameters"]
                        == server.pages[0][0]["inputSchema"]
                    )
                    message = {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "native-call",
                                "type": "function",
                                "function": {
                                    "name": "local_lookup",
                                    "arguments": '{"query":"local"}',
                                },
                            },
                            {
                                "id": "mcp-call",
                                "type": "function",
                                "function": {
                                    "name": "docs-lookup",
                                    "arguments": json.dumps(
                                        {"query": 1 if case == "arguments" else "lookup"}
                                    ),
                                },
                            },
                        ],
                    }
                    finish = "tool_calls"
                else:
                    assert len(requests) == 2
                    replies = {
                        x["tool_call_id"]: json.loads(x["content"])
                        for x in payload["messages"]
                        if x["role"] == "tool"
                    }
                    assert replies["native-call"]["source"] == "native"
                    remote = replies["mcp-call"]
                    if case == "success":
                        assert remote["result"]["structuredContent"] == {"found": True}
                    else:
                        assert (
                            remote["error"]["code"]
                            == {
                                "business": "mcp_business_error",
                                "lost": "outcome_unknown",
                                "arguments": "invalid_arguments",
                            }[case]
                        )
                    message = {"role": "assistant", "content": "Completed both lookups"}
                    finish = "stop"
                total = 8 if len(requests) == 1 else 15
                return httpx.Response(
                    200,
                    json={
                        "model": "worker-model",
                        "choices": [{"finish_reason": finish, "message": message}],
                        "usage": {
                            "prompt_tokens": total - 3,
                            "completion_tokens": 3,
                            "total_tokens": total,
                        },
                    },
                )

            async with httpx.AsyncClient(transport=httpx.MockTransport(gateway)) as client:
                model = OpenAICompatibleGatewayLlm(
                    model="worker-model",
                    client_handle=new_gateway_client(
                        base_url="https://gateway.example/v1",
                        api_key="model-only-key",
                        timeout_seconds=10,
                        http_client=client,
                    ),
                )
                state = WorkerState()
                worker = await create_runtime(
                    tmp_path,
                    state,
                    {"local_lookup": local_lookup, **tools},
                    model,
                    max_tool_calls=1 if case == "budget" else 2,
                )
                try:
                    result = await worker.invoke(stage_request())
                    budget = state.metrics.build_report(
                        report_id="mcp-worker", duration_ms=1
                    ).metrics.worker_budget
                    assert native == ["local"]
                    assert len(server.calls) == (0 if case in {"arguments", "budget"} else 1)
                    if case == "budget":
                        assert result.failure.code == "worker_budget_exhausted"
                        assert budget.observed_tool_calls == 1 and budget.observed_total_tokens == 8
                    else:
                        assert (
                            result.failure is None
                            and result.result.result == "Completed both lookups"
                        )
                        assert (
                            budget.observed_tool_calls == 2
                            and budget.observed_model_calls == 2
                            and budget.observed_total_tokens == 23
                        )
                        observed = result.result.observations.tools["docs_lookup"]
                        assert observed.calls == 1 and observed.failures == (
                            0 if case == "success" else 1
                        )
                finally:
                    await worker.abort(datetime.now(UTC) + timedelta(seconds=2))
                    await model.close()

    asyncio.run(scenario())


def test_terminal_summary_has_no_mcp_tools_or_extra_remote_dispatch(tmp_path):
    from fakes.model import json_result, scripted_model, tool_call
    from fakes.worker_state import WorkerState

    async def scenario():
        async with MCPFixture() as server, prepared_tools(server) as tools:
            main = scripted_model([tool_call("search", {"query": "one"}, call_id="main-mcp")])
            summary = scripted_model(
                [json_result({"subtaskId": "0", "result": "Summary"})], model="worker-summary-model"
            )
            worker = await create_runtime(
                tmp_path, WorkerState(), tools, main, summary_model=summary, max_tool_calls=1
            )
            try:
                outcome = await worker.invoke(stage_request())
                assert outcome.failure is None and outcome.result.result == "Summary"
                assert len(server.calls) == 1
                assert len(summary.requests) == 1 and summary.requests[0]["toolNames"] == []
            finally:
                await worker.abort(datetime.now(UTC) + timedelta(seconds=2))

    asyncio.run(scenario())


def test_compaction_remains_tool_free_and_reuses_the_frozen_main_selection(tmp_path):
    from fakes.model import scripted_model, text_result, tool_call
    from fakes.worker_state import WorkerState
    from test_worker_compaction import COMPACTOR_MODEL, compact_runtime, summary

    async def scenario():
        async with MCPFixture() as server, prepared_tools(server) as tools:
            main = scripted_model(
                [
                    tool_call("search", {"query": "one"}, call_id="first-mcp"),
                    tool_call("fetch", {"query": "two"}, call_id="second-mcp"),
                    text_result("Done"),
                ]
            )
            compactor = scripted_model(
                [summary("Two documentation lookups completed.")], model=COMPACTOR_MODEL
            )
            worker = await compact_runtime(
                tmp_path, WorkerState(), tools, main, compactor, max_tool_calls=2, keep=1
            )
            try:
                outcome = await worker.invoke(stage_request())
                assert outcome.failure is None and outcome.result.result == "Done"
                assert len(server.calls) == 2
                assert len(compactor.requests) == 1 and compactor.requests[0]["toolNames"] == []
                assert sum(r["rpc"] == "tools/list" for r in server.requests) == 2
                assert all(
                    "search" in r["toolNames"] and "fetch" in r["toolNames"] for r in main.requests
                )
            finally:
                await worker.abort(datetime.now(UTC) + timedelta(seconds=2))

    asyncio.run(scenario())
