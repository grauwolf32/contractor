"""Opt-in real Gateway contract: invoked only by test-litellm-mcp-contract.

The non-test filename keeps the container contract out of the Runtime unit suite.
Missing prerequisites fail; none of these qualification cases may skip.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections import Counter
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from importlib.metadata import version
from pathlib import Path

import httpx
import pytest
from fakes.worker_state import WorkerState
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from test_adk_runtime import create_runtime, stage_request

from contractor_runtime.llm.client import new_gateway_client
from contractor_runtime.llm.openai import OpenAICompatibleGatewayLlm


class Stand(dict):
    evidence = None

    def __repr__(self):
        return "Stand([PRIVATE])"


@pytest.fixture(scope="module")
def stand():
    proxy = os.environ["CONTRACTOR_MCP_PROXY_URL"]
    fixture = os.environ["CONTRACTOR_MCP_FIXTURE_URL"]
    with httpx.Client(
        base_url=proxy,
        trust_env=False,
        timeout=30,
        follow_redirects=False,
        headers={"Authorization": "Bearer " + os.environ["CONTRACTOR_MCP_ADMIN"]},
    ) as admin:

        def create(path, body):
            response = admin.post(path, json=body)
            assert response.status_code == 200, (path, response.status_code)
            return response.json()

        team = create(
            "/team/new",
            {
                "team_alias": "docs-readers",
                "models": ["fixture-model"],
                "object_permission": {
                    "mcp_servers": ["docs"],
                    "mcp_tool_permissions": {"docs": ["lookup"]},
                },
            },
        )
        elevated = admin.post(
            "/key/generate",
            json={
                "team_id": team["team_id"],
                "models": ["fixture-model"],
                "key_type": "llm_api",
                "object_permission": {
                    "mcp_servers": ["docs", "excluded"],
                    "mcp_tool_permissions": {"docs": ["lookup", "unrelated"]},
                },
            },
        )
        assert elevated.status_code == 403
        dedicated = create(
            "/key/generate",
            {
                "team_id": team["team_id"],
                "models": ["fixture-model"],
                "key_type": "llm_api",
                "object_permission": {
                    "mcp_servers": ["docs"],
                    "mcp_tool_permissions": {"docs": ["lookup"]},
                },
            },
        )
        inherited = create(
            "/key/generate",
            {"team_id": team["team_id"], "models": ["fixture-model"], "key_type": "llm_api"},
        )
        model = create(
            "/key/generate",
            {
                "models": ["fixture-model"],
                "key_type": "llm_api",
            },
        )
    result = Stand(
        {
            "proxy": proxy,
            "fixture": fixture,
            "dedicated": dedicated["key"],
            "inherited": inherited["key"],
            "model": model["key"],
        }
    )
    result.evidence = {"permissions": [], "worker": [], "redirect": None}
    yield result
    Path(os.environ["CONTRACTOR_MCP_OBSERVATIONS"]).write_text(json.dumps(result.evidence))


async def reset(stand):
    async with httpx.AsyncClient(trust_env=False) as client:
        (await client.post(stand["fixture"] + "/reset")).raise_for_status()


async def state(stand):
    async with httpx.AsyncClient(trust_env=False) as client:
        response = await client.get(stand["fixture"] + "/state")
        response.raise_for_status()
        return response.json()


class WireTransport(httpx.AsyncBaseTransport):
    """Count actual dispatch and drop one completed call reply without retrying."""

    def __init__(self, *, drop=False):
        self.inner = httpx.AsyncHTTPTransport(retries=0)
        self.methods = Counter()
        self.drop = drop
        self.paths = []
        self.statuses = []

    async def handle_async_request(self, request):
        self.paths.append(request.url.path)
        method = None
        if request.method == "POST":
            method = json.loads(await request.aread()).get("method")
            self.methods[method] += 1
        response = await self.inner.handle_async_request(request)
        self.statuses.append(response.status_code)
        if method == "tools/call" and self.drop:
            self.drop = False
            await response.aread()
            await response.aclose()
            raise httpx.ReadError("fixture dropped the dispatched call reply", request=request)
        return response

    async def aclose(self):
        await self.inner.aclose()


async def reject_redirect(response):
    # SDK 1.30 follows same-origin 307/308 independently of follow_redirects.
    if response.is_redirect:
        raise httpx.HTTPStatusError(
            "MCP endpoint redirect refused", request=response.request, response=response
        )


@asynccontextmanager
async def session(stand, key="dedicated", route="/docs/mcp", wire=None):
    transport = wire or WireTransport()
    async with (
        httpx.AsyncClient(
            transport=transport,
            trust_env=False,
            timeout=5,
            follow_redirects=False,
            headers={"x-litellm-api-key": "Bearer " + stand[key]},
            event_hooks={"response": [reject_redirect]},
        ) as client,
        streamable_http_client(stand["proxy"] + route, http_client=client) as streams,
        ClientSession(
            streams[0], streams[1], read_timeout_seconds=timedelta(seconds=5)
        ) as connected,
    ):
        initialized = await connected.initialize()
        yield connected, initialized, transport


class PilotClient:
    """Keep the SDK cancel scopes in one private owner, outside the Worker task."""

    def __init__(self, stand, wire):
        self.stand, self.wire = stand, wire
        self.queue = asyncio.Queue()
        self.ready = asyncio.get_running_loop().create_future()
        self.pending = None

    async def __aenter__(self):
        self.task = asyncio.create_task(self.run(), name="mcp-pilot-owner")
        await self.ready
        return self

    async def __aexit__(self, *_):
        if not self.task.done():
            await self.queue.put(None)
        await asyncio.wait_for(self.task, 5)

    async def run(self):
        try:
            async with session(self.stand, wire=self.wire) as (client, initialized, _):
                self.protocol = initialized.protocolVersion
                self.ready.set_result(None)
                while command := await self.queue.get():
                    method, arguments, self.pending = command
                    result = await getattr(client, method)(*arguments)
                    self.pending.set_result(result)
                    self.pending = None
        except Exception:
            # Exceptions from transport child tasks emerge from the SDK context.
            # Never expose their headers, session IDs or bodies to the caller.
            if not self.ready.done():
                self.ready.set_exception(RuntimeError("MCP preparation failed"))
            if self.pending is not None and not self.pending.done():
                self.pending.set_exception(RuntimeError("MCP outcome unknown"))

    async def request(self, method, *arguments):
        if self.task.done():
            raise RuntimeError("MCP session closed")
        future = asyncio.get_running_loop().create_future()
        await self.queue.put((method, arguments, future))
        return await future


@pytest.mark.parametrize("route", ["/docs/mcp", "/mcp/"])
@pytest.mark.parametrize("identity", ["dedicated", "inherited"])
def test_effective_key_team_permissions_and_exact_hyphenated_names(stand, route, identity):
    async def scenario():
        await reset(stand)
        async with session(stand, identity, route) as (client, initialized, wire):
            tools = await client.list_tools()
            assert [tool.name for tool in tools.tools] == ["docs-lookup"]
            result = await client.call_tool("docs-lookup", {"query": "permissions"})
            assert not result.isError
            assert result.structuredContent == {"query": "permissions", "source": "local-fixture"}
            # Both axes matter: team/key intersection and per-tool permission.
            for name in ("docs-unrelated", "excluded-other"):
                denied = await client.call_tool(name, {})
                assert denied.isError
            assert initialized.protocolVersion
            assert wire.methods["tools/call"] == 3
        observed = await state(stand)
        assert observed["counts"].get("lookup") == 1
        assert observed["counts"].get("unrelated", 0) == 0
        assert observed["counts"].get("other", 0) == 0
        assert observed["counts"].get("model", 0) == 0
        stand.evidence["permissions"].append(
            {
                "route": route,
                "identity": identity,
                "protocol": initialized.protocolVersion,
                "upstreamMcp": observed["upstreamMcp"],
                "upstream": observed["counts"],
                "outbound": dict(wire.methods),
            }
        )

    asyncio.run(scenario())


def test_model_key_cannot_list_or_call_the_pilot_tools(stand):
    async def scenario():
        await reset(stand)
        async with session(stand, "model", "/mcp/") as (client, _, _wire):
            tools = await client.list_tools()
            assert "docs-lookup" not in [tool.name for tool in tools.tools]
            result = await client.call_tool("docs-lookup", {"query": "forbidden"})
            assert result.isError
        assert (await state(stand))["counts"].get("lookup", 0) == 0

    asyncio.run(scenario())


def test_missing_trailing_slash_is_rejected_without_forwarding_key(stand):
    async def scenario():
        wire = WireTransport()
        with pytest.raises(ExceptionGroup):
            async with session(stand, route="/mcp", wire=wire):
                pytest.fail("a redirecting endpoint initialized")
        assert wire.paths == ["/mcp"]
        assert wire.statuses == [307]
        assert wire.methods == {"initialize": 1}
        stand.evidence["redirect"] = {
            "paths": wire.paths,
            "statuses": wire.statuses,
            "outbound": dict(wire.methods),
        }

    asyncio.run(scenario())


@pytest.mark.parametrize("case", ["success", "business", "lost", "budget"])
def test_real_worker_mixed_dispatch_usage_and_settlement(stand, tmp_path, case):
    async def scenario():
        await reset(stand)
        wire = WireTransport(drop=case == "lost")
        native_calls = []

        async def local_lookup(query: str) -> dict:
            """Look up one entry in the local function fixture."""
            native_calls.append(query)
            return {"ok": True, "source": "native"}

        async with PilotClient(stand, wire) as client:
            declarations = await client.request("list_tools")
            assert [tool.name for tool in declarations.tools] == ["docs-lookup"]
            remote_declaration = declarations.tools[0]
            assert remote_declaration.inputSchema["type"] == "object"
            assert remote_declaration.inputSchema["required"] == ["query"]
            assert remote_declaration.inputSchema["properties"]["query"]["type"] == "string"

            async def remote_lookup(query: str) -> dict:
                """Look up an entry in the local documentation fixture."""
                try:
                    result = await client.request(
                        "call_tool",
                        "docs-lookup",
                        {"query": "business" if case == "business" else query},
                    )
                except Exception:
                    # The dropped reply follows a dispatched call. No automatic replay.
                    return {"ok": False, "error": {"code": "outcome_unknown"}}
                content = result.model_dump(by_alias=True, exclude_none=True)
                if result.isError:
                    return {"ok": False, "error": {"code": "mcp_business_error"}, "result": content}
                return {"ok": True, "result": content}

            remote_lookup.__name__ = "docs-lookup"
            state_store = WorkerState()
            async with httpx.AsyncClient(trust_env=False, follow_redirects=False) as http_client:
                model = OpenAICompatibleGatewayLlm(
                    model="fixture-model",
                    client_handle=new_gateway_client(
                        base_url=stand["proxy"] + "/v1",
                        api_key=stand["model"],
                        timeout_seconds=10,
                        http_client=http_client,
                    ),
                )
                worker = await create_runtime(
                    tmp_path,
                    state_store,
                    {"local_lookup": local_lookup, "docs-lookup": remote_lookup},
                    model,
                    max_tool_calls=1 if case == "budget" else 2,
                )
                try:
                    outcome = await worker.invoke(stage_request())
                    report = state_store.metrics.build_report(report_id="mcp-pilot", duration_ms=1)
                    budget = report.metrics.worker_budget
                    observed = await state(stand)
                    if case == "budget":
                        assert outcome.failure.code == "worker_budget_exhausted"
                        assert wire.methods["tools/call"] == 0
                        assert observed["counts"].get("lookup", 0) == 0
                        assert budget.observed_tool_calls == 1
                        assert budget.observed_model_calls == 1
                        assert budget.observed_total_tokens == 8
                    else:
                        assert outcome.failure is None
                        assert outcome.result.result == "Completed both lookups"
                        assert wire.methods["tools/call"] == 1
                        assert observed["counts"]["lookup"] == 1
                        assert budget.observed_tool_calls == 2
                        assert budget.observed_model_calls == 2
                        assert budget.observed_total_tokens == 23
                        assert len(observed["models"]) == 2
                        second = observed["models"][1]
                        replies = {
                            m["tool_call_id"]: json.loads(m["content"])
                            for m in second["messages"]
                            if m["role"] == "tool"
                        }
                        assert replies["native-call"]["source"] == "native"
                        remote = replies["remote-call"]
                        if case == "success":
                            assert (
                                remote["result"]["structuredContent"]["source"] == "local-fixture"
                            )
                        else:
                            assert remote["error"]["code"] == (
                                "outcome_unknown" if case == "lost" else "mcp_business_error"
                            )
                        tools = observed["models"][0]["tools"]
                        assert all(tool["type"] == "function" for tool in tools)
                        assert {tool["function"]["name"] for tool in tools} == {
                            "local_lookup",
                            "docs-lookup",
                        }
                        function = next(
                            tool["function"]
                            for tool in tools
                            if tool["function"]["name"] == "docs-lookup"
                        )
                        assert function["description"] == remote_declaration.description
                        assert function["parameters"]["required"] == ["query"]
                        assert function["parameters"]["properties"]["query"]["type"] == "string"
                        # Existing metric identifiers normalize punctuation; the wire name
                        # above remains exact. Production observations belong to V61-006.
                        assert outcome.result.observations.tools["docs_lookup"].failures == (
                            0 if case == "success" else 1
                        )
                    assert native_calls == ["native"]
                    serialized = json.dumps(observed["models"]) + report.model_dump_json()
                    assert stand["dedicated"] not in serialized
                    assert stand["model"] not in serialized
                    assert client.protocol
                    assert version("google-adk") == "2.16.1"
                    assert version("mcp") == "1.30.0"
                    stand.evidence["worker"].append(
                        {
                            "case": case,
                            "protocol": client.protocol,
                            "outbound": dict(wire.methods),
                            "upstream": observed["counts"],
                            "budget": budget.model_dump(by_alias=True, exclude_none=True),
                        }
                    )
                finally:
                    await worker.finalize(datetime.now(UTC) + timedelta(seconds=5))
                    await model.close()
        assert not [
            task
            for task in asyncio.all_tasks()
            if task is not asyncio.current_task() and not task.done()
        ]

    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["success", "business", "lost"])
def test_production_session_owner_uses_the_pinned_gateway_without_replay(stand, mode):
    from contractor_runtime.contracts.settings import MCPSettings
    from contractor_runtime.mcp_client.errors import MCPError
    from contractor_runtime.mcp_client.session import MCPSessionOwner

    async def scenario():
        await reset(stand)
        wire = WireTransport(drop=mode == "lost")
        owner = MCPSessionOwner(
            MCPSettings(
                endpoint=stand["proxy"] + "/docs/mcp",
                token=stand["dedicated"],
                connectTimeoutSeconds=5,
                rpcTimeoutSeconds=10,
            ),
            ["docs-lookup"],
            runtime_timeout_seconds=10,
            transport=wire,
        )
        loop = asyncio.get_running_loop()
        try:
            await owner.prepare(deadline=loop.time() + 20)
            assert owner.definition("docs-lookup").input_schema["required"] == ["query"]
            if mode == "lost":
                with pytest.raises(MCPError, match="outcome_unknown"):
                    await owner.call("docs-lookup", {"query": "lost"}, deadline=loop.time() + 10)
            else:
                result = await owner.call("docs-lookup", {"query": mode}, deadline=loop.time() + 10)
                assert result.isError == (mode == "business")
                if mode == "success":
                    assert result.structuredContent["source"] == "local-fixture"
            observed = await state(stand)
            assert wire.methods["tools/call"] == 1
            assert observed["counts"]["lookup"] == 1
            stand.evidence.setdefault("productionOwner", []).append(
                {
                    "mode": mode,
                    "dispatches": wire.methods["tools/call"],
                    "upstreamLookup": observed["counts"]["lookup"],
                }
            )
        finally:
            await owner.close(deadline=loop.time() + 5)
        assert owner.closed

    asyncio.run(scenario())
