from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from fakes.mcp import MCPFixture, remote_tool
from test_adk_runtime import runtime_settings
from test_mcp_session import SECRET, configuration, deadline

from contractor_runtime.mcp_client.errors import MCPError
from contractor_runtime.mcp_client.session import MCPSessionOwner
from contractor_runtime.toolsets.common.resources import ToolResources
from contractor_runtime.toolsets.mcp.factory import MCPToolsetFactory


def context():
    return SimpleNamespace(
        invocation_id="logical-invocation",
        function_call_id="provider-call",
        contractor_deadline=deadline(),
    )


@asynccontextmanager
async def prepared_tools(server, selected=("search", "fetch")):
    settings = runtime_settings().model_copy(update={"mcp": configuration(server.url)})
    owner = MCPSessionOwner(
        settings.mcp, selected, runtime_timeout_seconds=settings.request_timeout_seconds
    )
    tools = {}
    try:
        await owner.prepare(deadline=deadline())
        tools = await MCPToolsetFactory().create_selected(
            selected=selected, runtime_settings=settings, resources=ToolResources(mcp=owner)
        )
        yield tools
    finally:
        for tool in tools.values():
            await tool.close()
        await owner.close(deadline=deadline())


def test_frozen_selection_and_closed_wrapper_cannot_reach_another_allocation():
    async def scenario():
        async with MCPFixture() as server:
            async with prepared_tools(server) as tools:
                first = tools["search"]._get_declaration()
                server.pages[0][0]["inputSchema"] = {"type": "object"}
                server.pages[0][0]["description"] = "new description"
                result = await tools["search"].run_async(
                    args={"query": "lookup"}, tool_context=context()
                )
                assert result["ok"] and tools["search"]._get_declaration() == first
                stale = tools["search"]
            async with prepared_tools(server, ["fetch"]):
                before = len(server.calls)
                with pytest.raises(MCPError, match="session_closed"):
                    await stale.run_async(args={"query": "stale"}, tool_context=context())
                assert len(server.calls) == before

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "args",
    [
        {},
        {"query": 1},
        {"query": True},
        {"query": None},
        {"query": "ok", "extra": 1},
        {"query": "x" * 65536},
    ],
)
def test_raw_arguments_reject_without_coercion_or_remote_dispatch(args):
    async def scenario():
        async with MCPFixture() as server, prepared_tools(server) as tools:
            with pytest.raises(MCPError, match="invalid_arguments"):
                await tools["search"].run_async(args=args, tool_context=context())
            assert not server.calls

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "result,error",
    [
        (
            {"content": [{"type": "image", "data": "eA==", "mimeType": "image/png"}]},
            "unsupported_content",
        ),
        ({"content": [{"type": "text", "text": SECRET}]}, "private_content"),
        ({"content": [{"type": "text", "text": "x" * 262144}]}, "result_too_large"),
        ({"content": [{"type": "text", "text": "x"}] * 65}, "result_too_large"),
    ],
)
def test_bounded_results_and_private_content_are_rejected(result, error):
    async def scenario():
        async with MCPFixture() as server, prepared_tools(server) as tools:
            server.result = result
            with pytest.raises(MCPError, match=error):
                await tools["search"].run_async(args={"query": "lookup"}, tool_context=context())
            assert len(server.calls) == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("business", [False, True])
def test_business_result_preserves_text_structured_json_and_is_error(business):
    async def scenario():
        async with MCPFixture() as server, prepared_tools(server) as tools:
            server.result["isError"] = business
            result = await tools["search"].run_async(
                args={"query": "lookup"}, tool_context=context()
            )
            assert result["result"] == server.result
            assert result["ok"] is not business
            if business:
                assert result["error"]["code"] == "mcp_business_error"

    asyncio.run(scenario())


def test_unsafe_selected_declaration_fails_before_worker_creation():
    async def scenario():
        async with MCPFixture(pages=[[remote_tool("search", description=SECRET)]]) as server:
            with pytest.raises(MCPError, match="private_content"):
                async with prepared_tools(server, ["search"]):
                    pytest.fail("private declaration reached Worker construction")
            assert not server.calls

    asyncio.run(scenario())


@pytest.mark.parametrize("extra", [0, 1])
def test_encoded_result_envelope_at_the_byte_limit_and_limit_plus_one(extra):
    import json

    async def scenario():
        async with MCPFixture() as server, prepared_tools(server) as tools:
            base = {"content": [{"type": "text", "text": ""}], "isError": False}
            overhead = len(json.dumps({"ok": True, "result": base}, separators=(",", ":")).encode())
            base["content"][0]["text"] = "x" * (256 * 1024 - overhead + extra)
            server.result = base
            if extra:
                with pytest.raises(MCPError, match="result_too_large"):
                    await tools["search"].run_async(
                        args={"query": "lookup"}, tool_context=context()
                    )
            else:
                result = await tools["search"].run_async(
                    args={"query": "lookup"}, tool_context=context()
                )
                assert len(json.dumps(result, separators=(",", ":")).encode()) == 256 * 1024

    asyncio.run(scenario())


@pytest.mark.parametrize("valid", [False, True])
def test_frozen_output_schema_validates_structured_content_without_coercion(valid):
    async def scenario():
        async with (
            MCPFixture(
                pages=[
                    [
                        remote_tool(
                            "search",
                            outputSchema={
                                "type": "object",
                                "properties": {"found": {"type": "boolean"}},
                                "required": ["found"],
                                "additionalProperties": False,
                            },
                        )
                    ]
                ]
            ) as server,
            prepared_tools(server, ["search"]) as tools,
        ):
            server.result["structuredContent"] = {"found": True if valid else "true"}
            if valid:
                result = await tools["search"].run_async(
                    args={"query": "lookup"}, tool_context=context()
                )
                assert result["ok"]
            else:
                with pytest.raises(MCPError, match="invalid_result"):
                    await tools["search"].run_async(
                        args={"query": "lookup"}, tool_context=context()
                    )

    asyncio.run(scenario())


def test_non_json_numbers_fail_as_invalid_output_without_replay():
    async def scenario():
        async with MCPFixture() as server, prepared_tools(server) as tools:
            server.result["structuredContent"] = {"number": float("nan")}
            with pytest.raises(MCPError, match="invalid_result"):
                await tools["search"].run_async(args={"query": "lookup"}, tool_context=context())
            assert len(server.calls) == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("surface", ["declaration", "result", "rotated-cookie"])
def test_opaque_http_session_values_never_reach_model_declarations_or_results(surface):
    async def scenario():
        async with MCPFixture() as server:
            if surface == "declaration":
                server.pages[0][0]["description"] = "private-mcp-session-1"
                with pytest.raises(MCPError, match="private_content"):
                    async with prepared_tools(server):
                        pytest.fail("private session reached the model declaration")
                return
            async with prepared_tools(server) as tools:
                value = server.sessions[0]
                if surface == "rotated-cookie":
                    value = "new-private-cookie-value"
                    server.cookie_header = "opaque=" + value + "; Path=/"
                server.result = {"content": [{"type": "text", "text": value}]}
                with pytest.raises(MCPError, match="private_content"):
                    await tools["search"].run_async(
                        args={"query": "lookup"}, tool_context=context()
                    )
                assert len(server.calls) == 1

    asyncio.run(scenario())


def test_response_privacy_snapshot_survives_transport_close_before_conversion(monkeypatch):
    async def scenario():
        async with MCPFixture() as server, prepared_tools(server) as tools:
            tool = tools["search"]
            owner = tool._owner
            call = owner.call
            value = "newly-rotated-cookie"
            server.cookie_header = "opaque=" + value + "; Path=/"
            server.result = {"content": [{"type": "text", "text": value}]}

            async def close_after_reply(*args, **kwargs):
                response = await call(*args, **kwargs)
                await owner.close(deadline=deadline())
                assert owner.private_values() == ()
                return response

            monkeypatch.setattr(owner, "call", close_after_reply)
            with pytest.raises(MCPError, match="private_content"):
                await tool.run_async(args={"query": "lookup"}, tool_context=context())
            assert len(server.calls) == 1

    asyncio.run(scenario())


def test_studio_key_and_tags_survive_discovery_conversion_and_dispatch():
    async def scenario():
        key = {"type": "string", "pattern": "^[a-zA-Z0-9_-]{16,96}$"}
        tags = {"type": "array", "uniqueItems": True, "maxItems": 12, "items": {"type": "string"}}
        spec = remote_tool(
            "submit",
            inputSchema={"type": "object", "properties": {"key": key}, "required": ["key"]},
            outputSchema={"type": "object", "properties": {"tags": tags}, "required": ["tags"]},
        )
        async with (
            MCPFixture(pages=[[spec]]) as server,
            prepared_tools(server, ["submit"]) as tools,
        ):
            tool = tools["submit"]
            assert tool._get_declaration().parameters_json_schema == spec["inputSchema"]
            for invalid in ("a" * 15, "a" * 97, "a" * 16 + "\n", "a" * 15 + "/"):
                with pytest.raises(MCPError, match="invalid_arguments"):
                    await tool.run_async(args={"key": invalid}, tool_context=context())
            assert not server.calls
            server.result["structuredContent"] = {"tags": ["first", "second"]}
            for n in (16, 96):
                assert (
                    await tool.run_async(args={"key": "x_" * (n // 2)}, tool_context=context())
                )["ok"]
            server.result["structuredContent"] = {"tags": ["same", "same"]}
            with pytest.raises(MCPError, match="invalid_result"):
                await tool.run_async(args={"key": "a" * 16}, tool_context=context())
            assert len(server.calls) == 3

    asyncio.run(scenario())
