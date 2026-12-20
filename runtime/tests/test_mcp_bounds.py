"""Finite discovery, schema and byte budgets on the production SDK boundary."""

from __future__ import annotations

import asyncio
import json
import threading
from functools import partial

import httpx
import pytest
from fakes.mcp import MCPFixture, remote_tool
from test_mcp_session import configuration, create_owner, deadline

from contractor_runtime.mcp_client.errors import MCPError
from contractor_runtime.mcp_client.schema import (
    MAX_DECLARATION_BYTES,
    MAX_SCHEMA_BYTES,
    ToolDefinition,
    declarations_digest,
    validate_arguments,
    validate_schema,
)
from contractor_runtime.mcp_client.transport import (
    MAX_DISCOVERY_BYTES,
    MAX_MESSAGE_BYTES,
    MCPHTTPTransport,
)


@pytest.mark.parametrize(
    "bound", ["schema_bytes", "schema_depth", "schema_nodes", "declarations", "arguments"]
)
@pytest.mark.parametrize("extra", [0, 1])
def test_schema_declaration_and_argument_boundaries(bound, extra):
    schema = {"type": "object"}
    if bound == "schema_bytes":
        schema["description"] = ""
        overhead = len(json.dumps(schema, separators=(",", ":")).encode())
        schema["description"] = "s" * (MAX_SCHEMA_BYTES - overhead + extra)
        operation = partial(validate_schema, schema)
    elif bound == "schema_nodes":
        schema["default"] = [None] * (2045 + extra)
        operation = partial(validate_schema, schema)
    elif bound == "schema_depth":
        value = None
        for _ in range(15 + extra):
            value = [value]
        schema["default"] = value
        operation = partial(validate_schema, schema)
    elif bound == "declarations":
        value = ToolDefinition("lookup", "", schema)
        overhead = len(json.dumps([value.declaration()], separators=(",", ":")).encode())
        value = ToolDefinition("lookup", "x" * (MAX_DECLARATION_BYTES - overhead + extra), schema)
        operation = partial(declarations_digest, {"lookup": value})
    else:
        schema = {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
            "additionalProperties": False,
        }
        overhead = len(json.dumps({"query": ""}, separators=(",", ":")).encode())
        value = {"query": "x" * (MAX_SCHEMA_BYTES - overhead + extra)}
        operation = partial(validate_arguments, schema, value)
    if extra:
        with pytest.raises(MCPError):
            operation()
    else:
        operation()


@pytest.mark.parametrize(
    "keyword", ["$ref", "$dynamicRef", "pattern", "anyOf", "oneOf", "allOf", "uniqueItems"]
)
def test_unsupported_schema_work_and_remote_references_fail_closed(keyword):
    with pytest.raises(MCPError):
        validate_schema({"type": "object", keyword: []})
    # Literal property names and default data are not interpreted as schema nodes.
    validate_schema(
        {
            "type": "object",
            "properties": {keyword: {"type": "string"}},
            "default": {keyword: "data"},
        }
    )


@pytest.mark.parametrize("limit", ["pages", "entries", "cursor", "description"])
@pytest.mark.parametrize("extra", [0, 1])
def test_discovery_limits_on_real_chunked_tcp_responses(limit, extra):
    async def scenario():
        async with MCPFixture() as server:
            server.chunk_size = 997
            selected = ["search"]
            if limit == "pages":
                server.pages = [[remote_tool("search")]] + [
                    [remote_tool(f"tool{i}")] for i in range(15 + extra)
                ]
            elif limit == "entries":
                server.pages = [
                    [remote_tool("search"), *[remote_tool(f"tool{i}") for i in range(1023 + extra)]]
                ]
            elif limit == "cursor":
                server.cursor_length = 2048 + extra
            else:
                server.pages = [[remote_tool("search", description="x" * (4096 + extra))]]
            owner = create_owner(configuration(server.url), selected)
            if extra:
                with pytest.raises(MCPError):
                    await owner.prepare(deadline=deadline(5))
            else:
                await owner.prepare(deadline=deadline(5))
            await owner.close(deadline=deadline())
            assert owner.closed and not server.calls

    asyncio.run(scenario())


class Chunks(httpx.AsyncByteStream):
    def __init__(self, chunks):
        self.chunks = chunks
        self.closed = False

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk

    async def aclose(self):
        self.closed = True


@pytest.mark.parametrize("sse", [False, True])
@pytest.mark.parametrize("extra", [0, 1])
def test_wire_message_limit_before_json_or_unterminated_event_buffering(sse, extra):
    async def scenario():
        size = MAX_MESSAGE_BYTES + extra
        source = Chunks([b"x" * 1021 for _ in range(size // 1021)] + [b"x" * (size % 1021)])

        async def send(request):
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream" if sse else "application/json"},
                stream=source,
            )

        bounded = MCPHTTPTransport("https://gateway.example/mcp", httpx.MockTransport(send))
        async with (
            httpx.AsyncClient(transport=bounded) as client,
            client.stream("POST", "https://gateway.example/mcp") as response,
        ):
            if extra:
                with pytest.raises(MCPError, match="message_too_large"):
                    async for _ in response.aiter_bytes():
                        pass
            else:
                received = sum([len(chunk) async for chunk in response.aiter_bytes()])
                assert received == size
        assert source.closed

    asyncio.run(scenario())


def test_total_discovery_budget_spans_responses_and_cannot_reset_per_page():
    async def scenario():
        source_size = MAX_MESSAGE_BYTES

        requests = 0

        async def send(request):
            nonlocal requests
            requests += 1
            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                stream=Chunks([b"x" * (source_size if requests <= 4 else 1)]),
            )

        bounded = MCPHTTPTransport("https://gateway.example/mcp", httpx.MockTransport(send))
        async with httpx.AsyncClient(transport=bounded) as client:
            for _ in range(MAX_DISCOVERY_BYTES // source_size):
                assert (
                    len((await client.post("https://gateway.example/mcp")).content) == source_size
                )
            with pytest.raises(MCPError, match="discovery_too_large"):
                await client.post("https://gateway.example/mcp")

    asyncio.run(scenario())


def test_only_the_pinned_endpoint_receives_a_key_and_reconnection_never_leaves_transport():
    async def scenario():
        calls = []

        async def send(request):
            calls.append(request)
            return httpx.Response(405)

        bounded = MCPHTTPTransport(
            "https://gateway.example/mcp/",
            httpx.MockTransport(send),
            forbidden_origins=["https://control.example"],
        )
        async with httpx.AsyncClient(transport=bounded) as client:
            for url in [
                "https://gateway.example/mcp",
                "https://other.example/mcp/",
                "https://control.example/mcp/",
            ]:
                with pytest.raises(MCPError, match="destination_forbidden"):
                    await client.get(url)
            await client.get("https://gateway.example/mcp/")
            for headers in [{}, {"Last-Event-ID": "private-session-id"}]:
                with pytest.raises(MCPError, match="reconnect_forbidden"):
                    await client.get("https://gateway.example/mcp/", headers=headers)
            assert len(calls) == 1

    asyncio.run(scenario())


def test_schema_validation_runs_off_loop_and_frozen_arguments_reject_before_dispatch(monkeypatch):
    import contractor_runtime.mcp_client.session as module

    threads = []
    original = module.validate_schema

    def validate(value):
        threads.append(threading.get_ident())
        return original(value)

    monkeypatch.setattr(module, "validate_schema", validate)

    async def scenario():
        loop_thread = threading.get_ident()
        async with MCPFixture() as server:
            owner = create_owner(configuration(server.url), ["search"])
            await owner.prepare(deadline=deadline())
            assert threads and all(t != loop_thread for t in threads)
            with pytest.raises(MCPError, match="invalid_arguments"):
                await owner.call("search", {"other": "bad"}, deadline=deadline())
            assert not server.calls
            await owner.close(deadline=deadline())

    asyncio.run(scenario())


def test_queued_call_limit_rejects_the_next_call_before_dispatch(monkeypatch):
    from contractor_runtime.mcp_client.session import MCPSessionOwner

    async def scenario():
        async with MCPFixture() as server:
            settings = configuration(server.url).model_copy(update={"rpc_timeout_seconds": 10})
            owner = MCPSessionOwner(settings, ["search"], runtime_timeout_seconds=10)
            await owner.prepare(deadline=deadline(10))
            server.block_method = "tools/call"
            first = asyncio.create_task(
                owner.call("search", {"query": "active"}, deadline=deadline(10))
            )
            await asyncio.wait_for(server.entered.wait(), 2)
            queued = asyncio.Event()
            put = owner._queue.put_nowait

            def admit(item):
                put(item)
                if owner._queue.qsize() == 64:
                    queued.set()

            monkeypatch.setattr(owner._queue, "put_nowait", admit)
            waiting = [
                asyncio.create_task(owner.call("search", {"query": str(i)}, deadline=deadline(10)))
                for i in range(64)
            ]
            await asyncio.wait_for(queued.wait(), 3)
            with pytest.raises(MCPError, match="queue_full"):
                await owner.call("search", {"query": "not-admitted"}, deadline=deadline(10))
            server.unblock.set()
            await asyncio.gather(first, *waiting)
            assert len(server.calls) == 65
            await owner.close(deadline=deadline())

    asyncio.run(scenario())


def test_http_timeouts_clip_connect_to_rpc_and_the_original_deadline():
    from contractor_runtime.mcp_client.transport import create_mcp_http_client

    async def scenario():
        observed = []

        async def send(request):
            observed.append(request.extensions["timeout"])
            assert request.headers["accept-encoding"] == "identity"
            return httpx.Response(200, json={})

        settings = configuration("https://gateway.example/mcp").model_copy(
            update={"connect_timeout_seconds": 60, "rpc_timeout_seconds": 1}
        )
        client, transport = create_mcp_http_client(
            settings, request_timeout_seconds=1, transport=httpx.MockTransport(send)
        )
        async with client:
            await client.post(settings.endpoint)
            transport.deadline = asyncio.get_running_loop().time() + 0.5
            await client.post(settings.endpoint)
        assert observed[0] == {"connect": 1, "pool": 1, "read": 1, "write": 1}
        assert all(0 < value <= 0.5 for value in observed[1].values())

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "session_id,valid",
    [
        ("x" * 2048, True),
        ("x" * 2049, False),
        ("", False),
        ("private session", False),
        ("private\tvalue", False),
        ("private-é", False),
    ],
)
def test_session_id_admission_rejects_malformed_or_oversized_private_headers(session_id, valid):
    async def scenario():
        async def send(request):
            return httpx.Response(
                200, headers=[(b"mcp-session-id", session_id.encode("latin-1"))], json={}
            )

        bounded = MCPHTTPTransport("https://gateway.example/mcp", httpx.MockTransport(send))
        async with httpx.AsyncClient(transport=bounded) as client:
            if valid:
                await client.post("https://gateway.example/mcp")
            else:
                with pytest.raises(MCPError, match="invalid_session"):
                    await client.post("https://gateway.example/mcp")

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "node",
    [
        {"type": "string", "pattern": expr}
        for expr in (
            "(a+)+$",
            "^[a-zA-Z0-9_-]{2,1}$",
            "^[a-zA-Z0-9_-]{0,1}$",
            "^[a-zA-Z0-9_-]{1,257}$",
            "^[a-zA-Z0-9_-]{1,2}$\n",
            None,
        )
    ]
    + [
        {"type": "array", "uniqueItems": True, **extra}
        for extra in (
            {"items": {"type": "string"}},
            {"maxItems": 1, "items": True},
            {"maxItems": 65, "items": {"type": "string"}},
            {"maxItems": 1, "items": {"type": "object"}},
        )
    ],
)
def test_constraints_reject_unsafe_work_in_nested_schemas(node):
    with pytest.raises(MCPError, match="unsupported_schema"):
        validate_schema({"type": "object", "additionalProperties": {"items": node}})


def test_unique_string_validation_rejects_mixed_values_and_oversize_first():
    tags = {"uniqueItems": True, "type": "array", "items": {"type": "string"}, "maxItems": 64}
    schema = validate_schema({"type": "object", "properties": {"tags": tags}})
    items = list(map(str, range(64)))
    validate_arguments(schema, {"tags": items})
    for invalid in ([*items, "extra"], [{}] * 1000, ["a", "a"], [["a"]]):
        with pytest.raises(MCPError, match="invalid_arguments"):
            validate_arguments(schema, {"tags": invalid})
