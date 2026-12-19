"""Bounded private HTTP session material through the real MCP SDK owner."""

from __future__ import annotations

import asyncio

import httpx
import pytest
from fakes.mcp import MCPFixture
from test_mcp_session import configuration, create_owner, deadline

from contractor_runtime.mcp_client.errors import MCPError
from contractor_runtime.mcp_client.transport import MCPHTTPTransport


def test_session_snapshot_retains_original_and_rotated_cookie_values_until_cleanup():
    async def scenario():
        async with MCPFixture() as server:
            owner = create_owner(configuration(server.url), ["search"])
            await owner.prepare(deadline=deadline())
            assert server.sessions[0] in owner.private_values()
            for value in ["previous-private-cookie", "current-private-cookie"]:
                server.cookie_header = "session_cookie=" + value + "; Path=/"
                await owner.call("search", {"query": "rotate"}, deadline=deadline())
            assert {server.sessions[0], "previous-private-cookie", "current-private-cookie"} <= set(
                owner.private_values()
            )
            await owner.close(deadline=deadline())
            assert owner.private_values() == ()

    asyncio.run(scenario())


def test_growing_cookie_jar_is_stopped_and_never_resubmits_a_call():
    async def scenario():
        async with MCPFixture() as server:
            owner = create_owner(configuration(server.url), ["search"])
            await owner.prepare(deadline=deadline())
            remaining = 32 - len(owner._client.cookies)
            server.unique_cookies = True
            for _ in range(remaining):
                await owner.call("search", {"query": "cookie"}, deadline=deadline())
            with pytest.raises(MCPError):
                await owner.call("search", {"query": "over-limit"}, deadline=deadline())
            before = len(server.calls)
            with pytest.raises(MCPError, match="session_closed"):
                await owner.call("search", {"query": "not-replayed"}, deadline=deadline())
            assert len(server.calls) == before
            await owner.close(deadline=deadline())

    asyncio.run(scenario())


def test_changed_session_id_cannot_replace_the_allocation_session():
    async def scenario():
        async with MCPFixture() as server:
            owner = create_owner(configuration(server.url), ["search"])
            await owner.prepare(deadline=deadline())
            server.response_session_id = "different-private-session"
            with pytest.raises(MCPError):
                await owner.call("search", {"query": "changed-session"}, deadline=deadline())
            assert len(server.calls) == 1
            await owner.close(deadline=deadline())

    asyncio.run(scenario())


@pytest.mark.parametrize("extra", [0, 1])
def test_set_cookie_header_bytes_are_bounded_before_sdk_admission(extra):
    async def scenario():
        async def send(request):
            return httpx.Response(
                200, headers={"Set-Cookie": "k=" + "x" * (8192 - 2 + extra)}, json={}
            )

        transport = MCPHTTPTransport("https://gateway.example/mcp", httpx.MockTransport(send))
        async with httpx.AsyncClient(transport=transport) as client:
            if extra:
                with pytest.raises(MCPError, match="session_state_too_large"):
                    await client.post("https://gateway.example/mcp")
            else:
                await client.post("https://gateway.example/mcp")

    asyncio.run(scenario())


@pytest.mark.parametrize("limit", ["values", "bytes"])
def test_private_value_history_is_bounded_across_cookie_rotation(limit):
    async def scenario():
        async with MCPFixture() as server:
            owner = create_owner(configuration(server.url), ["search"])
            await owner.prepare(deadline=deadline())
            if limit == "values":
                values = [f"rotated-private-{i}" for i in range(64 - len(owner.private_values()))]
            else:
                current = sum(len(v.encode()) for v in owner.private_values())
                count = (32768 - current) // 4000
                values = [f"{i:04d}" + "x" * 3996 for i in range(count)]
                remainder = 32768 - current - count * 4000
                values.append("F" + "x" * (remainder - 1))
            for value in values:
                server.cookie_header = "rotating=" + value + "; Path=/"
                await owner.call("search", {"query": "rotate"}, deadline=deadline())
            if limit == "values":
                assert len(owner.private_values()) == 64
            else:
                assert sum(len(v.encode()) for v in owner.private_values()) == 32768
            server.cookie_header = "rotating=z; Path=/"
            with pytest.raises(MCPError):
                await owner.call("search", {"query": "one-extra"}, deadline=deadline())
            await owner.close(deadline=deadline())
            assert owner.private_values() == ()

    asyncio.run(scenario())


def test_active_cookie_jar_byte_limit_and_limit_plus_one():
    async def scenario():
        async with MCPFixture() as server:
            owner = create_owner(configuration(server.url), ["search"])
            await owner.prepare(deadline=deadline())

            def size():
                return sum(
                    len(p.encode())
                    for c in owner._client.cookies.jar
                    for p in (c.name, c.value, c.domain, c.path)
                )

            existing = next(iter(owner._client.cookies.jar))
            name = "pending"
            value = "x" * (8192 - size() - len(name) - len(existing.domain) - len(existing.path))
            server.cookie_header = f"{name}={value}; Path=/"
            await owner.call("search", {"query": "at-limit"}, deadline=deadline())
            assert size() == 8192
            server.cookie_header = f"{name}={value}y; Path=/"
            with pytest.raises(MCPError):
                await owner.call("search", {"query": "over-limit"}, deadline=deadline())
            await owner.close(deadline=deadline())

    asyncio.run(scenario())
