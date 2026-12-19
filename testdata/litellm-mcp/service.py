"""Local-only MCP documentation and scripted inference provider for qualification."""

import json
from collections import Counter
from contextlib import asynccontextmanager
from importlib.metadata import version

import uvicorn
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import CallToolResult, TextContent
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Mount, Route

counts = Counter()
model_requests = []
security = TransportSecuritySettings(enable_dns_rebinding_protection=False)
docs = FastMCP("docs", stateless_http=True, json_response=True, transport_security=security)
excluded = FastMCP("excluded", stateless_http=True, json_response=True, transport_security=security)
support = FastMCP("support", stateless_http=True, json_response=True, transport_security=security)


@support.tool()
def explain(query: str) -> str:
    """Explain an entry in the second local documentation service."""
    counts["explain"] += 1
    return "Second service documentation: " + query


@docs.tool()
def lookup(query: str) -> CallToolResult:
    """Look up an entry in the local documentation fixture."""
    counts["lookup"] += 1
    if query == "business":
        return CallToolResult(
            isError=True, content=[TextContent(type="text", text="Documentation entry unavailable")]
        )
    return CallToolResult(
        content=[TextContent(type="text", text="Fixture documentation: " + query)],
        structuredContent={"query": query, "source": "local-fixture"},
    )


@docs.tool()
def unrelated() -> str:
    """Count an operation excluded by the dedicated key's permissions."""
    counts["unrelated"] += 1
    return "must not run"


@excluded.tool()
def other() -> str:
    """Count an operation on a server excluded by the team's permissions."""
    counts["other"] += 1
    return "must not run"


async def reset(request: Request) -> JSONResponse:
    counts.clear()
    model_requests.clear()
    return JSONResponse({"ok": True})


async def state(request: Request) -> JSONResponse:
    return JSONResponse(
        {"counts": dict(counts), "models": model_requests, "upstreamMcp": version("mcp")}
    )


async def completion(request: Request) -> JSONResponse:
    payload = await request.json()
    # Store only model input in this disposable process, never request headers.
    model_requests.append(payload)
    counts["model"] += 1
    mode = next((m["content"] for m in payload["messages"] if m["role"] == "user"), "")
    query = next((name for name in ("business", "lost") if name in mode), "runtime")
    replies = [m for m in payload["messages"] if m["role"] == "tool"]
    names = {tool["function"]["name"] for tool in payload.get("tools", [])}
    product = "list_artifacts" in names
    if not replies:
        message = {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "native-call",
                    "type": "function",
                    "function": {"name": "local_lookup", "arguments": '{"query":"native"}'},
                },
                {
                    "id": "remote-call",
                    "type": "function",
                    "function": {"name": "docs-lookup", "arguments": json.dumps({"query": query})},
                },
            ],
        }
        if product:
            calls = [("list_artifacts", {})]
            calls += [
                (name, {"query": "product"})
                for name in sorted(names)
                if name in {"docs-lookup", "support-explain"}
            ]
            message["tool_calls"] = [
                {
                    "id": "product-" + str(i),
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments)},
                }
                for i, (name, arguments) in enumerate(calls)
            ]
        finish, tokens = "tool_calls", (5, 3, 8)
    else:
        message = {"role": "assistant", "content": "Completed both lookups"}
        finish, tokens = "stop", (10, 5, 15)
    return JSONResponse(
        {
            "id": "fixture-completion",
            "object": "chat.completion",
            "created": 1,
            "model": "fixture-model",
            "choices": [{"index": 0, "finish_reason": finish, "message": message}],
            "usage": {
                "prompt_tokens": tokens[0],
                "completion_tokens": tokens[1],
                "total_tokens": tokens[2],
            },
        }
    )


docs_app, excluded_app = docs.streamable_http_app(), excluded.streamable_http_app()
support_app = support.streamable_http_app()


@asynccontextmanager
async def lifespan(app):
    async with (
        docs.session_manager.run(),
        excluded.session_manager.run(),
        support.session_manager.run(),
    ):
        yield


class CountRPC:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["method"] == "POST" and "mcp" in scope["path"]:
            chunks = []
            while True:
                message = await receive()
                chunks.append(message.get("body", b""))
                if not message.get("more_body"):
                    break
            body = b"".join(chunks)
            counts["rpc." + json.loads(body).get("method", "reply")] += 1
            original_receive = receive
            replayed = False

            async def replay():
                nonlocal replayed
                if replayed:
                    return await original_receive()
                replayed = True
                return {"type": "http.request", "body": body, "more_body": False}

            receive = replay
        await self.app(scope, receive, send)


app = CountRPC(
    Starlette(
        routes=[
            Route("/state", state),
            Route("/reset", reset, methods=["POST"]),
            Route("/v1/chat/completions", completion, methods=["POST"]),
            Mount("/excluded", excluded_app),
            Mount("/support", support_app),
            Mount("/", docs_app),
        ],
        lifespan=lifespan,
    )
)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="error", access_log=False)
