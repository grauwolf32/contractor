"""Ordinary ADK functions over frozen, allocation-owned MCP declarations."""

from __future__ import annotations

import asyncio
import math
from typing import Any

from google.adk.tools.base_tool import BaseTool
from google.genai import types
from jsonschema import Draft202012Validator

from contractor_runtime.mcp_client.errors import MCPError
from contractor_runtime.mcp_client.schema import MAX_SCHEMA_NODES, ToolDefinition, bounded_json
from contractor_runtime.mcp_client.session import MCPSessionOwner
from contractor_runtime.redaction import contains_private_value
from contractor_runtime.threads import to_thread_until_done

MAX_RESULT_BYTES = 256 * 1024
MAX_CONTENT_BLOCKS = 64


def reject_private(value: Any, private: tuple[str, ...]) -> None:
    pending = [value]
    visited = 0
    # One declaration has at most two admitted schemas plus fixed metadata.
    maximum = 2 * MAX_SCHEMA_NODES + 32
    while pending:
        item = pending.pop()
        visited += 1
        if visited > maximum:
            raise MCPError("result_too_large")
        if isinstance(item, float) and not math.isfinite(item):
            raise MCPError("invalid_result")
        if isinstance(item, str) and contains_private_value(item, private):
            raise MCPError("private_content")
        if isinstance(item, dict):
            if len(item) + visited > maximum:
                raise MCPError("result_too_large")
            if any(contains_private_value(key, private) for key in item):
                raise MCPError("private_content")
            pending.extend(item.values())
        elif isinstance(item, list):
            if len(item) + visited > maximum:
                raise MCPError("result_too_large")
            pending.extend(item)


class MCPTool(BaseTool):
    def __init__(
        self,
        definition: ToolDefinition,
        owner: MCPSessionOwner,
        *,
        secrets: tuple[str, ...],
        timeout_seconds: float,
    ) -> None:
        super().__init__(name=definition.name, description=definition.description)
        self._definition: ToolDefinition | None = definition
        self._owner: MCPSessionOwner | None = owner
        self._secrets = secrets
        self._timeout_seconds = timeout_seconds

    def _require_owner(self) -> MCPSessionOwner:
        if self._owner is None or self._definition is None or self._owner.closed:
            raise MCPError("session_closed")
        return self._owner

    def _get_declaration(self) -> types.FunctionDeclaration:
        # A failed transport cannot remove the frozen declarations from the
        # model turn that must receive its unknown-outcome response.
        if self._definition is None:
            raise MCPError("session_closed")
        return types.FunctionDeclaration(
            name=self.name,
            description=self.description,
            parameters_json_schema=self._definition.declaration()["inputSchema"],
        )

    async def run_async(self, *, args: dict[str, Any], tool_context: Any) -> dict[str, Any]:
        owner = self._require_owner()
        if (
            not isinstance(getattr(tool_context, "invocation_id", None), str)
            or not tool_context.invocation_id
        ):
            raise MCPError("invocation_unavailable")
        enclosing = getattr(tool_context, "contractor_deadline", None)
        if not isinstance(enclosing, (int, float)) or isinstance(enclosing, bool):
            raise MCPError("invocation_unavailable")
        deadline = min(float(enclosing), asyncio.get_running_loop().time() + self._timeout_seconds)
        outcome = await owner.call(self.name, args, deadline=deadline)
        return await to_thread_until_done(
            self._result, outcome.response, outcome.private_values, name="mcp-result"
        )

    def _result(self, response: Any, private_values: tuple[str, ...]) -> dict[str, Any]:
        # Pydantic's JSON serializer turns NaN into null. Check the original
        # typed values first so malformed numeric content cannot be normalized.
        reject_private(response.model_dump(mode="python", by_alias=True, exclude_unset=True), ())
        raw = response.model_dump(mode="json", by_alias=True, exclude_unset=True)
        bounded_json(raw, MAX_RESULT_BYTES, code="result_too_large", invalid_code="invalid_result")
        content, is_error = raw.get("content"), raw.get("isError", False)
        if not isinstance(content, list) or type(is_error) is not bool:
            raise MCPError("invalid_result")
        if len(content) > MAX_CONTENT_BLOCKS:
            raise MCPError("result_too_large")
        blocks = []
        for block in content:
            if not isinstance(block, dict) or block.get("type") != "text":
                raise MCPError("unsupported_content")
            if not isinstance(block.get("text"), str):
                raise MCPError("invalid_result")
            blocks.append({"type": "text", "text": block["text"]})
        result = {"content": blocks, "isError": is_error}
        if "structuredContent" in raw:
            if not isinstance(raw["structuredContent"], dict):
                raise MCPError("invalid_result")
            result["structuredContent"] = raw["structuredContent"]
        if self._definition is None:
            raise MCPError("session_closed")
        schema = self._definition.output_schema
        if (
            not is_error
            and schema is not None
            and not Draft202012Validator(schema).is_valid(result.get("structuredContent"))
        ):
            raise MCPError("invalid_result")
        reject_private(result, (*self._secrets, *private_values))
        envelope = {"ok": not is_error, "result": result}
        if is_error:
            envelope["error"] = {
                "code": "mcp_business_error",
                "message": "The MCP tool reported an error.",
                "retryable": False,
            }
        bounded_json(
            envelope, MAX_RESULT_BYTES, code="result_too_large", invalid_code="invalid_result"
        )
        return envelope

    async def close(self) -> None:
        self._owner = None
        self._definition = None
        self._secrets = ()
        self.description = ""

    def __repr__(self) -> str:
        return f"MCPTool(name={self.name!r}, prepared={self._owner is not None!r})"
