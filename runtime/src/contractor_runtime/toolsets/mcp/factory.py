"""Local capability and selected wrappers; the allocation owns all network I/O."""

from __future__ import annotations

from types import MappingProxyType

from contractor_runtime.contracts.base import validate_mcp_tool_selection
from contractor_runtime.mcp_client.errors import MCPError
from contractor_runtime.redaction import runtime_secrets, runtime_setting_values
from contractor_runtime.threads import to_thread_until_done


class MCPToolsetFactory:
    ref = "mcp@1"
    exported_tools = frozenset()
    infrastructure_channels = MappingProxyType({})

    async def probe(self):
        from contractor_runtime.toolsets.mcp.tools import MCPTool

        return "allocation" if callable(MCPTool.run_async) else frozenset()

    async def create_selected(self, *, selected, runtime_settings, resources, **kwargs):
        from contractor_runtime.toolsets.mcp.tools import MCPTool, reject_private

        validate_mcp_tool_selection("mcp", "1", list(selected))
        owner = resources.mcp
        if (
            owner is None
            or owner.closed
            or owner.schema_digest is None
            or runtime_settings.mcp is None
        ):
            raise MCPError("session_not_ready")
        result = {}
        for name in selected:
            definition = owner.definition(name)
            await to_thread_until_done(
                reject_private,
                definition.declaration(),
                (*runtime_setting_values(runtime_settings), *owner.private_values()),
                name="mcp-declaration-safety",
            )
            result[name] = MCPTool(
                definition,
                owner,
                secrets=(*runtime_secrets(runtime_settings), *owner.private_values()),
                timeout_seconds=runtime_settings.request_timeout_seconds,
            )
        return result
