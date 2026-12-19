"""Closed, bounded schema declarations shared by discovery and ADK tools."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

import jcs
from jsonschema import Draft202012Validator

from contractor_runtime.mcp_client.errors import MCPError

MAX_SCHEMA_BYTES = 64 * 1024
MAX_ARGUMENT_BYTES = 64 * 1024
MAX_DECLARATION_BYTES = 256 * 1024
MAX_SCHEMA_DEPTH = 16
MAX_SCHEMA_NODES = 2048
SCHEMA_KEYWORDS = frozenset(
    {
        "type",
        "properties",
        "required",
        "additionalProperties",
        "items",
        "enum",
        "const",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "minLength",
        "maxLength",
        "minItems",
        "maxItems",
        "minProperties",
        "maxProperties",
        "title",
        "description",
        "default",
    }
)


def bounded_json(value: Any, limit: int, *, code: str, invalid_code: str | None = None) -> bytes:
    # Reject large graphs before encoding; cap each incremental output before
    # retaining it. Schema and instance processing share a finite work bound.
    pending = [(value, 0)]
    nodes = 0
    while pending:
        node, depth = pending.pop()
        nodes += 1
        if nodes > MAX_SCHEMA_NODES or depth > MAX_SCHEMA_DEPTH:
            raise MCPError(code)
        if isinstance(node, dict):
            if len(node) + nodes > MAX_SCHEMA_NODES:
                raise MCPError(code)
            if any(not isinstance(key, str) or len(key) > limit for key in node):
                raise MCPError(code)
            pending.extend((child, depth + 1) for child in node.values())
        elif isinstance(node, list):
            if len(node) + nodes > MAX_SCHEMA_NODES:
                raise MCPError(code)
            pending.extend((child, depth + 1) for child in node)
        elif isinstance(node, str) and len(node) > limit:
            raise MCPError(code)
    encoded = bytearray()
    try:
        encoder = json.JSONEncoder(ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        for part in encoder.iterencode(value):
            block = part.encode()
            if len(encoded) + len(block) > limit:
                raise MCPError(code)
            encoded.extend(block)
    except (TypeError, ValueError, RecursionError, UnicodeError):
        raise MCPError(invalid_code or code) from None
    return bytes(encoded)


def validate_arguments(schema: dict[str, Any], value: Any) -> dict[str, Any]:
    bounded_json(value, MAX_ARGUMENT_BYTES, code="invalid_arguments")
    if not isinstance(value, dict):
        raise MCPError("invalid_arguments")
    if not Draft202012Validator(schema).is_valid(value):
        raise MCPError("invalid_arguments")
    return copy.deepcopy(value)


def validate_schema(schema: Any) -> dict[str, Any]:
    if not isinstance(schema, dict) or schema.get("type") != "object":
        raise MCPError("unsupported_schema")
    bounded_json(schema, MAX_SCHEMA_BYTES, code="schema_too_large")
    pending = [(schema, 0)]
    nodes = 0
    while pending:
        node, depth = pending.pop()
        nodes += 1
        if nodes > MAX_SCHEMA_NODES or depth > MAX_SCHEMA_DEPTH:
            raise MCPError("schema_too_complex")
        if isinstance(node, dict):
            pending.extend((value, depth + 1) for value in node.values())
        elif isinstance(node, list):
            pending.extend((value, depth + 1) for value in node)
    schemas = [schema]
    while schemas:
        node = schemas.pop()
        if isinstance(node, bool):
            continue
        if not isinstance(node, dict) or set(node) - SCHEMA_KEYWORDS:
            raise MCPError("unsupported_schema")
        properties = node.get("properties", {})
        if not isinstance(properties, dict):
            raise MCPError("unsupported_schema")
        schemas.extend(properties.values())
        for keyword in ("items", "additionalProperties"):
            if keyword in node:
                schemas.append(node[keyword])
    try:
        Draft202012Validator.check_schema(schema)
    except Exception:
        raise MCPError("unsupported_schema") from None
    return copy.deepcopy(schema)


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    name: str
    description: str = field(repr=False)
    input_schema: dict[str, Any] = field(repr=False)
    output_schema: dict[str, Any] | None = field(default=None, repr=False)

    def declaration(self) -> dict[str, Any]:
        result = {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.input_schema,
        }
        if self.output_schema is not None:
            result["outputSchema"] = self.output_schema
        return copy.deepcopy(result)


def declarations_digest(definitions: dict[str, ToolDefinition]) -> str:
    values = [definitions[name].declaration() for name in sorted(definitions)]
    total = 2
    for index, value in enumerate(values):
        # Individual schemas were already checked, so count their canonical
        # bytes independently rather than reapplying one schema's node cap.
        total += len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()) + int(
            index > 0
        )
        if total > MAX_DECLARATION_BYTES:
            raise MCPError("declarations_too_large")
    try:
        return "sha256:" + hashlib.sha256(jcs.canonicalize(values)).hexdigest()
    except Exception:
        raise MCPError("unsupported_schema") from None
