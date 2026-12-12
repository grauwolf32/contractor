"""Session-scoped continuations over an exact document selection."""

from __future__ import annotations

import secrets
from dataclasses import dataclass, field
from typing import Any

from contractor_runtime.core.input_errors import ToolInputError
from contractor_runtime.toolsets.common.cursors import decode_cursor, encode_cursor, query_digest


@dataclass(frozen=True, slots=True)
class DocumentPage:
    key: bytes = field(repr=False)
    query: str
    line: int
    offset: int
    member: int = 0

    def cursor(self, offset: int, *, line: int = 1, member: int | None = None) -> str:
        position = {"query": self.query, "line": line, "offset": offset}
        if member is not None:
            position["member"] = member
        return encode_cursor(self.key, position)

    def finish_text(self, window: dict[str, Any]) -> dict[str, Any]:
        cursor = None
        if window["partialLine"]:
            # Windows split only their first row and always at a Unicode boundary.
            cursor = self.cursor(self.offset + len(window["text"]), line=self.line)
        elif window["truncated"]:
            cursor = self.cursor(0, line=window["endLine"] + 1)
        return {**window, "nextCursor": cursor}


class DocumentCursors:
    def __init__(self) -> None:
        self._key = secrets.token_bytes(32)

    def page(
        self,
        cursor: str,
        selection: dict[str, Any],
        start_line: int = 1,
        *,
        multi_file: bool = False,
    ) -> DocumentPage:
        query = query_digest(selection)
        if cursor == "":
            return DocumentPage(self._key, query, start_line, 0)
        fields = {"query": str, "line": int, "offset": int}
        if multi_file:
            fields["member"] = int
        try:
            position = decode_cursor(self._key, cursor, fields)
        except ValueError:
            raise ToolInputError("invalid document cursor") from None
        if position["query"] != query or start_line not in (1, position["line"]):
            raise ToolInputError("cursor does not match the selected document or range")
        return DocumentPage(
            self._key, query, position["line"], position["offset"], position.get("member", 0)
        )
