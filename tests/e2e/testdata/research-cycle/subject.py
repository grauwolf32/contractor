# Pinned F01 text fixture from 4853b24878335addac07b2816d56f505c961919b; generated once by field_case.subject_source.
"""Line splitting shared by tools that address files by line number."""

from __future__ import annotations

import re
from collections.abc import Iterator

_LINE_BREAK_PATTERN = r"\r\n|\r|\n"
_LINE_BREAK = re.compile(_LINE_BREAK_PATTERN)
# The same boundaries in UTF-8 bytes: these bytes never occur inside a
# multi-byte character, so byte and character line numbers agree.
LINE_BREAK_BYTES = re.compile(_LINE_BREAK_PATTERN.encode("ascii"))


def line_spans(text: str, start: int = 0) -> Iterator[tuple[int, int]]:
    """Yield spans from a known line start without copying or scanning the prefix."""

    for match in _LINE_BREAK.finditer(text, start):
        yield start, match.end()
        start = match.end()
    if start < len(text):
        yield start, len(text)


def split_lines(text: str, keepends: bool = False) -> list[str]:
    """Split like ``str.splitlines`` but only on ``\\r\\n``, ``\\r`` and ``\\n``.

    These are the line boundaries read_file numbers, so line numbers taken from
    a read stay valid for edits, grep results and annotations. Other Unicode
    separators such as form feed or U+2028 remain part of their line.
    """

    lines: list[str] = []
    start = 0
    for match in _LINE_BREAK.finditer(text):
        lines.append(text[start : match.end() if keepends else match.start()])
        start = match.end()
    if start < len(text):
        lines.append(text[start:])
    return lines


def split_patch_lines(text: str) -> list[str]:
    """Split into unified-diff lines, keeping ends, the way ``git`` does.

    Like ``split_lines`` no Unicode separator ends a line and ``\\r\\n`` stays
    one line. Unlike it, a lone ``\\r`` is content too: a patch can only break
    lines at ``\\n``, so splitting there would produce a patch that does not
    apply. A last line without ``\\n`` is returned without an end.
    """

    lines = text.split("\n")
    last = lines.pop()
    return [f"{line}\n" for line in lines] + ([last] if last else [])


def newline_style(text: str) -> str:
    """Return the first line break in ``text``, defaulting to ``\\n``."""

    for index, character in enumerate(text):
        if character == "\n":
            return "\n"
        if character == "\r":
            return "\r\n" if index + 1 < len(text) and text[index + 1] == "\n" else "\r"
    return "\n"


def line_byte_starts(source: bytes) -> list[int]:
    """Byte offsets for the shared CRLF, CR and LF source coordinate scheme."""
    starts = [0]
    offset = 0
    for line in split_lines(source.decode("utf-8", errors="strict"), keepends=True):
        offset += len(line.encode("utf-8"))
        starts.append(offset)
    return starts


MAX_EDIT_INPUT_BYTES = 16 * 1024 * 1024
FilesystemToolError = ValueError

def _require_editable_text(value: str) -> None:
    if len(value) > MAX_EDIT_INPUT_BYTES:
        raise FilesystemToolError("workspace_limit_exceeded")
    try:
        if len(value.encode("utf-8")) > MAX_EDIT_INPUT_BYTES:
            raise FilesystemToolError("workspace_limit_exceeded")
    except UnicodeError:
        raise FilesystemToolError("binary_file_unsupported") from None

def _normalize_newlines(value: str, newline: str | None) -> str:
    if not isinstance(value, str):
        raise FilesystemToolError("binary_file_unsupported")
    if newline is None:
        return value
    return value.replace("\r\n", "\n").replace("\r", "\n").replace("\n", newline)

def _ends_newline(value: str) -> bool:
    return value.endswith(("\n", "\r"))

def append(current, content, line):
    def transform(current: str) -> str:
        _require_editable_text(current)
        style = newline_style(current)
        addition = _normalize_newlines(content, style)
        separator = style if current and addition and not _ends_newline(current) else ""
        return current + separator + addition

    return transform(current)

def insert(current, content, line):
    def transform(current: str) -> str:
        _require_editable_text(current)
        lines = split_lines(current, keepends=True)
        if line > len(lines) + 1:
            raise FilesystemToolError("workspace_line_invalid")
        style = newline_style(current)
        addition = _normalize_newlines(content, style)
        if line <= len(lines) and addition and not _ends_newline(addition):
            addition += style
        elif line > len(lines) and addition and current and not _ends_newline(current):
            # Appending at EOF separates the text like append_file does.
            addition = style + addition
        lines.insert(line - 1, addition)
        return "".join(lines)

    return transform(current)

def measure(op, current, content):
    if op == 'A':
        return append(current, content, None)
    line = len(split_lines(current)) + 1 if op == 'E' else 1
    return insert(current, content, line)
