"""Locate bounded excerpts in original text, including after Unicode case folding."""

from __future__ import annotations

MAX_EXCERPT_CHARS = 500


def literal_span(line: str, needle: str, case_sensitive: bool) -> tuple[int, int] | None:
    """The caller folds the needle once for a case-insensitive query."""
    candidate = line if case_sensitive else line.casefold()
    start = candidate.find(needle)
    if start < 0:
        return None
    end = start + len(needle)
    if len(candidate) == len(line):
        return start, end

    # A character such as ß can contribute multiple positions to the folded
    # string. Locate just the first hit without allocating a line-sized map.
    position = 0
    original_start = 0
    for index, character in enumerate(line):
        if position <= start:
            original_start = index
        position += len(character.casefold())
        if position >= end:
            return original_start, index + 1
    raise RuntimeError("invalid folded search span")


def search_excerpt(line: str, span: tuple[int, int]) -> tuple[str, int]:
    """Return a snippet containing the hit (its start if too long) and its offset."""
    start, end = span
    context = max(0, MAX_EXCERPT_CHARS - (end - start)) // 2
    offset = max(0, min(start - context, len(line) - MAX_EXCERPT_CHARS))
    return line[offset : offset + MAX_EXCERPT_CHARS], offset
