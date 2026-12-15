from __future__ import annotations

import pytest

from contractor_runtime.core.lines import line_byte_starts
from contractor_runtime.toolsets.common.line_window import bounded_line_window


def test_whole_lines_within_the_byte_budget() -> None:
    lines = ["one\n", "two\n", "three\n"]

    assert bounded_line_window(lines, start_line=2, max_lines=5, max_bytes=100) == (
        "two\nthree\n",
        3,
        False,
    )
    assert bounded_line_window(lines, start_line=1, max_lines=1, max_bytes=100) == (
        "one\n",
        1,
        False,
    )


def test_later_oversized_line_ends_the_window_before_it() -> None:
    lines = ["a\n", "b" * 10 + "\n", "c\n"]

    text, end_line, partial = bounded_line_window(lines, start_line=1, max_lines=3, max_bytes=8)

    # Continuing at end_line + 1 must reread the whole second line.
    assert (text, end_line, partial) == ("a\n", 1, False)


def test_only_an_oversized_first_line_is_returned_as_a_utf8_safe_prefix() -> None:
    lines = ["\u00e9" * 5 + "\n", "next\n"]

    text, end_line, partial = bounded_line_window(lines, start_line=1, max_lines=2, max_bytes=5)

    assert (text, end_line, partial) == ("\u00e9\u00e9", 1, True)


def test_exactly_filled_budget_is_not_reported_as_a_partial_line() -> None:
    lines = ["abc\n", "d\n"]

    assert bounded_line_window(lines, start_line=1, max_lines=2, max_bytes=4) == (
        "abc\n",
        1,
        False,
    )


def test_partial_line_is_never_reported_without_text() -> None:
    lines = ["\u00e9\n"]

    assert bounded_line_window(lines, start_line=1, max_lines=1, max_bytes=1) == ("", 0, False)


def test_empty_text_has_no_lines() -> None:
    assert bounded_line_window([], start_line=1, max_lines=10, max_bytes=10) == ("", 0, False)


@pytest.mark.parametrize(
    ("source", "offsets"),
    [
        (b"", [0]),
        (b"\r\n\r\n", [0, 2, 4]),
        (b"1\r2\n3\r\n4", [0, 2, 4, 7, 8]),
        ("Я\r\n🦊\n\u2028\f".encode(), [0, 4, 9, 13]),
    ],
)
def test_line_byte_starts_include_exact_utf8_end(source, offsets):
    assert list(line_byte_starts(source)) == offsets


def test_invalid_utf8_has_no_byte_index():
    with pytest.raises(UnicodeDecodeError):
        line_byte_starts(b"ok\r\n\xff")


def test_dense_line_byte_starts_use_compact_offsets():
    size = 1 << 20
    starts = line_byte_starts(b"\n" * size)
    assert len(starts) == size + 1
    assert starts[0] == 0 and starts[-1] == size
    assert starts.itemsize == 4
