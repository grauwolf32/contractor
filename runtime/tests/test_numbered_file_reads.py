"""Numbered display must preserve source coordinates and bounded pagination."""

import asyncio
from types import SimpleNamespace

import pytest
from fakes.worker_state import WorkerState
from google.adk.tools import FunctionTool
from test_filesystem_toolset import create_tools, workspace

import contractor_runtime.toolsets.filesystem.tools as filesystem
from contractor_runtime.toolsets.common.filesystem_errors import FilesystemToolError
from contractor_runtime.worker.function_tools import ContractorFunctionTool


@pytest.mark.parametrize("mode", ["direct", "overlay"])
def test_numbered_reads_preserve_windows_newlines_and_byte_limits(tmp_path, monkeypatch, mode):
    async def scenario():
        session = await workspace(mode, "numbered")
        tools = await create_tools(
            filesystem.FilesystemToolsetFactory(),
            session.reader_view(),
            WorkerState(),
            tmp_path,
            ["read_file"],
        )
        read = tools["read_file"]
        declaration = FunctionTool(read)._get_declaration()
        assert "with_line_numbers" not in declaration.parameters_json_schema.get("required", [])
        assert "cursor" in declaration.parameters_json_schema["properties"]
        assert "cursor" not in declaration.parameters_json_schema.get("required", [])
        plain = await read("docs/readme.txt", start_line=2, max_lines=2)
        numbered = await read("docs/readme.txt", start_line=2, max_lines=2, with_line_numbers=True)
        assert [line["text"] for line in plain["lines"]] == ["second", "last"]
        assert [line["text"] for line in numbered["lines"]] == ["2 | second", "3 | last"]
        assert [line["newline"] for line in numbered["lines"]] == ["lf", "none"]
        assert numbered["returnedBytes"] == plain["returnedBytes"] + len("2 | 3 | ")
        assert not numbered["truncated"]
        with pytest.raises(FilesystemToolError):
            await read("docs/readme.txt", with_line_numbers="yes")
        monkeypatch.setattr(filesystem, "MAX_READ_BYTES", len("1 | ") - 1)
        bounded = await read("docs/readme.txt", with_line_numbers=True)
        assert bounded["lines"] == []
        assert bounded["truncated"] and bounded["nextLine"] == 1
        await read.close()
        await session.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("numbered", [False, True])
@pytest.mark.parametrize("space", [0, 1, 3])
@pytest.mark.parametrize("mode", ["direct", "overlay"])
def test_read_file_whole_rows_at_the_byte_boundary(tmp_path, mode, numbered, space):
    async def scenario():
        session = await workspace(mode, "whole-row")
        # A three-byte character followed by CRLF either fits exactly or must wait.
        prefix_bytes = len("1 | 2 | ") if numbered else 0
        first = "a" * (filesystem.MAX_READ_BYTES - prefix_bytes - space)
        await session.write_text("rows.txt", first + "\r\n猫\r\n\nend")
        tools = await create_tools(
            filesystem.FilesystemToolsetFactory(),
            session.reader_view(),
            WorkerState(),
            tmp_path,
            ["read_file"],
        )
        read = tools["read_file"]
        try:
            page = await read("rows.txt", with_line_numbers=numbered)
            next_line = 3 if space == 3 else 2
            assert page["nextLine"] == next_line and page["truncated"]
            assert len(page["lines"]) == next_line - 1
            assert all(row["newline"] == "crlf" and not row["truncated"] for row in page["lines"])
            assert page["returnedBytes"] == (
                filesystem.MAX_READ_BYTES if space == 3 else len(first) + (4 if numbered else 0)
            )
            rest = await read("rows.txt", cursor=page["nextCursor"], with_line_numbers=numbered)
            assert rest == await read("rows.txt", start_line=next_line, with_line_numbers=numbered)
            tail = page["lines"][1:] + rest["lines"]
            assert [row["text"] for row in tail] == (
                ["2 | 猫", "3 | ", "4 | end"] if numbered else ["猫", "", "end"]
            )
            assert [row["newline"] for row in tail] == ["crlf", "lf", "none"]
            assert rest["nextCursor"] is None and not rest["truncated"]
        finally:
            await read.close()
            await session.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("numbered", [False, True])
@pytest.mark.parametrize("ending", ["", "\r\n", "\r", "\n"])
def test_read_file_resumes_a_single_oversized_row_through_the_worker(tmp_path, numbered, ending):
    async def scenario():
        session = await workspace("overlay", "split-row")
        line = "x" + "🍏猫" * 40_000 + "last"
        await session.write_text("long.txt", "skip\n" + line + ending)
        tools = await create_tools(
            filesystem.FilesystemToolsetFactory(),
            session.reader_view(),
            WorkerState(),
            tmp_path,
            ["read_file"],
        )
        read = tools["read_file"]
        native = ContractorFunctionTool(read, logical_invocation_id=lambda _: "read-test")
        try:
            pieces = []
            args = {"path": "long.txt", "with_line_numbers": numbered}
            position = {"start_line": 2}
            for index in range(3):
                page = await native.run_async(
                    args=args | position, tool_context=SimpleNamespace(invocation_id="sdk")
                )
                assert page["startLine"] == page["totalLines"] == 2
                (row,) = page["lines"]
                assert row["number"] == 2
                assert 0 < page["returnedBytes"] == len(row["text"].encode()) <= 128 * 1024
                prefix = "2 | " if numbered else ""
                assert row["text"].startswith(prefix)
                pieces.append(row["text"][len(prefix) :])
                if index < 2:
                    assert row["truncated"] and row["newline"] == "none"
                    assert page["truncated"] and page["nextLine"] == 2
                    assert page["nextCursor"] and page["nextCursor"] != position.get("cursor")
                    position = {"cursor": page["nextCursor"]}
                else:
                    assert not row["truncated"] and not page["truncated"]
                    assert page["nextLine"] is page["nextCursor"] is None
                    assert (
                        row["newline"]
                        == {"": "none", "\r": "cr", "\n": "lf", "\r\n": "crlf"}[ending]
                    )
            assert "".join(pieces) == line
        finally:
            await read.close()
            await session.close()

    asyncio.run(scenario())


def test_numbered_reads_multibyte_empty_lines_and_eof(tmp_path, monkeypatch):
    async def scenario():
        session = await workspace("direct", "numbered-unicode")
        await session.write_text("unicode.txt", "é猫\r\n\nlast")
        await session.write_text("empty.txt", "")
        tools = await create_tools(
            filesystem.FilesystemToolsetFactory(),
            session.reader_view(),
            WorkerState(),
            tmp_path,
            ["read_file"],
        )
        read = tools["read_file"]
        result = await read("unicode.txt", with_line_numbers=True)
        assert [row["text"] for row in result["lines"]] == ["1 | é猫", "2 | ", "3 | last"]
        assert result["returnedBytes"] == len("1 | é猫2 | 3 | last".encode())
        assert (await read("empty.txt", with_line_numbers=True))["lines"] == []
        assert (await read("unicode.txt", start_line=4, with_line_numbers=True))["lines"] == []
        monkeypatch.setattr(filesystem, "MAX_READ_BYTES", len("1 | é".encode()) + 1)
        bounded = await read("unicode.txt", with_line_numbers=True)
        assert bounded["lines"][0]["text"] == "1 | é"
        assert bounded["lines"][0]["truncated"]
        assert bounded["returnedBytes"] <= filesystem.MAX_READ_BYTES
        monkeypatch.setattr(filesystem, "MAX_READ_BYTES", len("1 | 猫2 | ".encode()))
        rest = await read("unicode.txt", with_line_numbers=True, cursor=bounded["nextCursor"])
        assert [row["text"] for row in rest["lines"]] == ["1 | 猫", "2 | "]
        assert [row["newline"] for row in rest["lines"]] == ["crlf", "lf"]
        assert rest["nextLine"] == 3
        last = await read("unicode.txt", with_line_numbers=True, cursor=rest["nextCursor"])
        assert [row["text"] for row in last["lines"]] == ["3 | last"]
        assert not last["truncated"]
        monkeypatch.setattr(filesystem, "MAX_READ_BYTES", len("2 | "))
        empty_line = await read("unicode.txt", start_line=2, max_lines=1, with_line_numbers=True)
        assert empty_line["lines"][0]["text"] == "2 | "
        assert empty_line["nextLine"] == 3
        await read.close()
        await session.close()

    asyncio.run(scenario())
