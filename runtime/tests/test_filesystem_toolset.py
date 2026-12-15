from __future__ import annotations

import asyncio
import threading
import tracemalloc
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fakes.worker_state import WorkerState
from test_projectfs_paths import reference_glob_matches

import contractor_runtime.projectfs.paths as paths_module
import contractor_runtime.toolsets.filesystem.tools as filesystem_module
from contractor_runtime.contracts.settings import RuntimeSettings
from contractor_runtime.core.lines import split_lines
from contractor_runtime.factories import built_in_factories
from contractor_runtime.projectfs import (
    DirectWorkspaceSession,
    MemoryWorkspaceProvider,
    OverlayWorkspaceSession,
)
from contractor_runtime.projectfs.config import WorkspaceLimits, WorkspaceSettings
from contractor_runtime.projectfs.storage import WorkspaceSnapshot, WorkspaceTextFile
from contractor_runtime.toolsets.common.filesystem_errors import FilesystemToolError
from contractor_runtime.toolsets.filesystem.tools import FilesystemToolsetFactory
from contractor_runtime.workspace import AllocationWorkspace

SECRET_PATTERN = "recognizable-file-content-secret"


def test_factory_exposes_only_selected_tools_and_requires_narrow_workspace(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        session = await workspace("direct", "selection")
        view = session.reader_view()
        assert not hasattr(view, "storage")
        state = WorkerState()
        factory = FilesystemToolsetFactory()
        selected = await create_tools(factory, view, state, tmp_path, ["read_file"])
        assert set(selected) == {"read_file"}
        with pytest.raises(ValueError, match="unknown selected tools"):
            await create_tools(factory, view, state, tmp_path, ["write_file"])
        with pytest.raises(FilesystemToolError, match="workspace_required"):
            await create_tools(factory, None, state, tmp_path, ["ls"])

    asyncio.run(scenario())
    assert built_in_factories(tmp_path).toolsets["filesystem@1"].exported_tools == {
        "ls",
        "glob",
        "read_file",
        "save_file",
        "view_image",
        "grep",
    }


@pytest.mark.parametrize("mode", ["direct", "overlay"])
def test_grep_requires_explicit_mode_and_reports_applied_semantics(tmp_path: Path, mode: str):
    from types import SimpleNamespace

    from contractor_runtime.worker.function_tools import ContractorFunctionTool

    async def scenario():
        session = await workspace(mode, "explicit-search-" + mode)
        await session.write_text("query.txt", "alpha\nbeta\nalpha|beta\n")
        state = WorkerState()
        tools = await create_tools(
            FilesystemToolsetFactory(), session.reader_view(), state, tmp_path, ["grep"]
        )
        grep = tools["grep"]
        native = ContractorFunctionTool(grep, logical_invocation_id=lambda _: "query-test")
        declaration = native._get_declaration().parameters_json_schema
        assert set(declaration["required"]) == {"pattern", "regex"}
        missing = await native.run_async(
            args={"pattern": "alpha|beta"},
            tool_context=SimpleNamespace(invocation_id="sdk"),
        )
        assert "error" in missing and "regex" in missing["error"]
        with pytest.raises(TypeError, match="regex"):
            await grep("alpha|beta")
        assert not state.metrics.tool_calls
        literal = await grep("alpha|beta", regex=False, path="query.txt")
        assert [m["line"] for m in literal["matches"]] == [3]
        assert literal["regex"] is False and literal["caseSensitive"] is True
        first = await grep("alpha|beta", regex=True, path="query.txt", limit=1)
        assert [m["line"] for m in first["matches"]] == [1]
        assert first["regex"] is True and first["nextCursor"]
        with pytest.raises(FilesystemToolError, match="cursor"):
            await grep("alpha|beta", regex=False, path="query.txt", cursor=first["nextCursor"])
        rest = await grep("alpha|beta", regex=True, path="query.txt", cursor=first["nextCursor"])
        assert [m["line"] for m in rest["matches"]] == [2, 3]
        empty = await grep("missing", regex=False, path="query.txt", case_sensitive=False)
        assert empty["matches"] == [] and empty["scannedPaths"] > 0
        assert empty["regex"] is False and empty["caseSensitive"] is False

    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["direct", "overlay"])
@pytest.mark.parametrize("regex", [False, True])
def test_grep_scans_for_120_seconds_before_continuing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, regex: bool
) -> None:
    now = 0.0
    costs = iter((2.0, 118.0, 0.0))
    original_matcher = filesystem_module._grep_matcher

    def timed_matcher(*args):
        match = original_matcher(*args)

        def measured(line):
            nonlocal now
            now += next(costs)
            return match(line)

        return measured

    monkeypatch.setattr(filesystem_module, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(filesystem_module, "_grep_matcher", timed_matcher)

    async def scenario():
        session = await workspace(mode, "grep-budget-" + mode)
        await session.write_text("budget.txt", "needle one\nneedle two\nneedle three\n")
        tools = await create_tools(
            FilesystemToolsetFactory(), session.reader_view(), WorkerState(), tmp_path, ["grep"]
        )
        grep = tools["grep"]
        try:
            first = await grep("needle", regex=regex, path="budget.txt")
            assert [match["line"] for match in first["matches"]] == [1, 2]
            assert first["truncated"] and first["nextCursor"]
            last = await grep("needle", regex=regex, path="budget.txt", cursor=first["nextCursor"])
            assert [match["line"] for match in last["matches"]] == [3]
            assert last["nextCursor"] is None and not last["truncated"]
        finally:
            await grep.close()
            await session.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["direct", "overlay"])
@pytest.mark.parametrize("regex", [False, True])
def test_grep_continuation_advances_when_line_iteration_exhausts_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, regex: bool
) -> None:
    now = 0.0
    original_spans = filesystem_module.line_spans

    def delayed_spans(text):
        nonlocal now
        for span in original_spans(text):
            now += filesystem_module.MAX_GREP_SECONDS + 1
            yield span

    monkeypatch.setattr(filesystem_module, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(filesystem_module, "line_spans", delayed_spans)

    async def scenario():
        session = await workspace(mode, "grep-progress-" + mode)
        await session.write_text("budget.txt", "first\nsecond\nneedle\n")
        tools = await create_tools(
            FilesystemToolsetFactory(), session.reader_view(), WorkerState(), tmp_path, ["grep"]
        )
        grep = tools["grep"]
        try:
            cursor = ""
            seen = set()
            matches = []
            # Three lines need at most three advancing scan pages. A page may
            # first skip the preceding workspace entries before hitting its clock.
            for _ in range(4):
                page = await grep("needle", regex=regex, path="budget.txt", cursor=cursor)
                matches.extend(page["matches"])
                cursor = page["nextCursor"]
                if cursor is None:
                    break
                assert cursor not in seen
                seen.add(cursor)
            assert cursor is None
            assert [match["line"] for match in matches] == [3]
        finally:
            await grep.close()
            await session.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["direct", "overlay"])
@pytest.mark.parametrize("regex", [False, True])
def test_grep_byte_pages_count_utf8_and_newlines_without_losing_matches(
    tmp_path, monkeypatch, mode, regex
):
    budget = 24
    monkeypatch.setattr(filesystem_module, "MAX_GREP_BYTES", budget)
    texts = {"a.txt": "\n\r\n\ré needle\r\nneedle\n", "b.txt": "needle\u2028tail"}

    async def scenario():
        session = await workspace(mode, "byte-pages-" + mode)
        await session.make_directory("bytes")
        for name, text in texts.items():
            await session.write_text("bytes/" + name, text)
        tools = await create_tools(
            FilesystemToolsetFactory(), session.reader_view(), WorkerState(), tmp_path, ["grep"]
        )
        try:
            cursor, seen, matches, counts = "", set(), [], []
            for _ in range(10):
                page = await tools["grep"]("needle", path="bytes", regex=regex, cursor=cursor)
                assert 0 < page["scannedBytes"] <= budget
                assert page["incomplete"] is False
                counts.append(page["scannedBytes"])
                matches.extend((m["path"], m["line"]) for m in page["matches"])
                cursor = page["nextCursor"]
                if cursor is None:
                    break
                assert cursor not in seen
                seen.add(cursor)
            assert cursor is None
            expected = [
                ("bytes/" + path, number)
                for path, text in texts.items()
                for number, line in enumerate(split_lines(text), 1)
                if "needle" in line
            ]
            assert matches == expected
            assert sum(counts) == sum(len(t.encode("utf-8")) for t in texts.values())
        finally:
            await tools["grep"].close()
            await session.close()

    asyncio.run(scenario())


def test_grep_dense_maximum_file_has_bounded_auxiliary_memory():
    text = "\n" * (filesystem_module.MAX_GREP_BYTES - len("needle\n")) + "needle\n"
    file = WorkspaceTextFile(path="dense.txt", text=text, size=len(text))
    tracemalloc.start()
    try:
        page = filesystem_module._scan_grep(
            (file,),
            "",
            paths_module.compile_project_glob("**"),
            lambda s: (0, 0),
            0,
            0,
            1,
            False,
            threading.Event(),
        )
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert page.scanned_bytes == 1
    assert [m["line"] for m in page.matches] == [1]
    assert page.file_index == 0 and page.line_index == 1 and not page.incomplete
    # Input/snapshot storage is outside the scanner. A line list uses >100 MiB;
    # streaming needs only bounded candidate/counting buffers, even at 16 MiB.
    assert peak < 2 * 1024 * 1024


@pytest.mark.parametrize("ending", ["\n", "\r\n", "\r", ""])
def test_grep_oversized_line_is_explicit_and_later_lines_are_reachable(monkeypatch, ending):
    monkeypatch.setattr(filesystem_module, "MAX_GREP_BYTES", 32)
    text = "é" * 40 + ending + ("needle\n" if ending else "")
    file = WorkspaceTextFile(path="long.txt", text=text, size=len(text.encode()))
    args = (
        (file,),
        "",
        paths_module.compile_project_glob("**"),
        filesystem_module._grep_matcher("needle", False, True),
    )
    page = filesystem_module._scan_grep(*args, 0, 0, 100, False, threading.Event())
    assert page.incomplete and page.scanned_bytes == 32
    if ending:
        assert page.stopped and page.line_index == 1
        last = filesystem_module._scan_grep(
            *args, page.file_index, page.line_index, 100, False, threading.Event()
        )
        assert [m["line"] for m in last.matches] == [2]
        assert last.scanned_bytes == 7 and last.file_index == 1
    else:
        assert page.file_index == 1


def test_grep_cancellation_stops_between_lines_and_joins_the_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario():
        tools = await create_tools(
            FilesystemToolsetFactory(),
            _FixedReader("one\ntwo\nthree\n"),
            WorkerState(),
            tmp_path,
            ["grep"],
        )
        entered, release = threading.Event(), threading.Event()
        cancellation = None
        calls = 0
        original_scan = filesystem_module._scan_grep

        def held_matcher(*_):
            def match(line):
                nonlocal calls
                calls += 1
                entered.set()
                if not release.wait(5):
                    raise AssertionError("test did not release the active line")
                return (0, 1)

            return match

        def observed_scan(*args):
            nonlocal cancellation
            cancellation = args[-1]
            return original_scan(*args)

        monkeypatch.setattr(filesystem_module, "_grep_matcher", held_matcher)
        monkeypatch.setattr(filesystem_module, "_scan_grep", observed_scan)
        task = asyncio.create_task(tools["grep"]("one", regex=False))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            assert cancellation is not None
            task.cancel()
            assert await asyncio.to_thread(cancellation.wait, 5)
            assert not task.done()
            task.cancel()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert calls == 1
        finally:
            release.set()
            await asyncio.gather(task, return_exceptions=True)
            await tools["grep"].close()

    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["direct", "overlay"])
def test_read_tools_are_sorted_paginated_and_preserve_newlines(tmp_path: Path, mode: str) -> None:
    async def scenario() -> None:
        session = await workspace(mode, f"read-{mode}")
        state = WorkerState()
        tools = await create_tools(
            FilesystemToolsetFactory(),
            session.reader_view(),
            state,
            tmp_path,
            ["ls", "glob", "read_file", "grep"],
        )

        root_entries: list[dict[str, Any]] = []
        cursor = ""
        while True:
            page = await tools["ls"]("", cursor, 2)
            root_entries.extend(page["entries"])
            assert page["truncated"] == (page["nextCursor"] is not None)
            cursor = page["nextCursor"] or ""
            if not cursor:
                break
        assert [entry["path"] for entry in root_entries] == [
            "docs",
            "empty",
            "image.bin",
            "long.txt",
            "root.py",
            "src",
        ]
        assert [entry["type"] for entry in root_entries] == [
            "directory",
            "directory",
            "binary",
            "file",
            "file",
            "directory",
        ]

        first_glob = await tools["glob"]("**/*.py", "", 2)
        second_glob = await tools["glob"]("**/*.py", first_glob["nextCursor"], 2)
        assert [item["path"] for item in first_glob["matches"] + second_glob["matches"]] == [
            "root.py",
            "src/a.py",
            "src/nested/b.py",
        ]

        read = await tools["read_file"]("docs/readme.txt", 1, 10)
        assert read["lines"] == [
            {"number": 1, "text": "first", "newline": "crlf", "truncated": False},
            {"number": 2, "text": "second", "newline": "lf", "truncated": False},
            {"number": 3, "text": "last", "newline": "none", "truncated": False},
        ]
        assert not read["truncated"] and read["nextLine"] is None

        literal = await tools["grep"](
            pattern="needle",
            path="",
            glob="**/*.py",
            regex=False,
            case_sensitive=True,
            cursor="",
            limit=10,
        )
        assert [(item["path"], item["line"]) for item in literal["matches"]] == [
            ("root.py", 1),
            ("src/a.py", 2),
        ]
        regex = await tools["grep"](
            pattern=r"NEE[D]LE",
            path="src",
            glob="**/*.py",
            regex=True,
            case_sensitive=False,
            cursor="",
            limit=10,
        )
        # Line numbers follow read_file: form feed and U+2028 do not break lines.
        assert [(item["path"], item["line"]) for item in regex["matches"]] == [
            ("src/a.py", 2),
            ("src/nested/b.py", 2),
        ]
        # glob is project-relative even when path narrows the search.
        scoped = await tools["grep"](
            pattern=r"NEE[D]LE",
            path="src",
            glob="src/nested/*.py",
            regex=True,
            case_sensitive=False,
            cursor="",
            limit=10,
        )
        assert [item["path"] for item in scoped["matches"]] == ["src/nested/b.py"]
        relative = await tools["grep"](
            pattern=r"NEE[D]LE",
            path="src",
            glob="nested/*.py",
            regex=True,
            case_sensitive=False,
            cursor="",
            limit=10,
        )
        assert relative["matches"] == []
        single = await tools["grep"](
            pattern=r"NEE[D]LE",
            path="src/a.py",
            glob="src/*.py",
            regex=True,
            case_sensitive=False,
            cursor="",
            limit=10,
        )
        assert [item["path"] for item in single["matches"]] == ["src/a.py"]

        assert len(state.metrics.tool_calls) >= 8
        assert all(call.arguments is None for call in state.metrics.tool_calls)
        assert SECRET_PATTERN not in repr(state.metrics)

    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["direct", "overlay"])
def test_read_file_distinguishes_past_eof_from_missing_file(tmp_path: Path, mode: str) -> None:
    async def scenario() -> None:
        session = await workspace(mode, f"read-past-eof-{mode}")
        await session.write_text("empty.txt", "")
        tools = await create_tools(
            FilesystemToolsetFactory(),
            session.reader_view(),
            WorkerState(),
            tmp_path,
            ["read_file"],
        )
        try:
            for path, total_lines in (("src/a.py", 2), ("empty.txt", 0)):
                at_eof = await tools["read_file"](path, total_lines + 1, 10)
                assert at_eof["lines"] == []
                assert at_eof["totalLines"] == total_lines
                assert at_eof["nextLine"] is None
                with pytest.raises(FilesystemToolError) as failure:
                    await tools["read_file"](path, total_lines + 2, 10)
                assert failure.value.code == "workspace_line_invalid"

            with pytest.raises(FilesystemToolError) as failure:
                await tools["read_file"]("missing.txt", 10, 10)
            assert failure.value.code == "workspace_not_found"
        finally:
            await tools["read_file"].close()
            await session.close()

    asyncio.run(scenario())


def test_cursor_is_query_and_snapshot_bound_and_scan_truncation_is_explicit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        session = await workspace("overlay", "cursor")
        assert isinstance(session, OverlayWorkspaceSession)
        tools = await create_tools(
            FilesystemToolsetFactory(),
            session.reader_view(),
            WorkerState(),
            tmp_path,
            ["glob"],
        )
        first = await tools["glob"]("**/*", "", 1)
        cursor = first["nextCursor"]
        assert cursor and "/" not in cursor
        with pytest.raises(FilesystemToolError, match="cursor"):
            await tools["glob"]("**/*.py", cursor, 1)
        with pytest.raises(FilesystemToolError, match="cursor"):
            await tools["glob"]("**/*", cursor[:-1] + ("A" if cursor[-1] != "A" else "B"), 1)

        await session.write_text("root.py", "changed")
        with pytest.raises(FilesystemToolError, match="cursor"):
            await tools["glob"]("**/*", cursor, 1)

        monkeypatch.setattr(filesystem_module, "MAX_SCAN_PATHS", 2)
        empty = await tools["glob"]("does-not-match-*", "", 100)
        assert empty["matches"] == []
        assert empty["truncated"] and empty["nextCursor"]

    asyncio.run(scenario())


def test_invalid_paths_binary_reads_regex_and_visible_output_bounds(tmp_path: Path) -> None:
    async def scenario() -> None:
        session = await workspace("direct", "bounds")
        tools = await create_tools(
            FilesystemToolsetFactory(),
            session.reader_view(),
            WorkerState(),
            tmp_path,
            ["ls", "glob", "read_file", "grep"],
        )
        for operation in (
            lambda: tools["ls"]("../escape"),
            lambda: tools["glob"]("../**"),
            lambda: tools["read_file"]("../escape"),
            lambda: tools["grep"](pattern="x", path="../escape", regex=False),
        ):
            with pytest.raises(FilesystemToolError, match="path_invalid"):
                await operation()
        with pytest.raises(FilesystemToolError, match="binary"):
            await tools["read_file"]("image.bin")
        with pytest.raises(FilesystemToolError, match="search_invalid"):
            await tools["grep"](regex=True, pattern="[")
        with pytest.raises(FilesystemToolError, match="limit"):
            await tools["ls"]("", "", 101)

        bounded = await tools["read_file"]("long.txt", 1, 1)
        assert bounded["returnedBytes"] <= filesystem_module.MAX_READ_BYTES
        assert bounded["truncated"] and bounded["lines"][0]["truncated"]

    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["direct", "overlay"])
def test_scoped_read_preserves_errors_and_does_not_snapshot_memory_views(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    async def scenario() -> None:
        session = await workspace(mode, f"scoped-{mode}")
        tools = await create_tools(
            FilesystemToolsetFactory(),
            session.reader_view(),
            WorkerState(),
            tmp_path,
            ["read_file"],
        )

        async def no_snapshot() -> None:
            pytest.fail("read_file should acquire one text, not a workspace snapshot")

        monkeypatch.setattr(session, "snapshot", no_snapshot)
        try:
            result = await tools["read_file"]("docs/readme.txt")
            assert [line["text"] for line in result["lines"]] == ["first", "second", "last"]
            for path, code in (
                ("src", "workspace_type_conflict"),
                ("missing", "workspace_not_found"),
                ("image.bin", "binary_file_unsupported"),
            ):
                with pytest.raises(FilesystemToolError) as failure:
                    await tools["read_file"](path)
                assert failure.value.code == code

            async def failing_read(_: str) -> str:
                raise OSError(f"private host path {tmp_path} and {SECRET_PATTERN}")

            monkeypatch.setattr(session, "read_text", failing_read)
            with pytest.raises(FilesystemToolError) as failure:
                await tools["read_file"]("docs/readme.txt")
            assert failure.value.code == "workspace_unavailable"
            assert str(tmp_path) not in str(failure.value)
            assert SECRET_PATTERN not in str(failure.value)
        finally:
            await tools["read_file"].close()
            await session.close()

    asyncio.run(scenario())


def test_large_file_reads_and_grep_keep_event_loop_responsive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        line = "x" * 79 + "\n"
        text = line * (filesystem_module.MAX_READ_SCAN_BYTES // len(line)) + "x" * 16
        assert len(text) == filesystem_module.MAX_READ_SCAN_BYTES
        reader = _FixedReader(text)
        tools = await create_tools(
            FilesystemToolsetFactory(), reader, WorkerState(), tmp_path, ["read_file", "grep"]
        )

        async def off_thread(operation, target):
            loop_thread = threading.get_ident()
            entered, resume = threading.Event(), threading.Event()
            original = getattr(filesystem_module, target)

            def held(*args, **kwargs):
                assert threading.get_ident() != loop_thread
                entered.set()
                if not resume.wait(10):
                    raise RuntimeError("test never released filesystem CPU work")
                return original(*args, **kwargs)

            with monkeypatch.context() as patch:
                patch.setattr(filesystem_module, target, held)
                running = asyncio.create_task(operation)
                try:
                    assert await asyncio.to_thread(entered.wait, 5)
                    assert not running.done()
                finally:
                    resume.set()
                return await asyncio.wait_for(running, 10)

        try:
            for start_line in (1, 100_000):
                result = await off_thread(
                    tools["read_file"]("big.txt", start_line, 200), "_read_file_window"
                )
                assert result["startLine"] == start_line
                assert result["totalLines"] == text.count("\n") + 1
            for use_regex in (False, True):
                result = await off_thread(
                    tools["grep"](pattern="missing", path="", glob="**/*", regex=use_regex),
                    "_scan_grep",
                )
                assert result["matches"] == []
        finally:
            await tools["read_file"].close()
            await tools["grep"].close()

    asyncio.run(scenario())


def test_glob_compiles_once_and_matches_20000_paths_off_the_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = _large_snapshot()
    paths = sorted(
        {*snapshot.directories, *(file.path for file in snapshot.files), *snapshot.binary_paths}
    )
    assert len(paths) > filesystem_module.MAX_SCAN_PATHS
    sizes = {file.path: file.size for file in snapshot.files}
    normalized_globs = 0
    matching_threads: set[int] = set()
    normalize_glob = paths_module.normalize_project_glob
    normalize_path = paths_module.normalize_project_path

    def counted_glob(value: str) -> str:
        nonlocal normalized_globs
        normalized_globs += 1
        return normalize_glob(value)

    def recorded_path(value: str, *, allow_root: bool = True) -> str:
        matching_threads.add(threading.get_ident())
        return normalize_path(value, allow_root=allow_root)

    monkeypatch.setattr(paths_module, "normalize_project_glob", counted_glob)
    monkeypatch.setattr(paths_module, "normalize_project_path", recorded_path)

    async def scenario() -> None:
        reader = _SnapshotReader(snapshot)
        tools = await create_tools(
            FilesystemToolsetFactory(), reader, WorkerState(), tmp_path, ["glob"]
        )
        try:
            for pattern in ("**/file049.py", "assets/*.png", "**/*.txt", "pkg00[2-3]/**"):
                calls_before = normalized_globs
                pages: list[tuple[list[dict[str, Any]], int]] = []
                cursor = ""
                while True:
                    page = await tools["glob"](pattern, cursor, 100)
                    pages.append((page["matches"], page["scanned"]))
                    assert page["truncated"] == (page["nextCursor"] is not None)
                    cursor = page["nextCursor"] or ""
                    if not cursor:
                        break
                expected = _reference_pages(paths, pattern, 100)
                assert [scanned for _, scanned in pages] == [scanned for _, scanned in expected]
                assert [[item["path"] for item in matches] for matches, _ in pages] == [
                    page for page, _ in expected
                ]
                for matches, _ in pages:
                    for item in matches:
                        if item["path"] in sizes:
                            assert item == {
                                "path": item["path"],
                                "type": "file",
                                "size": sizes[item["path"]],
                            }
                        elif item["path"] in snapshot.binary_paths:
                            assert item == {"path": item["path"], "type": "binary", "size": None}
                        else:
                            assert item == {"path": item["path"], "type": "directory", "size": None}
                # One normalization per call, never one per scanned path.
                assert normalized_globs - calls_before == len(pages)
            assert matching_threads
            assert threading.get_ident() not in matching_threads

            first = await tools["glob"]("**/file049.py", "", 100)
            reader.snapshot_value = _large_snapshot(digest="changed-snapshot")
            with pytest.raises(FilesystemToolError) as stale:
                await tools["glob"]("**/file049.py", first["nextCursor"], 100)
            assert stale.value.code == "workspace_cursor_invalid"
        finally:
            await tools["glob"].close()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "name,helper",
    [
        ("read_file", "_read_file_window"),
        ("grep", "_scan_grep"),
        ("ls", "_listing_page"),
        ("glob", "_listing_page"),
    ],
)
def test_cancelled_filesystem_scan_waits_for_owned_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, helper: str
) -> None:
    async def scenario() -> None:
        tools = await create_tools(
            FilesystemToolsetFactory(), _FixedReader("one\ntwo\n"), WorkerState(), tmp_path, [name]
        )
        entered = threading.Event()
        release = threading.Event()
        original = getattr(filesystem_module, helper)

        def delayed(*args: Any) -> Any:
            entered.set()
            if not release.wait(5):
                raise AssertionError("filesystem scan thread was not released")
            return original(*args)

        try:
            with monkeypatch.context() as patch:
                patch.setattr(filesystem_module, helper, delayed)
                call = {
                    "read_file": lambda: tools["read_file"]("big.txt"),
                    "grep": lambda: tools["grep"](pattern="one", regex=False),
                    "ls": lambda: tools["ls"](""),
                    "glob": lambda: tools["glob"]("**/*"),
                }[name]()
                task = asyncio.create_task(call)
                assert await asyncio.to_thread(entered.wait, 2)
                task.cancel()
                task.cancel()
                await asyncio.sleep(0.02)
                assert not task.done()
                release.set()
                with pytest.raises(asyncio.CancelledError):
                    await task
        finally:
            release.set()
            await tools[name].close()

    asyncio.run(scenario())


class _FixedReader:
    def __init__(self, text: str) -> None:
        self._text = text

    async def read_text(self, path: str) -> str:
        assert path == "big.txt"
        return self._text

    async def snapshot(self) -> WorkspaceSnapshot:
        return WorkspaceSnapshot(
            directories=(),
            files=(WorkspaceTextFile(path="big.txt", text=self._text, size=len(self._text)),),
            binary_paths=(),
            digest="fixed-snapshot",
        )


class _SnapshotReader:
    def __init__(self, snapshot: WorkspaceSnapshot) -> None:
        self.snapshot_value = snapshot

    async def read_text(self, path: str) -> str:
        raise AssertionError(f"listing must not read {path}")

    async def snapshot(self) -> WorkspaceSnapshot:
        return self.snapshot_value


@pytest.mark.parametrize(
    ("name", "query", "key"), [("ls", "docs", "entries"), ("glob", "docs/*.md", "matches")]
)
def test_listing_full_page_skips_unrelated_tail_within_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, query: str, key: str
) -> None:
    async def scenario() -> None:
        for count in (10, 11):
            paths = [f"docs/{index:02}.md" for index in range(count)]
            reader = _SnapshotReader(
                WorkspaceSnapshot(
                    directories=("docs",),
                    binary_paths=(),
                    digest="snapshot",
                    files=tuple(WorkspaceTextFile(path, "hit", 3) for path in [*paths, "other.py"]),
                )
            )
            tools = await create_tools(
                FilesystemToolsetFactory(), reader, WorkerState(), tmp_path, [name]
            )
            first = await tools[name](query, "", 10)
            assert [item["path"] for item in first[key]] == paths[:10]
            assert first["truncated"] == (count == 11)
            assert first["scanned"] == 12
            if count == 10:
                assert first["nextCursor"] is None
            else:
                second = await tools[name](query, first["nextCursor"], 10)
                assert [item["path"] for item in second[key]] == paths[10:]
                assert second["nextCursor"] is None
        monkeypatch.setattr(filesystem_module, "MAX_SCAN_PATHS", 11)
        limited = await tools[name](query, "", 10)
        assert limited["scanned"] == 11 and limited["truncated"]
        tail = await tools[name](query, limited["nextCursor"], 10)
        assert [item["path"] for item in tail[key]] == ["docs/10.md"]
        assert tail["nextCursor"] is None

    asyncio.run(scenario())


def _large_snapshot(digest: str = "large-snapshot") -> WorkspaceSnapshot:
    packages = [f"pkg{package:03d}" for package in range(40)]
    modules = [f"{package}/mod{module:02d}" for package in packages for module in range(10)]
    files = [
        WorkspaceTextFile(path=f"{module}/file{index:03d}.py", text="x" * index, size=index)
        for module in modules
        for index in range(50)
    ]
    files.append(WorkspaceTextFile(path="zz/last.txt", text="last", size=4))
    return WorkspaceSnapshot(
        directories=tuple(sorted(["assets", "zz", *packages, *modules])),
        files=tuple(sorted(files, key=lambda file: file.path)),
        binary_paths=tuple(f"assets/image{index:03d}.png" for index in range(200)),
        digest=digest,
    )


def _reference_pages(paths: list[str], pattern: str, limit: int) -> list[tuple[list[str], int]]:
    """Pages of a bounded sorted scan, with per-path reference matching."""

    pages: list[tuple[list[str], int]] = []
    index = 0
    while True:
        window = paths[index : index + filesystem_module.MAX_SCAN_PATHS]
        hits = [i for i, path in enumerate(window) if reference_glob_matches(path, pattern)]
        page = [window[i] for i in hits[:limit]]
        if len(hits) > limit:
            pages.append((page, hits[limit] + 1))
            index += hits[limit]
        else:
            pages.append((page, len(window)))
            index += len(window)
        if index >= len(paths):
            return pages


async def workspace(mode: str, name: str) -> DirectWorkspaceSession:
    provider = MemoryWorkspaceProvider(
        WorkspaceSettings(storage="memory", limits=workspace_limits())
    )
    storage = await provider.create(name)
    arguments = dict(
        storage=storage,
        limits=workspace_limits(),
        directories={"src", "src/nested", "docs", "empty"},
        text_files={
            "root.py": f"needle {SECRET_PATTERN}\n",
            "src/a.py": "first\nneedle here\n",
            "src/nested/b.py": "form\x0cfeed\u2028sep\nNEEDLE nested\n",
            "docs/readme.txt": "first\r\nsecond\nlast",
            "long.txt": "x" * (filesystem_module.MAX_READ_BYTES + 100),
        },
        binary_paths={"image.bin"},
    )
    if mode == "overlay":
        return OverlayWorkspaceSession(**arguments)
    return DirectWorkspaceSession(mode="direct", **arguments)


async def create_tools(
    factory: FilesystemToolsetFactory,
    project_workspace: Any,
    state: WorkerState,
    tmp_path: Path,
    selected: list[str],
) -> dict[str, Any]:
    result = await factory.create_selected(
        selected=selected,
        allocation_id="allocation-1",
        run_id="run-1",
        namespace="reader",
        runtime_settings=RuntimeSettings(
            llmGatewayUrl="https://llm.example/v1",
            llmGatewayToken="test-token",
            artifactApiUrl="https://control.example",
            requestTimeoutSeconds=30,
        ),
        workspace=AllocationWorkspace(root=tmp_path, path=tmp_path),
        resources=state.resources,
        project_workspace=project_workspace,
    )
    return dict(result)


def workspace_limits() -> WorkspaceLimits:
    return WorkspaceLimits(
        max_files=100,
        max_expanded_bytes=1 << 20,
        max_managed_text_bytes=1 << 20,
        max_file_bytes=1 << 20,
    )


def test_falsy_values_are_not_fresh_cursors(tmp_path: Path) -> None:
    async def scenario() -> None:
        session = await workspace("overlay", "cursor-types")
        queries = {"glob": {"pattern": "**/*"}, "ls": {}, "grep": {"pattern": "a", "regex": False}}
        tools = await create_tools(
            FilesystemToolsetFactory(),
            session.reader_view(),
            WorkerState(),
            tmp_path,
            list(queries),
        )
        for name, query in queries.items():
            for bad in (False, 0, None, [], {}):
                with pytest.raises(FilesystemToolError, match="cursor_invalid"):
                    await tools[name](cursor=bad, **query)

    asyncio.run(scenario())


def test_grep_does_not_invent_line_end_and_reports_original_columns(tmp_path: Path) -> None:
    async def scenario() -> None:
        session = await workspace("overlay", "long-hits")
        content = "x" * 65532 + "goodyes\n" + "ß" * 700 + "BLUEberry" + "z" * 800 + "\ngood\n"
        await session.write_text("long.txt", content)
        tools = await create_tools(
            FilesystemToolsetFactory(), session.reader_view(), WorkerState(), tmp_path, ["grep"]
        )
        for pattern in ("good$", r"good\b", "good(?!yes)"):
            hits = await tools["grep"](pattern, regex=True, path="long.txt")
            assert hits["incomplete"] and [row["line"] for row in hits["matches"]] == [3]
        literal = await tools["grep"]("good", regex=False, path="long.txt")
        assert literal["matches"][0]["excerpt"].endswith("good")
        for regex in (True, False):
            (hit,) = (
                await tools["grep"]("blueberry", regex=regex, case_sensitive=False, path="long.txt")
            )["matches"]
            assert hit["column"] == 701 and hit["excerptTruncated"]
            assert len(hit["excerpt"]) == 500
            assert hit["excerpt"][701 - hit["excerptStartColumn"] :][:9] == "BLUEberry"

    asyncio.run(scenario())


def test_workspace_glob_and_grep_share_literal_routes_and_extensions(tmp_path: Path) -> None:
    async def scenario() -> None:
        good = ["app/[id]/a.ts", "app/[id]/b.tsx"]
        paths = [*good, "app/d/a.ts", "app/[id]/c.js"]
        reader = _SnapshotReader(
            WorkspaceSnapshot(
                directories=("app", "app/[id]", "app/d"),
                binary_paths=(),
                digest="snapshot",
                files=tuple(WorkspaceTextFile(path, "hit", 3) for path in paths),
            )
        )
        tools = await create_tools(
            FilesystemToolsetFactory(), reader, WorkerState(), tmp_path, ["glob", "grep"]
        )
        pattern = "app/[id]/*.{ts,tsx}"
        listed = await tools["glob"](pattern)
        found = await tools["grep"]("hit", regex=False, glob=pattern)
        assert [row["path"] for row in listed["matches"]] == good
        assert [row["path"] for row in found["matches"]] == good
        await tools["glob"].close()

    asyncio.run(scenario())
