from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fakes.model import text_result, tool_call
from fakes.worker_state import WorkerState
from test_adk_runtime import FeedbackModel, create_runtime, stage_request
from test_projectfs_zip import archive, settings, workspace_inputs

from contractor_runtime.contracts.settings import RuntimeSettings
from contractor_runtime.core.lines import newline_style, split_lines
from contractor_runtime.factories import built_in_factories
from contractor_runtime.projectfs import (
    LocalWorkspaceProvider,
    MemoryWorkspaceProvider,
    hydrate_workspace,
)
from contractor_runtime.toolsets.common.filesystem_errors import FilesystemToolError
from contractor_runtime.toolsets.edit_files.tools import EditFilesToolsetFactory
from contractor_runtime.workspace import AllocationWorkspace

SECRET_CONTENT = "recognizable-edit-content-secret"


def test_factory_constructs_only_selected_writer_tools(tmp_path: Path) -> None:
    async def scenario() -> None:
        session, provider = await hydrated_workspace(tmp_path, "memory", "direct", "factory")
        view = session.writer_view()
        assert not hasattr(view, "storage")
        selected = await make_tools(tmp_path, view, WorkerState(), ["write_file", "edit"])
        assert set(selected) == {"write_file", "edit"}
        with pytest.raises(ValueError, match="unknown selected tools"):
            await make_tools(tmp_path, view, WorkerState(), ["shell"])
        with pytest.raises(FilesystemToolError, match="workspace_required"):
            await make_tools(tmp_path, None, WorkerState(), ["write_file"])
        await provider.cleanup(session.storage)

    asyncio.run(scenario())
    assert built_in_factories(tmp_path).toolsets["edit-files@1"].exported_tools == {
        "write_file",
        "append_file",
        "mkdir",
        "rm",
        "cp",
        "mv",
        "insert_line",
        "edit",
        "replace_range",
    }


def test_failed_edits_and_concurrent_updates_leave_no_partial_state(tmp_path: Path) -> None:
    async def scenario() -> None:
        session, provider = await hydrated_workspace(tmp_path, "memory", "overlay", "failures")
        tools = await make_tools(
            tmp_path,
            session.writer_view(),
            WorkerState(),
            sorted(EditFilesToolsetFactory.exported_tools),
        )
        baseline = await session.snapshot()
        for operation in (
            lambda: tools["edit"]("duplicate.txt", "same", "changed"),
            lambda: tools["edit"]("duplicate.txt", "missing", "changed", True),
            lambda: tools["replace_range"]("lf.txt", 4, 2, "bad"),
            lambda: tools["insert_line"]("lf.txt", 999, "bad"),
            lambda: tools["write_file"]("too-large.txt", "x" * (session.limits.max_file_bytes + 1)),
            lambda: tools["mv"]("tree", "tree/child/moved"),
            lambda: tools["rm"]("tree", False),
        ):
            with pytest.raises(FilesystemToolError):
                await operation()
            assert await session.snapshot() == baseline

        for operation in (
            lambda: tools["write_file"]("image.bin", "text"),
            lambda: tools["cp"]("image.bin", "image-copy.bin"),
            lambda: tools["rm"]("image.bin"),
        ):
            with pytest.raises(FilesystemToolError, match="binary"):
                await operation()
            assert await session.snapshot() == baseline

        def cancelled(_: str) -> str:
            raise asyncio.CancelledError

        with pytest.raises(asyncio.CancelledError):
            await session.writer_view().update_text("lf.txt", cancelled)
        assert await session.snapshot() == baseline

        await asyncio.gather(
            tools["append_file"]("lf.txt", "parallel-a"),
            tools["append_file"]("lf.txt", "parallel-b"),
        )
        content = await session.read_text("lf.txt")
        assert content.count("parallel-a") == 1
        assert content.count("parallel-b") == 1
        await provider.cleanup(session.storage)

    asyncio.run(scenario())


def test_split_lines_matches_read_file_line_boundaries() -> None:
    text = "a\x0cb\x0bc\x1cd\x85e\u2028f\u2029g\r\nh\ri\nj"
    assert split_lines(text) == ["a\x0cb\x0bc\x1cd\x85e\u2028f\u2029g", "h", "i", "j"]
    assert split_lines(text, keepends=True) == [
        "a\x0cb\x0bc\x1cd\x85e\u2028f\u2029g\r\n",
        "h\r",
        "i\n",
        "j",
    ]
    assert split_lines("") == []
    assert split_lines("a\n\n") == ["a", ""]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", "\n"),
        ("a", "\n"),
        ("a\nb\r\n", "\n"),
        ("a\r\nb\n", "\r\n"),
        ("a\rb\n", "\r"),
        ("a\r", "\r"),
    ],
)
def test_newline_style_uses_first_line_break(text: str, expected: str) -> None:
    assert newline_style(text) == expected


def test_line_edits_number_lines_like_read_file(tmp_path: Path) -> None:
    async def scenario() -> None:
        session, provider = await hydrated_workspace(tmp_path, "memory", "direct", "lines")
        tools = await make_tools(
            tmp_path,
            session.writer_view(),
            WorkerState(),
            ["write_file", "insert_line", "replace_range"],
        )
        await tools["write_file"]("feed.txt", "a\x0cb\u2028c\nd\ne\n")
        await tools["replace_range"]("feed.txt", 2, 2, "D")
        assert await session.read_text("feed.txt") == "a\x0cb\u2028c\nD\ne\n"
        await tools["insert_line"]("feed.txt", 2, "x")
        assert await session.read_text("feed.txt") == "a\x0cb\u2028c\nx\nD\ne\n"
        with pytest.raises(FilesystemToolError, match="workspace_line_invalid"):
            await tools["replace_range"]("feed.txt", 5, 5, "y")
        await provider.cleanup(session.storage)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "before,operation,after",
    [
        ("a\nb\n", ("replace_range", 2, 2, "x"), "a\nx\n"),
        ("a\r\nb\r\n", ("replace_range", 1, 2, "x"), "x\r\n"),
        ("a\nb", ("replace_range", 2, 2, "x"), "a\nx"),
        ("a\nb\n", ("replace_range", 2, 2, "x\n"), "a\nx\n"),
        ("a\nb\n", ("replace_range", 2, 2, ""), "a\n"),
        ("a\nb", ("insert_line", 3, "c"), "a\nb\nc"),
        ("a\rb", ("insert_line", 3, "c"), "a\rb\rc"),
        ("a\nb\n", ("insert_line", 3, "c"), "a\nb\nc"),
        ("", ("insert_line", 1, "c"), "c"),
        ("a\nb", ("insert_line", 2, "c"), "a\nc\nb"),
    ],
)
def test_line_edits_preserve_line_breaks_at_eof(
    tmp_path: Path, before: str, operation: tuple[Any, ...], after: str
) -> None:
    async def scenario() -> None:
        session, provider = await hydrated_workspace(tmp_path, "memory", "direct", "eof")
        tools = await make_tools(
            tmp_path,
            session.writer_view(),
            WorkerState(),
            ["write_file", "insert_line", "replace_range"],
        )
        await tools["write_file"]("eof.txt", before)
        name, *arguments = operation
        await tools[name]("eof.txt", *arguments)
        assert await session.read_text("eof.txt") == after
        await provider.cleanup(session.storage)

    asyncio.run(scenario())


async def hydrated_workspace(
    tmp_path: Path,
    storage: str,
    mode: str,
    allocation_id: str,
) -> tuple[Any, Any]:
    spec, reader = workspace_inputs(
        [
            (
                "source",
                "",
                archive(
                    {
                        "crlf.txt": b"one\r\ntwo\r\nthree",
                        "lf.txt": f"alpha\nbeta\n{SECRET_CONTENT}\n".encode(),
                        "duplicate.txt": b"same same\n",
                        "tree/child/file.txt": b"tree\n",
                        "empty/": None,
                        "image.bin": b"\x00\xffbinary",
                    }
                ),
            )
        ]
    )
    spec.mode = mode  # type: ignore[assignment]
    provider = (
        LocalWorkspaceProvider(settings("local", tmp_path / f"local-{allocation_id}"))
        if storage == "local"
        else MemoryWorkspaceProvider(settings("memory"))
    )
    session = await hydrate_workspace(
        provider=provider,
        spec=spec,
        artifact_reader=reader,
        allocation_id=allocation_id,
        timeout_seconds=5,
    )
    return session, provider


async def make_tools(
    tmp_path: Path,
    writer: Any,
    state: WorkerState,
    selected: list[str],
) -> dict[str, Any]:
    factory = EditFilesToolsetFactory()
    result = await factory.create_selected(
        selected=selected,
        allocation_id="allocation-edit",
        run_id="run-edit",
        namespace="editor",
        runtime_settings=RuntimeSettings(
            llmGatewayUrl="https://llm.example/v1",
            llmGatewayToken="test-token",
            artifactApiUrl="https://control.example",
            requestTimeoutSeconds=30,
        ),
        workspace=AllocationWorkspace(root=tmp_path, path=tmp_path),
        resources=state.resources,
        project_workspace=writer,
    )
    return dict(result)


@pytest.mark.parametrize(
    ("storage", "mode"), [("memory", "overlay"), ("local", "direct"), ("memory", "direct")]
)
def test_edit_effects_come_from_the_writer(tmp_path: Path, storage: str, mode: str) -> None:
    async def scenario() -> None:
        session, provider = await hydrated_workspace(tmp_path, storage, mode, "effects")
        try:
            tools = await make_tools(
                tmp_path,
                session.writer_view(),
                WorkerState(),
                sorted(EditFilesToolsetFactory.exported_tools),
            )

            async def check(
                name: str, *args: Any, paths: tuple[str, ...] = (), changed: bool = True
            ) -> None:
                result = await tools[name](*args)
                assert result == {"changed": changed}
                assert tools[name].contractor_observation({}, result).modified == paths

            await check("write_file", "cafe\u0301.txt", "ababa", paths=("café.txt",))
            with pytest.raises(FilesystemToolError, match="match_invalid"):
                await tools["edit"]("café.txt", "aba", "X")
            assert await session.read_text("café.txt") == "ababa"
            await check("edit", "café.txt", "aba", "X", True, paths=("café.txt",))
            await check("write_file", "café.txt", "Xba", changed=False)
            await check("edit", "café.txt", "X", "X", changed=False)
            await check("append_file", "café.txt", "", changed=False)
            await check("mkdir", "empty", changed=False)
            await check("rm", "empty")
            await check("write_file", "tree/b", "second", paths=("tree/b",))
            copy = ("copy/b", "copy/child/file.txt")
            moved = ("moved/b", "moved/child/file.txt")
            await check("cp", "tree", "copy", True, paths=copy)
            await check("mv", "copy", "moved", paths=copy + moved)
            await check("rm", "moved", True, paths=moved)
        finally:
            await provider.cleanup(session.storage)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("storage", "mode"), [("memory", "overlay"), ("local", "direct"), ("memory", "direct")]
)
def test_mixed_line_endings_target_only_exact_matches(
    tmp_path: Path, storage: str, mode: str
) -> None:
    async def scenario() -> None:
        session, provider = await hydrated_workspace(tmp_path, storage, mode, "mixed")
        try:
            tools = await make_tools(
                tmp_path,
                session.writer_view(),
                WorkerState(),
                ["write_file", "edit", "replace_range"],
            )
            path = "mixed.txt"
            await tools["write_file"](path, "X\none\r\nX\r\n")
            await tools["edit"](path, "X\r\n", "Y\r\n")
            assert await session.read_text(path) == "X\none\r\nY\r\n"
            assert not (await tools["replace_range"](path, 2, 2, "one"))["changed"]
            assert not (await tools["replace_range"](path, 1, 2, "X\none\r\n"))["changed"]
            await tools["replace_range"](path, 1, 2, "new")
            assert await session.read_text(path) == "new\r\nY\r\n"
            await tools["write_file"](path, "X\r\nX\nX\n")
            with pytest.raises(FilesystemToolError, match="match_invalid"):
                await tools["edit"](path, "X\n", "Y\n")
            await tools["edit"](path, "X\n", "Y\n", True)
            assert await session.read_text(path) == "X\r\nY\nY\n"
            await tools["edit"]("crlf.txt", "one\ntwo", "first\nsecond")
            assert await session.read_text("crlf.txt") == "first\r\nsecond\r\nthree"
        finally:
            await provider.cleanup(session.storage)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("storage", "mode"), [("memory", "overlay"), ("memory", "direct"), ("local", "direct")]
)
def test_worker_corrects_directory_destination(tmp_path: Path, storage: str, mode: str) -> None:
    async def scenario() -> None:
        session, provider = await hydrated_workspace(tmp_path, storage, mode, "transfer")
        state = WorkerState()
        tools = await make_tools(tmp_path, session.writer_view(), state, ["cp", "mv"])
        model = FeedbackModel(
            model="worker-model",
            responses=[
                tool_call(name, {"source": src, "destination": dst}, call_id=f"transfer-{i}")
                for i, (name, src, dst) in enumerate(
                    (
                        ("cp", "crlf.txt", "empty"),
                        ("cp", "crlf.txt", "empty/new.txt"),
                        ("mv", "lf.txt", "empty"),
                        ("mv", "lf.txt", "empty/new.txt"),
                        ("mv", "lf.txt", "empty/moved.txt"),
                        ("cp", "tree", "tree-copy"),
                        ("mv", "duplicate.txt", "missing/file.txt"),
                    )
                )
            ]
            + [text_result("Done")],
        )
        runtime = await create_runtime(tmp_path, state, tools, model, max_model_calls=12)
        try:
            assert (await runtime.invoke(stage_request())).result is not None
            for index in (1, 3, 4, 6, 7):
                error = model.tool_responses[index][-1]["error"]
                assert "destination" in error["message"] and "parent" in error["message"]
                assert "crlf.txt" not in repr(error) and SECRET_CONTENT not in repr(error)
                assert ("recursive=true" in error["message"]) == (index in (1, 6))
            assert await session.read_text("empty/new.txt") == await session.read_text("crlf.txt")
            assert SECRET_CONTENT in await session.read_text("empty/moved.txt")
            assert "lf.txt" not in await session.file_paths()
            assert await session.read_text("duplicate.txt") == "same same\n"
        finally:
            await runtime.finalize(datetime.now(UTC) + timedelta(seconds=5))
            await provider.cleanup(session.storage)

    asyncio.run(scenario())
