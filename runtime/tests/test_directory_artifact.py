from __future__ import annotations

import asyncio
import io
import os
import zipfile
from contextlib import asynccontextmanager
from types import SimpleNamespace

import grpc
import pytest
from fakes.worker_state import WorkerState
from test_projectfs_zip import archive, settings, workspace_inputs
from test_run_artifacts_toolset import FakeArtifactClient, create_tools, local_source

import contractor_runtime.toolsets.run_artifacts.tools as run_artifacts
from contractor_runtime.artifacts import ArtifactAPIError
from contractor_runtime.core.input_errors import ToolInputError
from contractor_runtime.projectfs import (
    LocalWorkspaceProvider,
    MemoryWorkspaceProvider,
    hydrate_workspace,
)
from contractor_runtime.projectfs.local_io import RootedLocalFilesystem
from contractor_runtime.toolsets.common.artifact_visibility import ModelArtifactAccessError
from contractor_runtime.worker.function_tools import ContractorFunctionTool

TOOL = "write_directory_artifact"


async def directory_tool(source, client, state=None):
    tools = await create_tools(
        run_artifacts.RunArtifactsToolsetFactory(lambda *_: client),
        state or WorkerState(),
        [TOOL],
        source=source,
    )
    assert list(tools) == [TOOL]
    return tools[TOOL]


@asynccontextmanager
async def prepared(data, root=None, mode="direct"):
    provider = (
        MemoryWorkspaceProvider(settings("memory"))
        if root is None
        else LocalWorkspaceProvider(settings("local", root))
    )
    spec, reader = workspace_inputs([("source", "", data)])
    spec.mode = mode
    session = await hydrate_workspace(
        provider=provider,
        spec=spec,
        artifact_reader=reader,
        allocation_id="allocation-directory",
        timeout_seconds=5,
    )
    try:
        yield session
    finally:
        await session.close()
        await provider.cleanup(session.storage)


def test_directory_schema_and_binary_round_trip(tmp_path, monkeypatch):
    async def scenario():
        client = FakeArtifactClient()
        state = WorkerState()
        data = b"\xff\x00private member\r\n"
        async with local_source(tmp_path) as (source, root):
            folder = root / "proofs"
            (folder / "sub").mkdir(parents=True)
            (folder / "empty").mkdir()
            (folder / "sub/proof.bin").write_bytes(data)
            (folder / ".notes").write_bytes(b"")
            (root / "outside").symlink_to(folder)
            write = await directory_tool(source, client, state)
            tool = ContractorFunctionTool(write, logical_invocation_id=lambda _: "logical")
            schema = tool._get_declaration().parameters_json_schema
            args = dict(name="bundle", source_path="proofs")
            assert set(schema["properties"]) == set(schema["required"]) == set(args)
            for extra in (
                {"namespace": "other"},
                {"projectMaterial": True},
                {"text": "a"},
                {"media_type": "text/plain"},
                {"expected_revision": "r1"},
            ):
                with pytest.raises(ToolInputError, match="undeclared field"):
                    await tool.run_async(
                        args=args | extra, tool_context=SimpleNamespace(invocation_id="sdk")
                    )
            assert client.write_calls == 0
            result = await write(**args)
            assert set(result) == {"name", "revision", "mediaType", "size"}
            assert result["name"] == "bundle" and result["revision"] == "revision-write"
            assert (
                state.resources.selected_versions.current("builder", "bundle").revision
                == result["revision"]
            )
            payload = client.written_data
            assert result["size"] == len(payload) and result["mediaType"] == "application/zip"
            assert client.write_expected_revision is None
            assert "private member" not in repr(state.metrics)
            with zipfile.ZipFile(io.BytesIO(payload)) as saved:
                assert saved.namelist() == [".notes", "empty/", "sub/", "sub/proof.bin"]
                assert saved.read("sub/proof.bin") == data
            # The payload bound includes the ZIP directory and footer.
            monkeypatch.setattr(
                run_artifacts, "artifact_payload_max_bytes", lambda: len(payload) - 1
            )
            with pytest.raises(ToolInputError, match="workspace_limit_exceeded"):
                await write(**args)
            assert client.write_calls == 1
            monkeypatch.setattr(run_artifacts, "artifact_payload_max_bytes", lambda: len(payload))
            await write(**args)
            assert client.write_expected_revision == result["revision"]
            assert client.written_data == payload
            client.write_error = ArtifactAPIError(
                grpc.StatusCode.FAILED_PRECONDITION, "artifact_conflict", False
            )
            with pytest.raises(ArtifactAPIError, match="artifact_conflict"):
                await write(**args)
            assert client.write_calls == 3
        async with prepared(payload, tmp_path / "restored") as restored:
            assert await restored.read_bytes("sub/proof.bin") == data
            assert await restored.read_bytes(".notes") == b""
            assert "empty" in (await restored.snapshot()).directories

    asyncio.run(scenario())


def test_directory_equal_local_memory_overlay_and_no_opaque_omissions(tmp_path):
    async def scenario():
        files = {f"out/{i}.lean": f"-- π {i}\r\n".encode() for i in reversed(range(90))}
        data = archive(files | {"outside/ignored": b"\x00", "out2/ignored": b"other"})
        versions = []
        for root, mode in [(None, "direct"), (None, "overlay"), (tmp_path / "local", "direct")]:
            async with prepared(data, root, mode) as workspace:
                client = FakeArtifactClient()
                write = await directory_tool(workspace.reader_view(), client)
                await write("proofs", "out")
                versions.append(client.written_data)
                if root is None:
                    with pytest.raises(ToolInputError, match="binary_file_unsupported"):
                        await write("bad", "outside")
                    assert client.write_calls == 1
        assert versions[0] == versions[1] == versions[2]
        with zipfile.ZipFile(io.BytesIO(versions[0])) as saved:
            assert {"out/" + path: saved.read(path) for path in saved.namelist()} == files

    asyncio.run(scenario())


def test_directory_rejects_bad_sources_and_destinations_before_publication(tmp_path):
    async def scenario():
        client = FakeArtifactClient()
        without_workspace = await directory_tool(None, client)
        with pytest.raises(ToolInputError, match="workspace"):
            await without_workspace("result", "proofs")
        async with local_source(tmp_path) as (source, root):
            folder = root / "out"
            folder.mkdir()
            (folder / "empty").mkdir()
            write = await directory_tool(source, client)
            for path in [
                "",
                ".",
                "..",
                "/workspace/out",
                "out/../out",
                "missing",
                "report.json",
                "out",
            ]:
                with pytest.raises(ToolInputError, match="source_path"):
                    await write("result", path)
            with pytest.raises(ToolInputError, match="Invalid name"):
                await write("invalid/name", "missing")
            with pytest.raises(ModelArtifactAccessError):
                await write("memory.private", "out")
            (folder / "ok").write_text("ok")
            leaf = folder / "bad"
            for make in [
                lambda: leaf.symlink_to(root / "report.json"),
                lambda: leaf.hardlink_to(root / "report.json"),
                lambda: os.mkfifo(leaf),
                lambda: leaf.write_bytes(b"x" * 1025),
            ]:
                make()
                with pytest.raises(ToolInputError, match="source_path"):
                    await write("result", "out")
                leaf.unlink()
            for index in range(98):
                (folder / str(index)).touch()
            with pytest.raises(ToolInputError, match="workspace_limit_exceeded"):
                await write("result", "out")
        assert client.write_calls == 0

    asyncio.run(scenario())


def test_directory_rejects_concurrent_changes(tmp_path, monkeypatch):
    async def scenario():
        async with local_source(tmp_path) as (source, root):
            folder = root / "out"
            folder.mkdir()
            (folder / "a").write_bytes(b"first")
            read = RootedLocalFilesystem._read

            def changed(*args, **kwargs):
                data = read(*args, **kwargs)
                (folder / "b").write_bytes(b"second")
                return data

            monkeypatch.setattr(RootedLocalFilesystem, "_read", changed)
            client = FakeArtifactClient()
            write = await directory_tool(source, client)
            with pytest.raises(ToolInputError, match="workspace_unavailable"):
                await write("result", "out")
            assert client.write_calls == 0

    asyncio.run(scenario())


def test_directory_worker_result_uses_internal_receipt(tmp_path):
    from datetime import UTC, datetime, timedelta

    from test_adk_runtime import FakeArtifactClient as ObservingClient
    from test_adk_runtime import (
        create_runtime,
        scripted_model,
        stage_request,
        terminal_text,
        tool_call,
    )

    async def scenario():
        client = ObservingClient()
        state = WorkerState()
        async with local_source(tmp_path) as (source, root):
            (root / "out").mkdir()
            (root / "out/result.txt").write_text("private member")
            write = await directory_tool(source, client, state)
            model = scripted_model(
                [
                    tool_call(TOOL, {"name": "report", "source_path": "out"}, call_id="save"),
                    terminal_text("Saved the folder."),
                ]
            )
            runtime = await create_runtime(tmp_path, state, {TOOL: write}, model)
            try:
                request = stage_request()
                request.parameters = {}
                request.instructions = "Save out as report."
                response = await runtime.invoke(request)
                assert response.result is not None
                ref = response.result.artifacts["report"]
                assert (ref.namespace, ref.name, ref.revision) == ("builder", "report", "write-r1")
                assert len(model.requests) == 2
                assert "private member" not in repr(model.requests)
                assert "projectMaterial" not in repr(model.requests)
            finally:
                await runtime.finalize(datetime.now(UTC) + timedelta(seconds=1))

    asyncio.run(scenario())
