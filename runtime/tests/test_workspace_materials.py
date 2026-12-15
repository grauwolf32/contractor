"""Private material mounts through the real workspace, tool and image owners."""

import asyncio
import hashlib
import json
from pathlib import Path

import pytest
from document_write_faults import FaultInjectingArtifactClient
from fakes.worker_state import WorkerState
from test_artifact_images import picture
from test_filesystem_toolset import create_tools
from test_openapi_toolset import MemoryArtifactClient
from test_projectfs_zip import (
    NOW,
    REVISION,
    FakeArtifactReader,
    archive,
    settings,
    workspace_inputs,
)

from contractor_runtime.artifacts import ArtifactValue
from contractor_runtime.contracts.artifacts import ArtifactMetadataResult, ArtifactRef
from contractor_runtime.contracts.base import API_VERSION
from contractor_runtime.contracts.workspace import AllocationWorkspaceFile, AllocationWorkspaceState
from contractor_runtime.core.input_errors import ToolInputError
from contractor_runtime.llm.image_parts import ARTIFACT_IMAGE_PART, image_result_metadata
from contractor_runtime.projectfs import (
    LocalWorkspaceProvider,
    MemoryWorkspaceProvider,
    WorkspacePreparationError,
    hydrate_workspace,
)
from contractor_runtime.projectfs.config import WorkspaceLimits
from contractor_runtime.projectfs.overlay import WORKSPACE_OVERLAY_MEDIA_TYPE
from contractor_runtime.toolsets.common.filesystem_errors import FilesystemToolError
from contractor_runtime.toolsets.filesystem.tools import FilesystemToolsetFactory

REPORT = ".materials/dependencies.md"
IMAGE = ".materials/diagram.png"


class MaterialReader(FakeArtifactReader):
    async def read_artifact_metadata(self, ref):
        value = await super().read_artifact(ref)
        return ArtifactMetadataResult(
            apiVersion=API_VERSION,
            artifact=ref,
            contentCacheKey="private",
            mediaType=value.media_type,
            size=len(value.data),
        )

    async def read_artifact(self, ref, *, max_bytes=None):
        value = await super().read_artifact(ref)
        if ref.name not in {"source", "state", "selection", "selection2"}:
            assert max_bytes == max(len(value.data), 1)
        return value


def inputs(
    source=None, *, mode="overlay", report=b"reference text", media="text/markdown", png=None
):
    spec, reader = workspace_inputs([("source", "", archive(source or {"app.py": b"code"}))])
    files = []
    for name, target, mt, payload in [
        ("report", REPORT, media, report),
        ("diagram", IMAGE, "image/png", png),
    ]:
        ref = ArtifactRef(namespace="inputs", name=name, revision=REVISION)
        if payload is not None:
            reader.values[("inputs", name, REVISION)] = ArtifactValue(ref, mt, payload, NOW, NOW)
        files.append(
            AllocationWorkspaceFile(
                target=target, **({"artifact": ref} if payload is not None else {})
            )
        )
    return spec.model_copy(update={"mode": mode, "files": files}), MaterialReader(reader.values)


@pytest.mark.parametrize("storage", ["local", "memory"])
@pytest.mark.parametrize("mode", ["direct", "overlay"])
def test_reference_tools_only_see_exact_mounts(storage, mode, tmp_path: Path):
    async def scenario():
        provider = (
            LocalWorkspaceProvider(settings("local", tmp_path / "local"))
            if storage == "local"
            else MemoryWorkspaceProvider(settings("memory"))
        )
        data = picture()
        spec, reader = inputs(mode=mode, png=data)
        state = WorkerState()
        for attempt in range(2):
            session = await hydrate_workspace(
                provider=provider,
                spec=spec,
                artifact_reader=reader,
                allocation_id=f"workspace-files-{attempt}",
                timeout_seconds=5,
            )
            view = session.filesystem_view()
            tools = await create_tools(
                FilesystemToolsetFactory(),
                view,
                state,
                tmp_path,
                ["ls", "glob", "read_file", "grep", "view_image"],
            )
            assert {x["path"] for x in (await tools["ls"](".materials"))["entries"]} == {
                REPORT,
                IMAGE,
            }
            assert len((await tools["glob"](".materials/*"))["matches"]) == 2
            page = await tools["read_file"](REPORT)
            assert "reference text" in json.dumps(page)
            assert not tools["read_file"].contractor_observation({"path": REPORT}, page).read
            listing = await tools["glob"]("**/*")
            assert tools["glob"].contractor_observation({}, listing).discovered == ("app.py",)
            assert (await tools["grep"]("reference", False))["matches"][0]["path"] == REPORT
            with pytest.raises(FilesystemToolError, match="binary_file_unsupported"):
                await tools["read_file"](IMAGE)
            assert await session.reader_view().file_paths() == {"app.py"}
            assert set((await session.observation_metadata()).managed_text_paths) == {"app.py"}
            if mode == "overlay":
                assert [entry.path for entry in await session.source_files()] == ["app.py"]
                bundle = await session.prepare_export()
                assert b".materials" not in bundle.state and not bundle.diff
                assert not await session.rollback_changes()
            if storage == "local":
                assert not (Path(session.storage.root) / "run_workdir" / REPORT).exists()
            state.resources.image_input.supports_images = False
            unavailable = await tools["view_image"](IMAGE)
            assert (
                unavailable["imageDelivery"] == "unavailable"
                and ARTIFACT_IMAGE_PART not in unavailable
            )
            state.resources.image_input.supports_images = True
            image = await tools["view_image"](IMAGE)
            assert image[ARTIFACT_IMAGE_PART].inline_data.data == data
            assert image_result_metadata(image, replay=True)["imageDelivery"] == "reread_required"
            assert state.resources.image_input.pending == 0
            await session.close()
            assert not session.materials
            with pytest.raises(FilesystemToolError):
                await tools["view_image"](IMAGE)
            await provider.cleanup(session.storage)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"source": {REPORT: b"collision"}},
        {"source": {IMAGE: b"absent input collision"}},
        {"source": {".materials": b"parent file"}},
        {"report": b"bad\x00text"},
        {"report": b"\xff"},
        {"png": b"not png"},
        {"media": "application/zip"},
    ],
)
def test_bad_files_abort_before_worker_and_cleanup(tmp_path, kwargs):
    async def scenario():
        root = tmp_path / "local"
        provider = LocalWorkspaceProvider(settings("local", root))
        spec, reader = inputs(**kwargs)
        with pytest.raises(WorkspacePreparationError, match="workspace_source_invalid"):
            await hydrate_workspace(
                provider=provider,
                spec=spec,
                artifact_reader=reader,
                allocation_id="invalid",
                timeout_seconds=5,
            )
        assert not list(root.iterdir())

    asyncio.run(scenario())


def test_32_files_and_optional_absence_obey_combined_budgets():
    async def scenario():
        spec, reader = inputs(report=None)
        for i in range(30):
            ref = ArtifactRef(namespace="inputs", name=f"file-{i}", revision=REVISION)
            reader.values[("inputs", ref.name, REVISION)] = ArtifactValue(
                ref, "text/plain", b"1234", NOW, NOW
            )
            spec.files.append(AllocationWorkspaceFile(artifact=ref, target=f".materials/{i}.txt"))

        async def open_files(max_files=32, max_expanded=124, max_text=124):
            limits = WorkspaceLimits(max_files, max_expanded, max_text, 4)
            provider = MemoryWorkspaceProvider(settings("memory", limits=limits))
            session = await hydrate_workspace(
                provider=provider,
                spec=spec,
                artifact_reader=reader,
                allocation_id="files",
                timeout_seconds=5,
            )
            assert len(session.materials) == 30 and REPORT not in session.materials
            await session.close()
            await provider.cleanup(session.storage)

        await open_files()
        for kwargs in [{"max_files": 31}, {"max_expanded": 123}, {"max_text": 123}]:
            with pytest.raises(WorkspacePreparationError, match="workspace_capacity_exceeded"):
                await open_files(**kwargs)

    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["direct", "overlay"])
def test_imported_overlay_cannot_fill_a_reserved_absent_target(mode):
    async def scenario():
        spec, reader = inputs(report=None)
        provider = MemoryWorkspaceProvider(settings("memory"))

        async def open_session(workspace):
            return await hydrate_workspace(
                provider=provider,
                spec=workspace,
                artifact_reader=reader,
                allocation_id="checkpoint",
                timeout_seconds=5,
            )

        first = await open_session(spec.model_copy(update={"files": None}))
        await first.make_directory(".materials")
        await first.write_text(REPORT, "not the selected report")
        exported = await first.prepare_export()
        await first.close()
        await provider.cleanup(first.storage)
        state = ArtifactRef(namespace="inputs", name="state", revision=REVISION)
        reader.values[("inputs", "state", REVISION)] = ArtifactValue(
            state, WORKSPACE_OVERLAY_MEDIA_TYPE, exported.state, NOW, NOW
        )
        spec = spec.model_copy(
            update={"mode": mode, "state": AllocationWorkspaceState(artifact=state)}
        )
        with pytest.raises(WorkspacePreparationError, match="workspace_source_invalid"):
            await open_session(spec)

    asyncio.run(scenario())


@pytest.mark.parametrize("storage", ["local", "memory"])
def test_exact_material_failure_and_cancellation_release_allocation(storage, tmp_path):
    async def scenario():
        root = tmp_path / "local"
        provider = (
            LocalWorkspaceProvider(settings("local", root))
            if storage == "local"
            else MemoryWorkspaceProvider(settings("memory"))
        )
        spec, reader = inputs()

        async def prepare():
            return await hydrate_workspace(
                provider=provider,
                spec=spec,
                artifact_reader=reader,
                allocation_id="private-input",
                timeout_seconds=5,
            )

        key = ("inputs", "report", REVISION)
        report = reader.values.pop(key)
        latest = ArtifactRef(namespace="inputs", name="report", revision="different")
        reader.values[("inputs", "report", "different")] = ArtifactValue(
            latest, "text/markdown", b"newer", NOW, NOW
        )
        with pytest.raises(WorkspacePreparationError, match="workspace_source_unavailable"):
            await prepare()
        reader.values[key] = reader.values[("inputs", "report", "different")]
        with pytest.raises(WorkspacePreparationError, match="workspace_source_invalid"):
            await prepare()
        reader.values[key] = report
        started = asyncio.Event()
        joined = asyncio.Event()
        original = reader.read_artifact_metadata

        async def block(ref):
            started.set()
            try:
                await asyncio.Future()
            finally:
                joined.set()

        reader.read_artifact_metadata = block
        pending = asyncio.create_task(prepare())
        await started.wait()
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert joined.is_set()
        if storage == "local":
            assert not list(root.iterdir())
        reader.read_artifact_metadata = original
        session = await prepare()
        assert await session.filesystem_view().read_text(REPORT) == "reference text"
        await session.close()
        await provider.cleanup(session.storage)

    asyncio.run(scenario())


def selected_inputs(count=1):
    spec, reader = inputs()
    entries = []
    for i in range(count):
        ref = ArtifactRef(namespace="material-inputs", name=f"material-{i:064x}", revision=REVISION)
        data = f"selected member {i}".encode()
        reader.values[(ref.namespace, ref.name, REVISION)] = ArtifactValue(
            ref, "text/plain", data, NOW, NOW
        )
        entries.append(
            dict(
                scope_kind="run",
                scope_id="run-1",
                ref=ref.model_dump(),
                digest="sha256:" + hashlib.sha256(data).hexdigest(),
                media_type="text/plain",
                size_bytes=len(data),
            )
        )
    group = ArtifactRef(namespace="inputs", name="selection", revision=REVISION)
    spec = spec.model_copy(
        update={"sources": [], "sets": [AllocationWorkspaceFile(artifact=group, target="refs")]}
    )

    def store():
        raw = json.dumps({"schema": "contractor.material-set.v1", "materials": entries}).encode()
        reader.values[("inputs", "selection", REVISION)] = ArtifactValue(
            group, "application/json", raw, NOW, NOW
        )

    store()
    return spec, reader, entries, store


@pytest.mark.parametrize(
    "problem",
    ["run", "scope", "name", "digest", "media", "size", "duplicate", "aggregate", "overlap"],
)
def test_bad_material_set_fails_whole_preparation(problem):
    async def scenario():
        spec, reader, items, store = selected_inputs(17 if problem == "aggregate" else 1)
        if problem == "run":
            items[0]["scope_id"] = "another"
        elif problem == "scope":
            items[0]["scope_kind"] = "project"
        elif problem == "name":
            items[0]["ref"]["name"] = "other"
        elif problem == "digest":
            items[0]["digest"] = "sha256:" + "0" * 64
        elif problem == "media":
            items[0]["media_type"] = "text/markdown"
        elif problem == "size":
            items[0]["size_bytes"] = 0
        elif problem == "duplicate":
            items.append(items[0])
        elif problem == "aggregate":
            spec.sets.append(spec.sets[0].model_copy(update={"target": "refs2"}))
        elif problem == "overlap":
            spec.files[0] = spec.files[0].model_copy(update={"target": "refs"})
        store()
        with pytest.raises(WorkspacePreparationError, match="workspace_source_invalid"):
            await hydrate_workspace(
                provider=MemoryWorkspaceProvider(settings("memory")),
                spec=spec,
                artifact_reader=reader,
                run_id="run-1",
                namespace="builder",
                allocation_id="invalid",
                timeout_seconds=5,
            )

    asyncio.run(scenario())


@pytest.mark.parametrize("target", ["/".join(["x"] * 31), "я" * 472 + "a"])
def test_material_set_member_fits_full_target(target):
    async def scenario():
        spec, reader, items, store = selected_inputs()
        spec.sets[0] = AllocationWorkspaceFile(artifact=spec.sets[0].artifact, target=target)
        name = items[0]["ref"]["name"]
        items[0]["media_type"] = "application/json"
        key = ("material-inputs", name, REVISION)
        old = reader.values[key]
        reader.values[key] = ArtifactValue(old.artifact, "application/json", old.data, NOW, NOW)
        store()
        provider = MemoryWorkspaceProvider(settings("memory"))
        session = await hydrate_workspace(
            provider=provider,
            spec=spec,
            artifact_reader=reader,
            run_id="run-1",
            allocation_id="full-target",
            timeout_seconds=5,
        )
        try:
            path = f"{target}/{name}.json"
            assert await session.filesystem_view().read_text(path) == old.data.decode()
        finally:
            await session.close()
            await provider.cleanup(session.storage)

    asyncio.run(scenario())


def test_no_zip_save_and_resume_exact_material(tmp_path):
    class Store(MemoryArtifactClient):
        async def read_artifact_metadata(self, ref):
            value = await self.read_artifact(ref)
            return ArtifactMetadataResult(
                apiVersion=API_VERSION,
                artifact=value.artifact,
                contentCacheKey="private",
                mediaType=value.media_type,
                size=len(value.data),
            )

    async def scenario():
        spec, reader, _, _ = selected_inputs(32)
        spec.files[0] = spec.files[0].model_copy(update={"output": "revised"})
        client = FaultInjectingArtifactClient(Store())
        original = reader.read_artifact_metadata

        async def metadata(ref):
            if ref.namespace == "builder":
                return await client.read_artifact_metadata(ref)
            return await original(ref)

        reader.read_artifact_metadata = metadata
        read = reader.read_artifact

        async def artifact(ref, *, max_bytes):
            if ref.namespace == "builder":
                return await client.read_artifact(ref, max_bytes=max_bytes)
            return await read(ref, max_bytes=max_bytes)

        reader.read_artifact = artifact
        provider = MemoryWorkspaceProvider(settings("memory"))
        for attempt in range(2):
            session = await hydrate_workspace(
                provider=provider,
                spec=spec,
                artifact_reader=reader,
                run_id="run-1",
                namespace="builder",
                allocation_id=f"materials-{attempt}",
                timeout_seconds=5,
            )
            view = session.filesystem_view()
            state = WorkerState()
            tools = await create_tools(
                FilesystemToolsetFactory(lambda *_: client),
                view,
                state,
                tmp_path,
                ["ls", "read_file", "save_file"],
            )
            entries = (await tools["ls"]("refs"))["entries"]
            assert len(entries) == 32
            assert await view.read_text(entries[0]["path"]) == "selected member 0"
            assert not await session.reader_view().file_paths()
            versions = state.resources.selected_versions
            versions.begin_response()
            if attempt == 0:
                assert await view.read_text(REPORT) == "reference text"
                for path, text in [
                    (entries[0]["path"], "replace"),
                    ("other", "no"),
                    (REPORT, "a\x00b"),
                    (REPORT, "a" * (view.max_file_bytes + 1)),
                ]:
                    with pytest.raises(ToolInputError):
                        await tools["save_file"](path, text)
                assert not client.attempts
                before = await view.snapshot()
                client.failure = "lost_transport"
                saved = await tools["save_file"](REPORT, "новое")
                assert saved["size"] == len("новое".encode())
                assert await view.read_text(REPORT) == "новое"
                assert (await view.snapshot()).digest != before.digest
                assert client.write_count == 1
                attempts = len(client.attempts)
                with pytest.raises(ToolInputError) as sibling:
                    await tools["save_file"](REPORT, "stale sibling")
                assert sibling.value.code == "document_changed"
                assert len(client.attempts) == attempts
                assert await view.read_text(REPORT) == "новое"
                assert client.bindings[("builder", "revised")].data == "новое".encode()
                versions.begin_response()
                await tools["save_file"](REPORT, "revision two")
                assert client.attempts[-1][-1] == saved["artifact"]["revision"]
                assert client.bindings[("builder", "revised")].media_type == "text/markdown"
            else:
                assert await view.read_text(REPORT) == "revision two"
                resumed = view.outputs[REPORT].ref
                await tools["save_file"](REPORT, "revision three")
                assert client.attempts[-1][-1] == resumed.revision
                with pytest.raises(ToolInputError) as sibling:
                    await tools["save_file"](REPORT, "stale after resume")
                assert sibling.value.code == "document_changed"
                versions.begin_response()
                client.failure = "conflict"
                with pytest.raises(ToolInputError) as err:
                    await tools["save_file"](REPORT, "stale")
                assert err.value.code == "document_changed"
                assert await view.read_text(REPORT) == "revision three"
                assert client.bindings[("builder", "revised")].data == client.concurrent_data
            await session.close()
            await provider.cleanup(session.storage)
            assert not view.outputs

    asyncio.run(scenario())
