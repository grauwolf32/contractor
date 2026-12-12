"""Runtime-owned model write bases keep stale and sibling changes explicit."""

import asyncio
from types import SimpleNamespace

import pytest
from fakes.worker_state import WorkerState
from test_text_artifacts_toolset import MemoryArtifactClient, make_tools

from contractor_runtime.contracts import ArtifactRef
from contractor_runtime.core.input_errors import ToolInputError
from contractor_runtime.toolsets.common.versions import MAX_SELECTED_VERSIONS, SelectedVersions
from contractor_runtime.worker.function_tools import ContractorFunctionTool


def test_write_bases_are_frozen_per_response_and_recovered_only_by_content_reads(tmp_path):
    async def scenario():
        client, state = MemoryArtifactClient(), WorkerState()
        tools = await make_tools(tmp_path, client, state)
        versions = state.resources.selected_versions
        write, read = tools["write_text_artifact"], tools["read_artifact"]
        first = await write("report", "first", "text/plain")
        versions.begin_response()
        second = await write("report", "second", "text/plain")
        with pytest.raises(ValueError, match="CAS"):
            await write("report", "sibling", "text/plain")
        versions.begin_response()
        client.seed("worker-space", "report", "text/plain", b"external")
        with pytest.raises(ValueError, match="CAS"):
            await write("report", "stale", "text/plain")
        assert versions.base("worker-space", "report") == second["artifact"]["revision"]
        assert second["artifact"]["revision"] != first["artifact"]["revision"]
        fresh = await read("worker-space", "report")
        versions.begin_response()
        result = await write("report", "reviewed", "text/plain")
        assert result["artifact"]["revision"] != fresh["artifact"]["revision"]
        tool = ContractorFunctionTool(write, logical_invocation_id=lambda _: "logical")
        assert (
            "expected_revision" not in tool._get_declaration().parameters_json_schema["properties"]
        )
        with pytest.raises(ToolInputError, match="undeclared"):
            await tool.run_async(
                args={
                    "name": "report",
                    "text": "bad",
                    "media_type": "text/plain",
                    "expected_revision": None,
                },
                tool_context=SimpleNamespace(invocation_id="sdk"),
            )
        versions.clear()
        assert versions.base("worker-space", "report") is None
        with pytest.raises(ValueError, match="CAS"):
            await write("report", "new invocation", "text/plain")

    asyncio.run(scenario())


def test_selected_versions_bound_preserves_previously_admitted_bases():
    versions = SelectedVersions()
    for index in range(MAX_SELECTED_VERSIONS):
        versions.observe(ArtifactRef(namespace="worker", name=f"n{index}", revision="r1"))
    with pytest.raises(ToolInputError, match="limit"):
        versions.admit_write(ArtifactRef(namespace="worker", name="overflow"))
    versions.begin_response()
    versions.observe(ArtifactRef(namespace="worker", name="n0", revision="r2"))
    assert versions.base("worker", "n0") == "r1"
    versions.begin_response()
    assert versions.base("worker", "n0") == "r2"


def test_material_selectors_reject_versions_and_discovery_survives_response_boundaries():
    versions = SelectedVersions()
    ref = ArtifactRef(namespace="inputs", name="proof", revision="pinned")
    versions.assign([ref])
    versions.discover_findings([{"findingId": "finding-1", "revision": 3}])
    for _ in range(3):
        versions.begin_response()
        assert versions.resolve({"namespace": "inputs", "name": "proof"}) == ref
        assert versions.finding_revision("finding-1") == 3
    with pytest.raises(ToolInputError, match="namespace/name only"):
        versions.resolve(ref.model_dump())
    with pytest.raises(ToolInputError, match="not selected"):
        versions.resolve({"namespace": "inputs", "name": "unknown"})
    versions.assign([ref, ref.model_copy(update={"revision": "other"})])
    with pytest.raises(ToolInputError, match="Ambiguous"):
        versions.resolve({"namespace": "inputs", "name": "proof"})
    versions.clear()
    with pytest.raises(ToolInputError, match="discovered"):
        versions.finding_revision("finding-1")


@pytest.mark.parametrize(
    "selector",
    [
        {"namespace": "bad namespace", "name": "proof"},
        {"namespace": "inputs", "name": "../proof"},
    ],
)
def test_invalid_material_names_are_tool_input_errors(selector):
    with pytest.raises(ToolInputError, match="namespace/name only"):
        SelectedVersions().resolve(selector)


def test_failed_window_never_selects_an_unseen_revision_even_on_cache_hits(tmp_path):
    async def scenario():
        client, state = MemoryArtifactClient(), WorkerState()
        tools = await make_tools(tmp_path, client, state)
        versions = state.resources.selected_versions
        read = tools["read_artifact"]
        key = ("worker-space", "report")
        original = client.seed(*key, "text/markdown", b"first")
        await read(*key)
        current = client.seed(*key, "text/markdown", b"newer")
        cursor = read.artifact_observation_cursor
        for kwargs in ({"start_line": 42}, {"line_offset": 50}):
            versions.begin_response()
            with pytest.raises(ToolInputError):
                await read(*key, **kwargs)
            versions.begin_response()
            assert versions.base(*key) == original.revision
            assert read.observed_exact_refs_since(cursor) == ()
            with pytest.raises(ValueError, match="CAS"):
                await tools["write_report"]("unreviewed")
            assert client.bindings[key].data == b"newer"
        assert (await read(*key))["text"] == "newer"
        assert client.read_calls == 2
        versions.begin_response()
        assert versions.base(*key) == current.revision
        await tools["write_report"]("reviewed")

    asyncio.run(scenario())


@pytest.mark.parametrize("kind", ["openapi", "likec4", "source", "text"])
def test_failed_load_does_not_select_an_existing_target(tmp_path, kind):
    import test_likec4_toolset as likec4
    import test_openapi_toolset as openapi
    import test_source_analysis_toolset as source

    async def scenario():
        client, state = MemoryArtifactClient(), WorkerState()
        versions = state.resources.selected_versions
        tools = await make_tools(tmp_path, client, state)
        ns = "worker-space"
        name, media, loader = {
            "openapi": ("openapi", "application/json", "load_openapi"),
            "likec4": ("architecture", "text/plain", "load_likec4"),
            "source": ("source", "application/zip", "open_source_archive"),
            "text": ("report", "text/markdown", "read_artifact"),
        }[kind]
        if kind == "source":
            tools.update(await source.make_tools(tmp_path, client, state))
        elif kind in ("likec4", "openapi"):
            module = likec4 if kind == "likec4" else openapi
            tools.update(await module.make_tools(tmp_path, client, state, namespace=ns))
        client.seed(ns, name, media, b"\xff")
        versions.begin_response()
        with pytest.raises(ValueError):
            await tools[loader](ns, name)
        versions.begin_response()
        assert versions.base(ns, name) is None
        with pytest.raises(ValueError, match="CAS"):
            await tools["write_text_artifact"](name, "replacement", "text/plain")
        assert client.bindings[ns, name].data == b"\xff"

    asyncio.run(scenario())


@pytest.mark.parametrize("kind", ["openapi", "likec4"])
def test_initial_document_conversion_uses_its_own_validated_read_only(tmp_path, kind):
    import json

    import test_likec4_toolset as likec4
    import test_openapi_toolset as openapi

    async def scenario():
        client, state = MemoryArtifactClient(), WorkerState()
        versions = state.resources.selected_versions
        ns = "worker-space"
        if kind == "openapi":
            module, name, media = openapi, "openapi", "application/json"
            data = json.dumps(openapi.minimal_document("Example")).encode()
        else:
            module, name, media = likec4, "architecture", "text/plain"
            data = likec4.BASE_DOCUMENT.encode()
        tools = await module.make_tools(tmp_path, client, state, namespace=ns)
        load = tools[f"load_{kind}"]
        original = client.seed(ns, name, media, data)
        versions.begin_response()
        result = await load(ns, name)
        assert result["changed"] and result["artifact"]["revision"] != original.revision
        assert versions.base(ns, name) is None
        assert client.write_calls == 1
        versions.begin_response()
        assert not (await load(ns, name))["changed"]
        newer = client.seed(ns, name, media, data)
        with pytest.raises(ToolInputError, match="changed"):
            await load(ns, name)
        versions.begin_response()
        assert versions.base(ns, name) == result["artifact"]["revision"]
        assert client.bindings[ns, name].revision == newer.revision

    asyncio.run(scenario())
