from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

import grpc
import pytest
from fakes.allocation_rpc import AllocationRPCFixture, payload_metadata
from fakes.artifact_responses import HTTP_TO_RPC, ArtifactHTTPResponse, recorded_status
from fakes.model import text_result, tool_call
from fakes.worker_state import WorkerState
from google.adk.tools import FunctionTool
from shared_config_defaults import MAX_ARTIFACT_BYTES
from test_adk_runtime import FeedbackModel, create_runtime, stage_request

from contractor_runtime._bulk_rpc import PayloadDownload
from contractor_runtime.artifacts import (
    ArtifactAPIError,
    ArtifactClient,
    ArtifactResponseLimitError,
    ArtifactTransportError,
    ArtifactValue,
    ArtifactWriteValue,
)
from contractor_runtime.contracts.artifacts import ArtifactRef
from contractor_runtime.contracts.base import API_VERSION
from contractor_runtime.contracts.settings import RuntimeSettings
from contractor_runtime.toolsets.common.memory_codec import (
    MAXIMUM_NAME_BYTES,
    MAXIMUM_PAYLOAD_BYTES,
    MEDIA_TYPE,
    SCHEMA_VERSION,
    MemoryProvenance,
    StoredMemoryNote,
    encode_note,
)
from contractor_runtime.toolsets.memory.tools import (
    MAXIMUM_NOTES,
    MemoryToolError,
    MemoryToolsetFactory,
    _full,
    _LoadedNote,
    _ordered,
    _preview,
)
from contractor_runtime.workspace import AllocationWorkspace

CONTENT_CANARY = "memory-content-recognizable-canary"
DESCRIPTION_CANARY = "memory-description-recognizable-canary"
TAG_CANARY = "recognizable-tag-canary"
EPOCH = datetime(2026, 9, 1, 10, 0, tzinfo=UTC)


def test_factory_probe_selection_and_model_schemas_are_exact() -> None:
    async def scenario() -> None:
        client = FakeArtifactClient()
        state = WorkerState()
        factory = MemoryToolsetFactory(lambda _allocation, _settings: client)
        assert await factory.probe() == factory.exported_tools

        selected = ["list_memories", "read_memory", "search_memory"]
        tools = await create_tools(factory, state, selected)
        assert set(tools) == set(selected)

        all_tools = await create_tools(factory, WorkerState(), sorted(factory.exported_tools))
        declarations = {
            name: FunctionTool(tool)
            ._get_declaration()
            .model_dump(mode="json", by_alias=True, exclude_none=True)
            for name, tool in all_tools.items()
        }
        parameters = {
            name: declaration.get("parametersJsonSchema", {"type": "object", "properties": {}})
            for name, declaration in declarations.items()
        }
        assert set(parameters["list_memories"].get("properties", {})) == set()
        assert set(parameters["list_memory_tags"].get("properties", {})) == set()
        assert set(parameters["read_memory"]["properties"]) == {"name"}
        assert parameters["read_memory"]["required"] == ["name"]
        assert set(parameters["append_memory"]["properties"]) == {"name", "content"}
        assert set(parameters["append_memory"]["required"]) == {"name", "content"}
        assert set(parameters["search_memory"]["properties"]) == {"tags"}
        assert parameters["search_memory"]["required"] == ["tags"]
        assert set(parameters["write_memory"]["properties"]) == {
            "name",
            "content",
            "description",
            "tags",
            "kind",
            "source_operations",
        }
        assert set(parameters["write_memory"]["required"]) == {"name", "content"}
        for name in ("write_memory", "search_memory"):
            description = declarations[name]["description"]
            assert "[a-z]" in description and "64" in description
        assert "1 to 3 unique" in declarations["search_memory"]["description"]
        assert "3" in declarations["list_memory_tags"]["description"]
        encoded = repr(parameters)
        for hidden in (
            "namespace",
            "run_id",
            "artifact",
            "revision",
            "expected_revision",
            "allocation",
        ):
            assert hidden not in encoded

    asyncio.run(scenario())


def test_write_replace_append_list_search_and_tag_semantics() -> None:
    async def scenario() -> None:
        client = FakeArtifactClient()
        state = WorkerState()
        tools = await create_tools(
            MemoryToolsetFactory(lambda _allocation, _settings: client),
            state,
            [
                "write_memory",
                "append_memory",
                "read_memory",
                "list_memories",
                "search_memory",
                "list_memory_tags",
            ],
        )

        first = await tools["write_memory"](
            "repo_overview", "first", "overview", ["repository", "architecture"]
        )
        second = await tools["write_memory"](
            "findings", "finding one", "security", ["security", "repository"]
        )
        replaced = await tools["write_memory"](
            "repo_overview", "replacement", tags=["architecture"]
        )
        appended = await tools["append_memory"]("findings", "finding two")

        assert first["ordinal"] == 0
        assert second["ordinal"] == 1
        assert replaced["ordinal"] == first["ordinal"]
        assert replaced["created_at"] == first["created_at"]
        assert replaced["updated_at"] != first["updated_at"]
        assert replaced["description"] == ""
        assert replaced["tags"] == ["architecture"]
        assert appended["content"] == "finding one\nfinding two"
        assert appended["description"] == "security"
        assert appended["tags"] == ["repository", "security"]
        assert appended["created_at"] == second["created_at"]

        read = await tools["read_memory"]("findings")
        assert read == appended
        assert client.read_limits == {MAXIMUM_PAYLOAD_BYTES}
        listed = await tools["list_memories"]()
        assert [note["name"] for note in listed] == ["findings", "repo_overview"]
        assert all("content" not in note for note in listed)
        searched = await tools["search_memory"](["architecture", "security"])
        assert {note["name"] for note in searched} == {"findings", "repo_overview"}
        assert all("content" not in note for note in searched)
        assert await tools["list_memory_tags"]() == [
            "architecture",
            "repository",
            "security",
        ]
        assert all(
            set(note)
            == {
                "name",
                "content",
                "description",
                "tags",
                "ordinal",
                "created_at",
                "updated_at",
            }
            for note in (first, second, replaced, appended, read)
        )
        calls_by_tool = {call.tool: call for call in state.metrics.tool_calls}
        assert calls_by_tool["list_memories"].arguments["result_count"] == 2
        assert calls_by_tool["search_memory"].arguments["result_count"] == 2
        assert calls_by_tool["list_memory_tags"].arguments["result_count"] == 3
        assert calls_by_tool["read_memory"].arguments["result_content_bytes"] == len(
            appended["content"].encode()
        )
        assert "artifact" not in repr((first, second, replaced, appended, read, listed))
        assert "revision" not in repr((first, second, replaced, appended, read, listed))

    asyncio.run(scenario())


def test_shared_memory_projection_json() -> None:
    fixtures = json.loads(
        (Path(__file__).parents[2] / "api/testdata/memory/projections.json").read_text()
    )
    for fixture in fixtures:
        raw = fixture["note"]
        note = StoredMemoryNote(
            schema_version=raw["schemaVersion"],
            name=raw["name"],
            content=raw["content"],
            description=raw["description"],
            tags=tuple(raw["tags"]),
            ordinal=raw["ordinal"],
            provenance=MemoryProvenance.model_validate(raw["provenance"])
            if "provenance" in raw
            else None,
        )
        loaded = _LoadedNote(note, EPOCH, EPOCH + timedelta(seconds=1), "hidden")
        assert _full(loaded) == fixture["full"]
        assert _preview(loaded) == fixture["preview"]


def test_untagged_tool_results_and_replacement_clear_tags() -> None:
    async def scenario() -> None:
        client = FakeArtifactClient()
        tools = await create_tools(
            MemoryToolsetFactory(lambda *_: client),
            WorkerState(),
            ["write_memory", "append_memory", "read_memory", "list_memories"],
        )
        created = await tools["write_memory"]("untagged", "body")
        await tools["write_memory"]("previously_tagged", "body", tags=["old"])
        replaced = await tools["write_memory"]("previously_tagged", "new body")
        appended = await tools["append_memory"]("previously_tagged", "fragment")
        read = await tools["read_memory"]("previously_tagged")
        listed = await tools["list_memories"]()
        for response in [created, replaced, appended, read, *listed]:
            assert json.loads(json.dumps(response))["tags"] == []

    asyncio.run(scenario())


@pytest.mark.parametrize("fault", ["before", "after"])
def test_response_loss_replays_exact_create_bytes_and_precondition(fault: str) -> None:
    async def scenario() -> None:
        client = FakeArtifactClient(write_faults=[fault])
        tools = await create_tools(
            MemoryToolsetFactory(lambda _allocation, _settings: client),
            WorkerState(),
            ["write_memory"],
        )
        result = await tools["write_memory"](
            "response_loss", CONTENT_CANARY, DESCRIPTION_CANARY, [TAG_CANARY]
        )
        assert result["content"] == CONTENT_CANARY
        assert len(client.write_attempts) == 2
        first, second = client.write_attempts
        assert first == second
        assert first.expected_revision is None
        assert client.semantic_writes == 1
        stored = client.binding("builder", "memory.response_loss")
        assert stored is not None and stored.payload == first.payload

    asyncio.run(scenario())


def test_response_loss_append_is_not_applied_twice() -> None:
    async def scenario() -> None:
        client = FakeArtifactClient()
        tools = await create_tools(
            MemoryToolsetFactory(lambda _allocation, _settings: client),
            WorkerState(),
            ["write_memory", "append_memory", "read_memory"],
        )
        await tools["write_memory"]("append_once", "line one")
        client.write_faults.append("after")
        before_attempts = len(client.write_attempts)
        result = await tools["append_memory"]("append_once", "line two")
        assert result["content"] == "line one\nline two"
        assert (await tools["read_memory"]("append_once"))["content"] == result["content"]
        attempts = client.write_attempts[before_attempts:]
        assert len(attempts) == 2 and attempts[0] == attempts[1]
        assert client.semantic_writes == 2

    asyncio.run(scenario())


@pytest.mark.parametrize("fault", ["before", "after"])
@pytest.mark.parametrize("mutation", ["create", "replace", "append"])
def test_production_artifact_client_response_loss_matrix(mutation: str, fault: str) -> None:
    _assert_production_response_loss(mutation, fault)


@pytest.mark.parametrize("status", [500, 502, 503, 504])
@pytest.mark.parametrize("boundary", ["before", "after"])
@pytest.mark.parametrize("mutation", ["create", "replace", "append"])
def test_production_artifact_client_http_commit_ambiguity(
    mutation: str, boundary: str, status: int
) -> None:
    _assert_production_response_loss(mutation, f"http_{status}_{boundary}")


def _assert_production_response_loss(mutation: str, fault: str) -> None:
    async def scenario() -> None:
        backend = FakeArtifactClient()
        transport = FaultingArtifactTransport(backend)
        client = ArtifactClient("allocation-1", transport)
        tools = await create_tools(
            MemoryToolsetFactory(lambda _allocation, _settings: client),
            WorkerState(),
            ["write_memory", "append_memory", "read_memory"],
        )
        if mutation != "create":
            await tools["write_memory"]("shared", "base", "baseline", ["base"])
        attempts_before = len(transport.put_attempts)
        semantic_writes_before = backend.semantic_writes
        transport.write_faults.append(fault)

        if mutation == "create":
            result = await tools["write_memory"]("shared", "created")
            expected_content = "created"
        elif mutation == "replace":
            result = await tools["write_memory"]("shared", "replacement")
            expected_content = "replacement"
        else:
            result = await tools["append_memory"]("shared", "appended")
            expected_content = "base\nappended"

        assert result["content"] == expected_content
        attempts = transport.put_attempts[attempts_before:]
        assert len(attempts) == 2
        assert attempts[0] == attempts[1]
        if mutation == "create":
            assert attempts[0].headers["If-None-Match"] == "*"
            assert "If-Match" not in attempts[0].headers
        else:
            assert attempts[0].headers["If-Match"].startswith('"revision-')
            assert "If-None-Match" not in attempts[0].headers
        assert backend.semantic_writes == semantic_writes_before + 1
        assert (await tools["read_memory"]("shared"))["content"] == expected_content

    asyncio.run(scenario())


def test_stale_cas_and_newer_value_after_lost_response_return_memory_changed() -> None:
    async def scenario() -> None:
        client = FakeArtifactClient()
        tools = await create_tools(
            MemoryToolsetFactory(lambda _allocation, _settings: client),
            WorkerState(),
            ["write_memory", "append_memory"],
        )
        created = await tools["write_memory"]("shared", "base")
        assert created["content"] == "base"

        client.advance_payload = encoded_note("shared", "external", ordinal=0)
        client.write_faults.append("advance_before")
        with pytest.raises(MemoryToolError) as stale:
            await tools["append_memory"]("shared", "ours")
        assert stale.value.code == "memory_changed"
        assert stale.value.retryable
        assert client.decoded_content("builder", "memory.shared") == "external"

        client.advance_payload = encoded_note("shared", "newer external", ordinal=0)
        client.write_faults.append("after_advance")
        with pytest.raises(MemoryToolError) as newer:
            await tools["append_memory"]("shared", "lost append")
        assert newer.value.code == "memory_changed"
        assert client.decoded_content("builder", "memory.shared") == "newer external"

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("fault", "expected_attempts"),
    [("advance_before", 1), ("after_advance", 2), ("http_500_after_advance", 2)],
)
def test_production_artifact_client_changed_binding_is_never_overwritten(
    fault: str, expected_attempts: int
) -> None:
    async def scenario() -> None:
        backend = FakeArtifactClient()
        transport = FaultingArtifactTransport(backend)
        client = ArtifactClient("allocation-1", transport)
        tools = await create_tools(
            MemoryToolsetFactory(lambda _allocation, _settings: client),
            WorkerState(),
            ["write_memory", "append_memory"],
        )
        await tools["write_memory"]("shared", "base")
        backend.advance_payload = encoded_note("shared", "external winner", ordinal=0)
        attempts_before = len(transport.put_attempts)
        transport.write_faults.append(fault)
        with pytest.raises(MemoryToolError) as changed:
            await tools["append_memory"]("shared", "stale append")
        assert changed.value.code == "memory_changed"
        assert changed.value.retryable
        attempts = transport.put_attempts[attempts_before:]
        assert len(attempts) == expected_attempts
        if expected_attempts == 2:
            assert attempts[0] == attempts[1]
        assert backend.decoded_content("builder", "memory.shared") == "external winner"
        assert backend.semantic_writes == (2 if fault == "advance_before" else 3)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("read_error", "expected_code"),
    [
        (
            ArtifactAPIError(grpc.StatusCode.PERMISSION_DENIED, "artifact_access_denied", False),
            "memory_forbidden",
        ),
        (ArtifactTransportError("unavailable"), "memory_unavailable"),
        (asyncio.CancelledError(), None),
    ],
)
def test_http_ambiguity_preserves_reconciliation_authority_and_cancellation(
    read_error: BaseException, expected_code: str | None
) -> None:
    async def scenario() -> None:
        backend = FakeArtifactClient()

        class LostAckTransport(FaultingArtifactTransport):
            async def request(self, *args, **kwargs):
                response = await super().request(*args, **kwargs)
                if response.status_code == 500:
                    backend.read_error = read_error
                return response

        transport = LostAckTransport(backend)
        client = ArtifactClient("allocation-1", transport)
        tools = await create_tools(
            MemoryToolsetFactory(lambda *_: client),
            WorkerState(),
            ["write_memory", "append_memory"],
        )
        await tools["write_memory"]("shared", "base")
        transport.write_faults.append("http_500_after")
        if expected_code is None:
            with pytest.raises(asyncio.CancelledError):
                await tools["append_memory"]("shared", "fragment")
        else:
            with pytest.raises(MemoryToolError) as failure:
                await tools["append_memory"]("shared", "fragment")
            assert failure.value.code == expected_code
        assert len(transport.put_attempts) == 3  # seed, uncertain append, exact replay
        assert transport.put_attempts[-1] == transport.put_attempts[-2]
        assert backend.decoded_content("builder", "memory.shared") == "base\nfragment"

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("status", "code", "expected"),
    [
        (403, "artifact_access_denied", "memory_forbidden"),
        (503, "allocation_write_fenced", "memory_forbidden"),
        (503, "allocation_not_found", "memory_forbidden"),
        (409, "artifact_conflict", "memory_changed"),
        (409, "artifact_limit_exceeded", "memory_namespace_full"),
        (400, "invalid_request", "memory_unavailable"),
    ],
)
def test_http_rejections_do_not_replay(status: int, code: str, expected: str) -> None:
    async def scenario() -> None:
        backend = FakeArtifactClient()

        class RejectedTransport(FaultingArtifactTransport):
            async def request(self, method, path, **kwargs):
                if method == "PUT":
                    self.put_attempts.append(
                        ArtifactRequestAttempt(path, dict(kwargs["headers"]), kwargs["body"])
                    )
                    return self._error_response(ArtifactAPIError(HTTP_TO_RPC[status], code, True))
                return await super().request(method, path, **kwargs)

        transport = RejectedTransport(backend)
        client = ArtifactClient("allocation-1", transport)
        tools = await create_tools(
            MemoryToolsetFactory(lambda *_: client), WorkerState(), ["write_memory"]
        )
        with pytest.raises(MemoryToolError) as failure:
            await tools["write_memory"]("shared", "body")
        assert failure.value.code == expected
        assert len(transport.put_attempts) == 1
        assert backend.semantic_writes == 0

    asyncio.run(scenario())


@pytest.mark.parametrize("note_count", [0, 1, 128, 129])
def test_memory_ignores_large_ordinary_artifact_namespace(note_count: int) -> None:
    async def scenario() -> None:
        backend = FakeArtifactClient()
        for index in range(7000):
            backend.seed_raw(
                "builder", f"artifact_{index:06d}_" + "x" * 110, b"ordinary", "text/plain"
            )
        for index in range(note_count):
            backend.seed_note("builder", f"note_{index}", "body", ordinal=index)
        backend.seed_note("foreign", "other", "foreign body", ordinal=0)
        client = ArtifactClient("allocation-1", FaultingArtifactTransport(backend))
        tools = await create_tools(
            MemoryToolsetFactory(lambda *_: client),
            WorkerState(),
            ["list_memories", "search_memory", "list_memory_tags", "write_memory"],
        )
        if note_count > MAXIMUM_NOTES:
            with pytest.raises(MemoryToolError) as corrupt:
                await tools["list_memories"]()
            assert corrupt.value.code == "memory_unavailable"
            return
        assert len(await tools["list_memories"]()) == note_count
        assert backend.batch_reads == 1 and not backend.single_reads
        assert await tools["search_memory"](["absent"]) == []
        assert backend.batch_reads == 2 and not backend.single_reads
        assert await tools["list_memory_tags"]() == []
        if note_count == MAXIMUM_NOTES:
            with pytest.raises(MemoryToolError) as full:
                await tools["write_memory"]("new_note", "body")
            assert full.value.code == "memory_namespace_full"
            updated = await tools["write_memory"]("note_0", "changed")
            assert updated["ordinal"] == 0
        else:
            created = await tools["write_memory"]("new_note", "body")
            assert created["ordinal"] == note_count

    asyncio.run(scenario())


def test_namespace_quota_rejects_new_note_but_allows_existing_update() -> None:
    async def scenario() -> None:
        client = FakeArtifactClient()
        for ordinal in range(MAXIMUM_NOTES):
            client.seed_note("builder", f"note_{ordinal}", f"body {ordinal}", ordinal=ordinal)
        tools = await create_tools(
            MemoryToolsetFactory(lambda _allocation, _settings: client),
            WorkerState(),
            ["write_memory", "list_memories"],
        )
        with pytest.raises(MemoryToolError) as full:
            await tools["write_memory"]("overflow", "no eviction")
        assert full.value.code == "memory_namespace_full"
        assert client.binding("builder", "memory.note_0") is not None
        updated = await tools["write_memory"]("note_0", "updated at capacity")
        assert updated["ordinal"] == 0
        assert len(await tools["list_memories"]()) == MAXIMUM_NOTES

    asyncio.run(scenario())


@pytest.mark.parametrize("ordinals", [(0, 0), (0, 2)], ids=["duplicate", "gap"])
def test_impossible_ordinals_fail_only_global_views_and_create(
    ordinals: tuple[int, int],
) -> None:
    async def scenario() -> None:
        client = FakeArtifactClient()
        client.seed_note("builder", "first", "first body", ordinal=ordinals[0])
        client.seed_note("builder", "second", "second body", ordinal=ordinals[1])
        tools = await create_tools(
            MemoryToolsetFactory(lambda _allocation, _settings: client),
            WorkerState(),
            [
                "read_memory",
                "write_memory",
                "list_memories",
                "search_memory",
                "list_memory_tags",
            ],
        )

        assert (await tools["read_memory"]("first"))["content"] == "first body"
        updated = await tools["write_memory"]("first", "updated")
        assert updated["content"] == "updated"
        assert updated["ordinal"] == ordinals[0]

        operations = (
            lambda: tools["list_memories"](),
            lambda: tools["search_memory"](["tag"]),
            lambda: tools["list_memory_tags"](),
            lambda: tools["write_memory"]("third", "body"),
        )
        for operation in operations:
            with pytest.raises(MemoryToolError) as raised:
                await operation()
            assert raised.value.code == "memory_unavailable"
            assert raised.value.retryable

    asyncio.run(scenario())


def test_append_uses_only_the_real_final_payload_bound() -> None:
    async def scenario() -> None:
        existing = "x"
        fragment = _maximum_fitting_append_fragment("a", existing)
        assert len(fragment) > MAXIMUM_PAYLOAD_BYTES // 2

        short_client = FakeArtifactClient()
        short_tools = await create_tools(
            MemoryToolsetFactory(lambda _allocation, _settings: short_client),
            WorkerState(),
            ["write_memory", "append_memory"],
        )
        await short_tools["write_memory"]("a", existing)
        appended = await short_tools["append_memory"]("a", fragment)
        assert appended["content"] == existing + "\n" + fragment

        long_name = "a" + "b" * (MAXIMUM_NAME_BYTES - 1)
        long_client = FakeArtifactClient()
        long_tools = await create_tools(
            MemoryToolsetFactory(lambda _allocation, _settings: long_client),
            WorkerState(),
            ["write_memory", "append_memory"],
        )
        await long_tools["write_memory"](long_name, existing)
        with pytest.raises(MemoryToolError) as too_large:
            await long_tools["append_memory"](long_name, fragment)
        assert too_large.value.code == "memory_too_large"
        assert not too_large.value.retryable

        for invalid in ("", "\ud800"):
            with pytest.raises(MemoryToolError) as malformed:
                await short_tools["append_memory"]("a", invalid)
            assert malformed.value.code == "memory_invalid"
            assert not malformed.value.retryable

    asyncio.run(scenario())


def test_memory_order_is_updated_desc_ordinal_desc_name_asc() -> None:
    timestamp = EPOCH

    def loaded(name: str, ordinal: int, updated_at: datetime) -> _LoadedNote:
        note = StoredMemoryNote(SCHEMA_VERSION, name, "body", "", (), ordinal)
        return _LoadedNote(note, EPOCH, updated_at, "revision")

    notes = [
        loaded("zeta", 1, timestamp),
        loaded("beta", 2, timestamp),
        loaded("alpha", 2, timestamp),
        loaded("newest", 0, timestamp + timedelta(seconds=1)),
    ]
    assert [item.note.name for item in _ordered(notes)] == [
        "newest",
        "alpha",
        "beta",
        "zeta",
    ]


def test_memory_model_timestamps_are_normalized_to_utc_z() -> None:
    local = timezone(timedelta(hours=3))
    created = datetime(2026, 9, 1, 10, 11, 12, tzinfo=local)
    updated = created + timedelta(seconds=1)
    note = StoredMemoryNote(SCHEMA_VERSION, "note", "body", "", (), 0)
    loaded = _LoadedNote(note, created, updated, "revision")

    assert _full(loaded)["created_at"] == "2026-09-01T07:11:12Z"
    assert _preview(loaded)["updated_at"] == "2026-09-01T07:11:13Z"


def test_memory_errors_use_the_closed_code_and_retryability_table() -> None:
    for code, expected_code, expected_retryable in (
        ("memory_invalid", "memory_invalid", False),
        ("memory_not_found", "memory_not_found", False),
        ("memory_too_large", "memory_too_large", False),
        ("memory_namespace_full", "memory_namespace_full", False),
        ("memory_changed", "memory_changed", True),
        ("memory_forbidden", "memory_forbidden", False),
        ("memory_unavailable", "memory_unavailable", True),
        ("internal_arbitrary", "memory_unavailable", True),
    ):
        error = MemoryToolError(code)
        assert error.code == expected_code
        assert error.retryable is expected_retryable
        assert code not in str(error) or code == expected_code
    with pytest.raises(TypeError):
        MemoryToolError("memory_changed", retryable=False)


def test_not_found_invalid_search_and_corrupt_payload_errors_are_bounded() -> None:
    async def scenario() -> None:
        client = FakeArtifactClient()
        client.seed_raw(
            "builder",
            "memory.corrupt",
            b'{"not":"a note"}',
            MEDIA_TYPE,
        )
        tools = await create_tools(
            MemoryToolsetFactory(lambda _allocation, _settings: client),
            WorkerState(),
            ["read_memory", "list_memories", "search_memory", "append_memory"],
        )
        with pytest.raises(MemoryToolError) as missing:
            await tools["read_memory"]("missing")
        assert missing.value.code == "memory_not_found"
        with pytest.raises(MemoryToolError) as append_missing:
            await tools["append_memory"]("missing", "x")
        assert append_missing.value.code == "memory_not_found"
        for invalid in ([], ["same", "same"], ["a", "b", "c", "d"], ["Uppercase"]):
            with pytest.raises(MemoryToolError) as search:
                await tools["search_memory"](invalid)
            assert search.value.code == "memory_invalid"
        with pytest.raises(MemoryToolError) as corrupt:
            await tools["list_memories"]()
        assert corrupt.value.code == "memory_unavailable"
        assert corrupt.value.retryable
        rendered = repr((missing.value, append_missing.value, corrupt.value))
        assert "not a note" not in rendered

    asyncio.run(scenario())


def test_artifact_failures_map_to_the_closed_memory_error_contract() -> None:
    async def scenario() -> None:
        list_failure = FakeArtifactClient(
            list_error=ArtifactTransportError("private endpoint details")
        )
        list_tools = await create_tools(
            MemoryToolsetFactory(lambda _allocation, _settings: list_failure),
            WorkerState(),
            ["list_memories"],
        )
        with pytest.raises(MemoryToolError) as unavailable:
            await list_tools["list_memories"]()
        assert unavailable.value.code == "memory_unavailable"
        assert unavailable.value.retryable
        assert "private endpoint details" not in str(unavailable.value)

        read_failure = FakeArtifactClient(
            read_error=ArtifactAPIError(
                grpc.StatusCode.PERMISSION_DENIED, "artifact_access_denied", False
            )
        )
        read_tools = await create_tools(
            MemoryToolsetFactory(lambda _allocation, _settings: read_failure),
            WorkerState(),
            ["read_memory"],
        )
        with pytest.raises(MemoryToolError) as forbidden_read:
            await read_tools["read_memory"]("secret")
        assert forbidden_read.value.code == "memory_forbidden"
        assert not forbidden_read.value.retryable

        write_failure = FakeArtifactClient(write_faults=["forbidden"])
        write_tools = await create_tools(
            MemoryToolsetFactory(lambda _allocation, _settings: write_failure),
            WorkerState(),
            ["write_memory"],
        )
        with pytest.raises(MemoryToolError) as forbidden_write:
            await write_tools["write_memory"]("blocked", "body")
        assert forbidden_write.value.code == "memory_forbidden"
        assert not forbidden_write.value.retryable
        assert write_failure.semantic_writes == 0

    asyncio.run(scenario())


def test_unexpected_tool_failure_is_normalized_before_metrics_and_model_dispatch() -> None:
    class ArbitraryFailure(RuntimeError):
        code = "internal_arbitrary"
        retryable = False

    class FailingClient(FakeArtifactClient):
        async def read_artifact_prefix(
            self, namespace: str, name_prefix: str, *, limit: int, max_bytes: int
        ) -> list[ArtifactValue]:
            del namespace, name_prefix, limit, max_bytes
            raise ArbitraryFailure("unexpected-memory-detail-canary")

    async def scenario() -> None:
        state = WorkerState()
        tools = await create_tools(
            MemoryToolsetFactory(lambda _allocation, _settings: FailingClient()),
            state,
            ["list_memories"],
        )
        with pytest.raises(MemoryToolError) as raised:
            await tools["list_memories"]()
        assert raised.value.code == "memory_unavailable"
        assert raised.value.retryable
        retained = repr((raised.value, state.metrics.tool_calls, state.metrics.errors))
        assert "internal_arbitrary" not in retained
        assert "unexpected-memory-detail-canary" not in retained

    asyncio.run(scenario())


def test_reconciliation_uses_current_read_authority_error() -> None:
    class SequencedReadClient(FakeArtifactClient):
        def __init__(self) -> None:
            super().__init__(write_faults=["before", "before"])
            self.reads = 0

        async def read_artifact(
            self, ref: ArtifactRef, *, max_bytes: int = MAX_ARTIFACT_BYTES
        ) -> ArtifactValue:
            self.reads += 1
            if self.reads == 2:
                raise ArtifactAPIError(
                    grpc.StatusCode.FAILED_PRECONDITION, "allocation_write_fenced", False
                )
            return await super().read_artifact(ref, max_bytes=max_bytes)

    async def scenario() -> None:
        client = SequencedReadClient()
        tools = await create_tools(
            MemoryToolsetFactory(lambda _allocation, _settings: client),
            WorkerState(),
            ["write_memory"],
        )
        with pytest.raises(MemoryToolError) as raised:
            await tools["write_memory"]("shared", "body")
        assert raised.value.code == "memory_forbidden"
        assert not raised.value.retryable
        assert client.semantic_writes == 0

    asyncio.run(scenario())


@pytest.mark.parametrize("namespace", ["inputs", "outputs", "skills"])
def test_factory_rejects_purpose_reserved_memory_namespace(namespace: str) -> None:
    async def scenario() -> None:
        settings = RuntimeSettings(
            llmGatewayUrl="https://llm.example/v1",
            llmGatewayToken="unused",
            artifactApiUrl="https://control.example",
            requestTimeoutSeconds=30,
        )
        workspace_path = Path("/tmp/contractor-memory-tool-test/reserved")
        with pytest.raises(ValueError, match="non-purpose"):
            await MemoryToolsetFactory(
                lambda _allocation, _settings: FakeArtifactClient()
            ).create_selected(
                selected=["read_memory"],
                allocation_id="allocation-1",
                run_id="run-1",
                namespace=namespace,
                runtime_settings=settings,
                workspace=AllocationWorkspace(root=workspace_path.parent, path=workspace_path),
                resources=WorkerState().resources,
            )

    asyncio.run(scenario())


def test_calls_are_serialized_and_metrics_retain_only_safe_dimensions() -> None:
    async def scenario() -> None:
        client = FakeArtifactClient()
        state = WorkerState()
        tools = await create_tools(
            MemoryToolsetFactory(lambda _allocation, _settings: client),
            state,
            ["write_memory"],
        )
        first, second = await asyncio.gather(
            tools["write_memory"]("first_note", CONTENT_CANARY, DESCRIPTION_CANARY, [TAG_CANARY]),
            tools["write_memory"]("second_note", "second body", tags=["second-tag"]),
        )
        assert {first["ordinal"], second["ordinal"]} == {0, 1}
        assert client.maximum_active_operations == 1
        assert len(state.metrics.tool_calls) == 2
        for call in state.metrics.tool_calls:
            assert call.arguments is not None
            assert set(call.arguments) == {
                "name",
                "content_bytes",
                "description_bytes",
                "tag_count",
                "result_content_bytes",
                "result_description_bytes",
                "result_tag_count",
            }
        rendered = repr(state.metrics)
        assert CONTENT_CANARY not in rendered
        assert DESCRIPTION_CANARY not in rendered
        assert TAG_CANARY not in rendered
        by_name = {call.arguments["name"]: call for call in state.metrics.tool_calls}
        assert by_name["first_note"].arguments == {
            "name": "first_note",
            "content_bytes": len(CONTENT_CANARY.encode()),
            "description_bytes": len(DESCRIPTION_CANARY.encode()),
            "tag_count": 1,
            "result_content_bytes": len(CONTENT_CANARY.encode()),
            "result_description_bytes": len(DESCRIPTION_CANARY.encode()),
            "result_tag_count": 1,
        }
        assert by_name["second_note"].arguments["content_bytes"] == len(b"second body")

    asyncio.run(scenario())


async def create_tools(
    factory: MemoryToolsetFactory,
    state: WorkerState,
    selected: list[str],
) -> dict[str, Any]:
    settings = RuntimeSettings(
        llmGatewayUrl="https://llm.example/v1",
        llmGatewayToken="secret-not-needed-by-memory",
        artifactApiUrl="https://control.example",
        requestTimeoutSeconds=30,
    )
    workspace_path = Path("/tmp/contractor-memory-tool-test/allocation-test")
    return dict(
        await factory.create_selected(
            selected=selected,
            allocation_id="allocation-1",
            run_id="run-1",
            namespace="builder",
            runtime_settings=settings,
            workspace=AllocationWorkspace(root=workspace_path.parent, path=workspace_path),
            resources=state.resources,
        )
    )


@dataclass(frozen=True, slots=True)
class WriteAttempt:
    namespace: str
    name: str
    payload: bytes
    media_type: str
    expected_revision: str | None


@dataclass(slots=True)
class StoredArtifact:
    revision: str
    media_type: str
    payload: bytes
    binding_created_at: datetime
    revision_created_at: datetime


@dataclass(frozen=True, slots=True)
class ArtifactRequestAttempt:
    path: str
    headers: dict[str, str]
    body: bytes


class FaultingArtifactTransport(AllocationRPCFixture):
    """HTTP-shaped fault boundary in front of the production ArtifactClient."""

    def __init__(self, backend: FakeArtifactClient) -> None:
        self.backend = backend
        self.write_faults: list[str] = []
        self.put_attempts: list[ArtifactRequestAttempt] = []

    async def read_prefix_batch(self, allocation_id, value, *, max_item_bytes, max_total_bytes):
        items = await self.backend.read_artifact_prefix(
            value["namespace"], value["namePrefix"], limit=value["limit"], max_bytes=max_item_bytes
        )
        assert sum(len(item.data) for item in items) <= max_total_bytes
        return [
            PayloadDownload(
                payload_metadata(
                    {
                        "apiVersion": API_VERSION,
                        "artifact": item.artifact.model_dump(by_alias=True),
                        "size": len(item.data),
                        "mediaType": item.media_type,
                        "bindingCreatedAt": _wire_timestamp(item.binding_created_at),
                        "revisionCreatedAt": _wire_timestamp(item.revision_created_at),
                    }
                ),
                item.data,
            )
            for item in items
        ]

    async def request(
        self,
        method: str,
        path: str,
        *,
        headers: Mapping[str, str],
        body: bytes,
        max_response_bytes: int,
    ) -> ArtifactHTTPResponse:
        parsed = urlsplit(path)
        parts = [unquote(part) for part in parsed.path.strip("/").split("/")]
        if len(parts) < 3 or parts[:1] != ["allocations"] or parts[2] != "artifacts":
            raise AssertionError(f"unexpected Artifact path {path!r}")
        if len(parts) != 5:
            raise AssertionError(f"unexpected Artifact path {path!r}")
        target = ArtifactRef(namespace=parts[3], name=parts[4])
        if method == "GET":
            revision = parse_qs(parsed.query).get("revision", [None])[0]
            if revision is not None:
                target = ArtifactRef(
                    namespace=target.namespace, name=target.name, revision=revision
                )
            try:
                value = await self.backend.read_artifact(target)
            except ArtifactAPIError as error:
                return self._error_response(error)
            revision = value.artifact.require_exact().revision
            assert revision is not None
            return ArtifactHTTPResponse(
                200,
                {
                    "content-type": value.media_type,
                    "etag": json.dumps(revision),
                    "x-contractor-binding-created-at": _wire_timestamp(value.binding_created_at),
                    "x-contractor-revision-created-at": _wire_timestamp(value.revision_created_at),
                },
                value.data,
            )
        if method != "PUT":
            raise AssertionError(f"unexpected Artifact method {method!r}")

        attempt = ArtifactRequestAttempt(path, dict(headers), body)
        self.put_attempts.append(attempt)
        fault = self.write_faults.pop(0) if self.write_faults else ""
        http_status = 0
        if fault.startswith("http_"):
            _, status, fault = fault.split("_", 2)
            http_status = int(status)
        if fault == "before":
            if http_status:
                return self._error_response(
                    ArtifactAPIError(HTTP_TO_RPC[http_status], "internal_error", True)
                )
            raise ArtifactTransportError("synthetic PUT response loss before commit")
        if fault == "advance_before":
            self.backend._advance(target.namespace, target.name)
        expected_revision = None
        if "If-Match" in headers:
            expected_revision = json.loads(headers["If-Match"])
        try:
            written = await self.backend.write_artifact(
                target,
                data=body,
                media_type=headers["Content-Type"],
                expected_revision=expected_revision,
            )
        except ArtifactAPIError as error:
            return self._error_response(error)
        if fault == "after_advance":
            self.backend._advance(target.namespace, target.name)
        if http_status and fault in {"after", "after_advance"}:
            return self._error_response(
                ArtifactAPIError(HTTP_TO_RPC[http_status], "internal_error", True)
            )
        if fault == "after":
            raise ArtifactTransportError("synthetic PUT response loss after commit")
        if fault == "after_advance":
            raise ArtifactTransportError(
                "synthetic PUT response loss after commit and binding advance"
            )
        revision = written.artifact.require_exact().revision
        assert revision is not None
        return self._json_response(
            201 if expected_revision is None else 200,
            written.model_dump(mode="json", by_alias=True),
            extra_headers={
                "etag": json.dumps(revision),
                "x-contractor-binding-created-at": _wire_timestamp(written.binding_created_at),
                "x-contractor-revision-created-at": _wire_timestamp(written.revision_created_at),
            },
        )

    @staticmethod
    def _json_response(
        status: int,
        value: object,
        *,
        extra_headers: Mapping[str, str] | None = None,
    ) -> ArtifactHTTPResponse:
        headers = {"content-type": "application/json"}
        headers.update(extra_headers or {})
        return ArtifactHTTPResponse(
            status,
            headers,
            json.dumps(value, separators=(",", ":")).encode(),
        )

    def _error_response(self, error: ArtifactAPIError) -> ArtifactHTTPResponse:
        return self._json_response(
            recorded_status(error.status_code),
            {
                "code": error.code,
                "message": "bounded synthetic Artifact failure",
                "retryable": error.retryable,
                "requestId": "artifact-memory-fault",
            },
        )


def _wire_timestamp(value: datetime) -> str:
    return value.astimezone(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


class FakeArtifactClient:
    def __init__(
        self,
        *,
        write_faults: list[str] | None = None,
        list_error: Exception | None = None,
        read_error: Exception | None = None,
    ) -> None:
        self._bindings: dict[tuple[str, str], StoredArtifact] = {}
        self._next_revision = 0
        self._clock = 0
        self.write_faults = list(write_faults or [])
        self.list_error = list_error
        self.read_error = read_error
        self.write_attempts: list[WriteAttempt] = []
        self.semantic_writes = 0
        self.advance_payload: bytes | None = None
        self.active_operations = 0
        self.maximum_active_operations = 0
        self._known: dict[tuple[str, str, str], ArtifactRef] = {}
        self.read_limits: set[int] = set()
        self.batch_reads = 0
        self.single_reads = 0

    @property
    def known_exact_refs(self) -> tuple[ArtifactRef, ...]:
        return tuple(self._known.values())

    @asynccontextmanager
    async def _operation(self):
        self.active_operations += 1
        self.maximum_active_operations = max(self.maximum_active_operations, self.active_operations)
        await asyncio.sleep(0)
        try:
            yield
        finally:
            self.active_operations -= 1

    async def read_artifact_prefix(
        self, namespace: str, name_prefix: str, *, limit: int, max_bytes: int
    ) -> list[ArtifactValue]:
        async with self._operation():
            self.batch_reads += 1
            if self.list_error is not None:
                raise self.list_error
            result = []
            for (ns, name), stored in sorted(self._bindings.items()):
                if namespace != ns or not name.startswith(name_prefix):
                    continue
                if len(stored.payload) > max_bytes:
                    raise ArtifactResponseLimitError("oversized batch item")
                result.append(
                    ArtifactValue(
                        artifact=ArtifactRef(namespace=ns, name=name, revision=stored.revision),
                        media_type=stored.media_type,
                        data=stored.payload,
                        binding_created_at=stored.binding_created_at,
                        revision_created_at=stored.revision_created_at,
                    )
                )
                if len(result) == limit:
                    break
            return result

    async def read_artifact(
        self, ref: ArtifactRef, *, max_bytes: int = MAX_ARTIFACT_BYTES
    ) -> ArtifactValue:
        async with self._operation():
            self.single_reads += 1
            if self.read_error is not None:
                raise self.read_error
            stored = self._bindings.get((ref.namespace, ref.name))
            if stored is None or (ref.revision is not None and ref.revision != stored.revision):
                raise ArtifactAPIError(grpc.StatusCode.NOT_FOUND, "artifact_not_found", False)
            self.read_limits.add(max_bytes)
            if len(stored.payload) > max_bytes:
                raise ArtifactResponseLimitError(
                    "Artifact API response exceeds the read byte limit"
                )
            exact = ArtifactRef(namespace=ref.namespace, name=ref.name, revision=stored.revision)
            self._known[(ref.namespace, ref.name, stored.revision)] = exact
            return ArtifactValue(
                artifact=exact,
                media_type=stored.media_type,
                data=stored.payload,
                binding_created_at=stored.binding_created_at,
                revision_created_at=stored.revision_created_at,
            )

    async def write_artifact(
        self,
        target: ArtifactRef,
        *,
        data: bytes,
        media_type: str,
        expected_revision: str | None,
    ) -> ArtifactWriteValue:
        async with self._operation():
            attempt = WriteAttempt(
                target.namespace, target.name, data, media_type, expected_revision
            )
            self.write_attempts.append(attempt)
            fault = self.write_faults.pop(0) if self.write_faults else ""
            if fault == "forbidden":
                raise ArtifactAPIError(
                    grpc.StatusCode.FAILED_PRECONDITION, "allocation_write_fenced", False
                )
            if fault == "before":
                raise ArtifactTransportError("synthetic response loss before commit")
            if fault == "advance_before":
                self._advance(target.namespace, target.name)
            stored = self._apply(attempt)
            if fault == "after_advance":
                self._advance(target.namespace, target.name)
            if fault in {"after", "after_advance"}:
                raise ArtifactTransportError("synthetic response loss after commit")
            exact = ArtifactRef(
                namespace=target.namespace, name=target.name, revision=stored.revision
            )
            self._known[(target.namespace, target.name, stored.revision)] = exact
            return ArtifactWriteValue(
                apiVersion=API_VERSION,
                artifact=exact,
                mediaType=stored.media_type,
                size=len(stored.payload),
                binding_created_at=stored.binding_created_at,
                revision_created_at=stored.revision_created_at,
            )

    def _apply(self, attempt: WriteAttempt) -> StoredArtifact:
        key = (attempt.namespace, attempt.name)
        current = self._bindings.get(key)
        if (attempt.expected_revision is None and current is not None) or (
            attempt.expected_revision is not None
            and (current is None or current.revision != attempt.expected_revision)
        ):
            raise ArtifactAPIError(grpc.StatusCode.FAILED_PRECONDITION, "artifact_conflict", True)
        binding_created_at = current.binding_created_at if current is not None else self._tick()
        revision_created_at = self._tick()
        self._next_revision += 1
        stored = StoredArtifact(
            revision=f"revision-{self._next_revision}",
            media_type=attempt.media_type,
            payload=attempt.payload,
            binding_created_at=binding_created_at,
            revision_created_at=revision_created_at,
        )
        self._bindings[key] = stored
        self.semantic_writes += 1
        return stored

    def _advance(self, namespace: str, name: str) -> None:
        current = self._bindings.get((namespace, name))
        if current is None or self.advance_payload is None:
            raise AssertionError("advance fault requires an existing binding and payload")
        self._next_revision += 1
        self._bindings[(namespace, name)] = StoredArtifact(
            revision=f"revision-{self._next_revision}",
            media_type=MEDIA_TYPE,
            payload=self.advance_payload,
            binding_created_at=current.binding_created_at,
            revision_created_at=self._tick(),
        )
        self.semantic_writes += 1

    def seed_note(self, namespace: str, name: str, content: str, *, ordinal: int) -> None:
        self.seed_raw(
            namespace,
            f"memory.{name}",
            encoded_note(name, content, ordinal=ordinal),
            MEDIA_TYPE,
        )

    def seed_raw(self, namespace: str, name: str, payload: bytes, media_type: str) -> None:
        key = (namespace, name)
        self._next_revision += 1
        timestamp = self._tick()
        self._bindings[key] = StoredArtifact(
            revision=f"revision-{self._next_revision}",
            media_type=media_type,
            payload=payload,
            binding_created_at=timestamp,
            revision_created_at=timestamp,
        )

    def binding(self, namespace: str, name: str) -> StoredArtifact | None:
        return self._bindings.get((namespace, name))

    def decoded_content(self, namespace: str, name: str) -> str:
        stored = self._bindings[(namespace, name)]
        import json

        return str(json.loads(stored.payload)["content"])

    def _tick(self) -> datetime:
        self._clock += 1
        return EPOCH + timedelta(microseconds=self._clock)


def encoded_note(name: str, content: str, *, ordinal: int) -> bytes:
    return encode_note(
        StoredMemoryNote(
            schema_version=SCHEMA_VERSION,
            name=name,
            content=content,
            description="",
            tags=(),
            ordinal=ordinal,
        )
    )


def _maximum_fitting_append_fragment(name: str, existing: str) -> str:
    low, high = 1, MAXIMUM_PAYLOAD_BYTES
    while low < high:
        middle = low + (high - low + 1) // 2
        try:
            encoded_note(name, existing + "\n" + "x" * middle, ordinal=0)
        except Exception:
            high = middle - 1
        else:
            low = middle
    return "x" * low


def test_worker_can_correct_invalid_memory_tags(tmp_path: Path) -> None:
    async def scenario() -> None:
        state = WorkerState()
        client = FakeArtifactClient()
        tools = await create_tools(
            MemoryToolsetFactory(lambda *_: client),
            state,
            ["write_memory", "list_memory_tags", "search_memory", "read_memory", "append_memory"],
        )
        tags = ["layout", "links", "navigation", "sidebar"]
        await tools["write_memory"]("page", "Note", tags=tags[:2])
        await tools["write_memory"]("header", "Note", tags=tags[2:])
        model = FeedbackModel(
            model="worker-model",
            responses=[
                tool_call("list_memory_tags", {}, call_id="list"),
                tool_call("search_memory", {"tags": tags}, call_id="many"),
                tool_call("search_memory", {"tags": tags[:2]}, call_id="valid"),
                tool_call(
                    "write_memory",
                    {"name": "chart", "content": CONTENT_CANARY, "tags": ["3d"]},
                    call_id="invalid-tag",
                ),
                tool_call("read_memory", {"name": "Bad Name"}, call_id="invalid-name"),
                tool_call("append_memory", {"name": "page", "content": ""}, call_id="empty"),
                text_result("Done"),
            ],
        )
        runtime = await create_runtime(tmp_path, state, tools, model, max_model_calls=10)
        try:
            result = await runtime.invoke(stage_request())
            assert result.result is not None
            replies = [turn[-1] for turn in model.tool_responses[1:7]]
            assert replies[0]["result"] == tags
            assert [row["name"] for row in replies[2]["result"]] == ["page"]
            for index, expected in (
                (1, "1 to 3 unique"),
                (3, "[a-z]"),
                (4, "name"),
                (5, "content"),
            ):
                error = replies[index]["error"]
                assert error["code"] == "memory_invalid" and not error["retryable"]
                assert expected in error["message"]
                assert len(error["message"].encode()) <= 512
                for value in (CONTENT_CANARY, "3d", "Bad Name", *tags):
                    assert value not in str(error)
            assert client.semantic_writes == 2
        finally:
            await runtime.finalize(datetime.now(UTC) + timedelta(seconds=5))

    asyncio.run(scenario())


def test_full_notebook_distinguishes_previews_from_one_targeted_read() -> None:
    async def scenario() -> None:
        client, state = FakeArtifactClient(), WorkerState()
        for ordinal in range(MAXIMUM_NOTES - 3):
            client.seed_note("builder", f"other_{ordinal}", "unrelated", ordinal=ordinal)
        tools = await create_tools(
            MemoryToolsetFactory(lambda *_: client),
            state,
            ["write_memory", "read_memory", "list_memories", "search_memory"],
        )
        write = tools["write_memory"]
        await write("pending", "Check time against correction", tags=["pending", "room"])
        await write("decoy", "Another meeting", tags=["room"])
        await write("advice", "Room B", tags=["pending"])
        await write("advice", "Old source suggests A", tags=["pending"])
        start = len(state.metrics.tool_calls)
        previews = await tools["list_memories"]()
        hits = await tools["search_memory"](["pending", "room"])
        assert len(previews) == 128 and [n["name"] for n in hits] == ["advice", "decoy", "pending"]
        assert all("content" not in item for item in previews + hits)
        note = await tools["read_memory"]("pending")
        assert note["content"] == "Check time against correction"
        assert len(state.metrics.tool_calls) - start == 3
        sizes = [len(json.dumps(v, separators=(",", ":")).encode()) for v in (previews, hits, note)]
        assert sizes[0] > sizes[1] > sizes[2]
        print("notebook compact JSON bytes, list/search/read", *sizes)
        with pytest.raises(MemoryToolError) as missing:
            await tools["read_memory"]("absent")
        assert missing.value.code == "memory_not_found"
        with pytest.raises(MemoryToolError) as full:
            await write("extra", "do not evict")
        assert full.value.code == "memory_namespace_full"

    asyncio.run(scenario())
