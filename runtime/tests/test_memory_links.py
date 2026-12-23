"""Source attribution is optional, local to the Run and never a read grant."""

import asyncio
import json

import pytest
from fakes.worker_state import WorkerState
from test_memory_toolset import FakeArtifactClient, create_tools

from contractor_runtime.contracts.artifacts import ArtifactRef
from contractor_runtime.toolsets.common.memory_codec import MAXIMUM_PAYLOAD_BYTES, decode_note
from contractor_runtime.toolsets.common.operations import Observation, Snapshot
from contractor_runtime.toolsets.memory.tools import MemoryToolError, MemoryToolsetFactory


async def notebook(client, author, stage):
    state = WorkerState()
    state.resources.logical_agent_name = author
    state.resources.stage_execution_id = stage
    tools = await create_tools(
        MemoryToolsetFactory(lambda *_: client),
        state,
        ["write_memory", "read_memory", "append_memory", "list_memories", "search_memory"],
    )
    return state.resources, tools


def observe(resources, ref):
    operations = resources.operation_sources
    number = operations.admit()
    operations.remember(number, Observation(ref, b"{}", "operation-test"))
    if isinstance(ref, ArtifactRef):
        resources.selected_versions.observe(ref)
    return number


def document(revision):
    return ArtifactRef(namespace="inputs", name="source", revision=revision)


def test_same_note_across_workers_compares_without_fetching_or_granting_a_source():
    async def scenario():
        client = FakeArtifactClient(write_faults=["after"])
        author, write = await notebook(client, "first", "stage:1")
        primary = document("private-r1")
        second = ArtifactRef(namespace="inputs", name="amendment", revision="private-r2")
        ids = [observe(author, ref) for ref in (primary, second)]
        author.operation_sources.begin_response()
        saved = await write["write_memory"](
            "review", "original", tags=["pending"], kind="measurement", source_operations=ids
        )
        assert saved["provenance"] == {
            "author": "first",
            "kind": "measurement",
            "source_states": ["matches", "matches"],
        }
        assert client.semantic_writes == 1
        first = client.write_attempts[0].payload
        assert first == client.write_attempts[1].payload
        historical = decode_note("memory.review", first)
        assert historical.provenance.stage_execution_id == "stage:1"
        assert historical.provenance.sources == [primary, second]

        reader, tools = await notebook(client, "second", "stage:2")
        count = client.single_reads
        note = await tools["read_memory"]("review")
        assert client.single_reads == count + 1
        assert note["provenance"]["source_states"] == ["unavailable", "unavailable"]
        assert reader.selected_versions.selected("inputs", "source") is None
        reader.selected_versions.assign([primary, second])
        assert await tools["read_memory"]("review") == saved
        current = document("private-r3")
        observed = observe(reader, current)
        stale = await tools["read_memory"]("review")
        assert stale["provenance"]["source_states"] == ["changed", "matches"]
        assert stale["content"] == "original" and client.semantic_writes == 1
        assert "private-r" not in repr(stale) and "stage:1" not in repr(stale)
        for previews in (await tools["list_memories"](), await tools["search_memory"](["pending"])):
            assert "provenance" not in previews[0] and "content" not in previews[0]
        reader.operation_sources.begin_response()
        updated = await tools["write_memory"](
            "review", "checked", kind="reviewed", source_operations=[observed]
        )
        assert updated["provenance"] == {
            "author": "second",
            "kind": "reviewed",
            "source_states": ["matches"],
        }
        assert updated["ordinal"] == saved["ordinal"]
        latest = decode_note("memory.review", client.write_attempts[-1].payload)
        assert latest.provenance.stage_execution_id == "stage:2"
        assert latest.provenance.sources == [current]
        assert decode_note("memory.review", first) == historical
        assert "provenance" not in await tools["append_memory"]("review", "new unreviewed line")
        await tools["write_memory"](
            "review", "hypothesis", kind="assumption", source_operations=[observed]
        )
        assert "provenance" not in await tools["write_memory"]("review", "ordinary")
        assert all("private-r" not in str(c.arguments) for c in reader.metrics.tool_calls)

    asyncio.run(scenario())


def test_unseen_hidden_or_ambiguous_evidence_cannot_be_forged():
    async def scenario():
        client = FakeArtifactClient()
        resources, tools = await notebook(client, "reviewer", "stage:check")
        number = observe(resources, document("r1"))
        hidden = observe(
            resources, ArtifactRef(namespace="private", name="memory.other", revision="r2")
        )
        listing = observe(resources, Snapshot(b"{}"))
        resources.operation_sources.begin_response()
        sibling = observe(resources, document("r3"))
        write = tools["write_memory"]
        for kind, ops in [
            ("reviewed", None),
            (None, [number]),
            ("invalid", [number]),
            ("reviewed", []),
            ("measurement", [number, number]),
            ("reviewed", [hidden]),
            ("assumption", [listing]),
            ("measurement", [sibling]),
            ("measurement", [999]),
            ("measurement", [True]),
            ("measurement", [1, 2, 3, 4, 5]),
        ]:
            with pytest.raises(MemoryToolError) as error:
                await write("review", "text", kind=kind, source_operations=ops)
            assert error.value.code == "memory_invalid"
        for forged in [
            {"author": "other"},
            {"stageExecutionId": "stage:other"},
            {"sources": []},
            {"source_operations": [True]},
        ]:
            assert write.contractor_raw_argument_error(
                {"name": "review", "content": "body", **forged}
            )
        assert client.single_reads == client.batch_reads == 0
        with pytest.raises(MemoryToolError) as error:
            await write(
                "review",
                "x" * (MAXIMUM_PAYLOAD_BYTES - 150),
                kind="measurement",
                source_operations=[number],
            )
        assert error.value.code == "memory_too_large"
        assert not client.write_attempts
        await write("review", "text", kind="assumption", source_operations=[number])
        resources.selected_versions.clear()
        resources.selected_versions.assign([document("r1"), document("r2")])
        note = await tools["read_memory"]("review")
        assert note["provenance"]["source_states"] == ["unavailable"]
        assert "stageExecutionId" not in json.dumps(note)

    asyncio.run(scenario())
