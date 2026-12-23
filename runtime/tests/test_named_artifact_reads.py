"""Named input and current artifact reads through the real ADK Worker."""

import asyncio
import json
from datetime import UTC, datetime, timedelta

import pytest
from fakes.model import text_result, tool_call
from fakes.worker_state import WorkerState
from test_adk_runtime import (
    CapturingScriptedLlm,
    RecordingInstrumentation,
    create_runtime,
    stage_request,
)
from test_text_artifacts_toolset import MemoryArtifactClient, make_tools

from contractor_runtime.core.input_errors import ToolInputError


def test_worker_exposes_required_read_selectors_and_repairs_bad_calls(tmp_path):
    async def scenario():
        state, client = WorkerState(), MemoryArtifactClient()
        old = client.seed("inputs", "report", "text/plain", b"old-head\nold-tail\n")
        read = (await make_tools(tmp_path, client, state))["read_artifact"]
        new = client.seed("inputs", "report", "text/plain", b"new-head\n")
        named, exact = "read_artifact", "read_input"
        address = {"namespace": "inputs", "name": "report"}
        invalid = [
            (named, {}, "namespace and name"),
            (named, {"name": "report"}, "namespace and name"),
            (named, {"namespace": "inputs"}, "namespace and name"),
            (named, {**address, "cursor": "removed"}, "undeclared"),
            (exact, {}, "Named input artifacts"),
            (exact, address, "Named input artifacts"),
            (exact, {"name": "report"}, "Unknown input"),
            (exact, {"name": "assigned", "revision": new.revision}, "undeclared"),
            (exact, {"name": "assigned", "cursor": None}, "undeclared"),
        ]
        model = CapturingScriptedLlm(
            model="worker-model",
            responses=[
                *(
                    tool_call(name, args, call_id=f"invalid-{i}")
                    for i, (name, args, _) in enumerate(invalid)
                ),
                tool_call(exact, {"name": "assigned", "offset": 2, "limit": 1}, call_id="pinned"),
                tool_call(named, address, call_id="current"),
                text_result("Read both versions"),
            ],
        )
        traces = RecordingInstrumentation()
        runtime = await create_runtime(
            tmp_path, state, {named: read}, model, max_model_calls=12, instrumentation=traces
        )
        try:
            result = await runtime.invoke(
                stage_request().model_copy(
                    update={"result_artifacts": {}, "artifacts": {"assigned": old}}
                )
            )
            assert result.failure is None
            declarations = {
                t["function"]["name"]: t["function"]["parameters"]
                for t in model.payloads[0]["tools"]
            }
            assert set(declarations) == {named, exact}
            assert set(declarations[named]["required"]) == set(address)
            assert declarations[exact]["required"] == ["name"]
            assert "cursor" not in declarations[named]["properties"]
            for schema in declarations.values():
                assert schema["additionalProperties"] is False
                assert "revision" not in schema["properties"]
            replies = [
                json.loads(m["content"])
                for m in model.payloads[-1]["messages"]
                if m["role"] == "tool"
            ]
            assert len(replies) == len(invalid) + 2
            assert "readCursor" not in json.dumps(model.payloads)
            assert "nextCursor" not in json.dumps(model.payloads)
            assert not state.resources.invocation_artifacts
            with pytest.raises(ToolInputError, match="Unknown input"):
                await read.read_input("assigned")
            for reply, (_, _, hint) in zip(replies[:-2], invalid, strict=True):
                assert reply["error"]["code"] == "tool_input_invalid"
                assert hint in reply["error"]["message"]
                assert new.revision not in reply["error"]["message"]
            assert (
                replies[-2]["text"] == "old-tail\n"
                and replies[-2]["artifact"]["revision"] == old.revision
            )
            assert (
                replies[-1]["text"] == "new-head\n"
                and replies[-1]["artifact"]["revision"] == new.revision
            )
            assert client.metadata_calls == client.read_calls == 2
            assert state.metrics.counters["tool_calls"] == len(replies)
            assert state.metrics.counters["tool_errors"] == len(invalid)
            assert state.metrics.counters["tool_calls.read_artifact"] == len(replies)
            assert [
                span.attributes["tool.name"]
                for span in traces.spans
                if "tool.name" in span.attributes
            ] == [*(name for name, _, _ in invalid), exact, named]
            assert set(result.result.observations.tools) == {named}
            assert result.result.observations.tools[named].calls == len(replies)
        finally:
            await runtime.finalize(datetime.now(UTC) + timedelta(seconds=5))

    asyncio.run(scenario())


def test_parallel_inputs_keep_distinct_versions_and_windows(tmp_path):
    async def scenario():
        state, client = WorkerState(), MemoryArtifactClient()
        old = client.seed("inputs", "report", "text/plain", b"old-head\nold-tail\n")
        current = client.seed("inputs", "report", "text/plain", b"new-head\nnew-tail\n")
        state.resources.invocation_artifacts = {"left": old, "right": current}
        reader = (await make_tools(tmp_path, client, state))["read_artifact"]
        a, b, first = await asyncio.gather(
            reader.read_input("left", offset=2),
            reader.read_input("right", offset=2),
            reader.read_input("left", limit=1),
        )
        assert [x["text"] for x in (a, b, first)] == ["old-tail\n", "new-tail\n", "old-head\n"]
        assert first["nextOffset"] == 2
        assert (await reader.read_input("left", offset=first["nextOffset"]))["artifact"][
            "revision"
        ] == old.revision
        assert (await reader("inputs", "report", offset=2))["artifact"][
            "revision"
        ] == current.revision
        assert a["nextOffset"] is None and a["nextLineOffset"] is None
        before = client.read_calls, client.metadata_calls
        for other in ("report", "inputs", "", None, 1, False):
            with pytest.raises(ToolInputError):
                await reader.read_input(other)
        assert before == (client.read_calls, client.metadata_calls)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "args",
    [
        {"offset": False},
        {"offset": 0},
        {"offset": None},
        {"offset": "2"},
        {"limit": True},
        {"limit": 401},
        {"limit": 0},
        {"limit": 1.0},
        {"line_offset": False},
        {"line_offset": -1},
    ],
)
def test_bad_windows_fail_before_io_on_both_readers(tmp_path, args):
    async def scenario():
        state, client = WorkerState(), MemoryArtifactClient()
        state.resources.invocation_artifacts = {
            "source": client.seed("inputs", "report", "text/plain", b"foo")
        }
        read = (await make_tools(tmp_path, client, state))["read_artifact"]
        with pytest.raises(ToolInputError):
            await read("inputs", "report", **args)
        with pytest.raises(ToolInputError):
            await read.read_input("source", **args)
        assert client.metadata_calls == client.read_calls == 0

    asyncio.run(scenario())


def test_split_input_keeps_bytes_across_replacement(tmp_path):
    async def scenario():
        state, client = WorkerState(), MemoryArtifactClient()
        text = "€" * (128 * 1024) + "\ntail\n"
        old = client.seed("inputs", "report", "text/plain", text.encode())
        state.resources.invocation_artifacts = {"source": old}
        read = (await make_tools(tmp_path, client, state))["read_artifact"]
        page = await read.read_input("source", limit=1)
        assert page["partialLine"] and page["nextOffset"] == 1
        client.seed("inputs", "report", "text/plain", b"changed\n")
        pieces = [page["text"]]
        for _ in range(5):
            if page["nextOffset"] is None:
                break
            page = await read.read_input(
                "source", offset=page["nextOffset"], line_offset=page["nextLineOffset"], limit=1
            )
            assert page["artifact"] == old.model_dump()
            pieces.append(page["text"])
        assert "".join(pieces) == text and client.read_calls == 1

    asyncio.run(scenario())


def test_reused_worker_resolves_only_new_assignment(tmp_path):
    async def scenario():
        state, client = WorkerState(), MemoryArtifactClient()
        first = client.seed("inputs", "report", "text/plain", b"one\ntwo\n")
        second = client.seed("inputs", "report", "text/plain", b"three\nfour\n")
        read = (await make_tools(tmp_path, client, state))["read_artifact"]
        model = CapturingScriptedLlm(
            model="worker-model",
            responses=[
                tool_call("read_input", {"name": "source", "limit": 1}, call_id="first"),
                text_result("one"),
                tool_call("read_input", {"name": "source", "offset": 2}, call_id="second"),
                text_result("four"),
            ],
        )
        runtime = await create_runtime(tmp_path, state, {"read_artifact": read}, model)
        try:
            for ref, want in [(first, "one\n"), (second, "four\n")]:
                result = await runtime.invoke(
                    stage_request().model_copy(
                        update={"artifacts": {"source": ref}, "result_artifacts": {}}
                    )
                )
                assert result.failure is None
                replies = [
                    json.loads(m["content"])
                    for m in model.payloads[-1]["messages"]
                    if m["role"] == "tool"
                ]
                assert replies[-1]["text"] == want
                assert not state.resources.invocation_artifacts
        finally:
            await runtime.finalize(datetime.now(UTC) + timedelta(seconds=5))

    asyncio.run(scenario())


def test_revision_handoff_reassembles_both_assignments_and_never_substitutes_current(tmp_path):
    import grpc

    from contractor_runtime.artifacts import ArtifactAPIError

    class MissingRevision(MemoryArtifactClient):
        async def read_artifact_metadata(self, ref):
            if ref.revision == "unavailable":
                raise ArtifactAPIError(grpc.StatusCode.NOT_FOUND, "artifact_not_found", False)
            return await super().read_artifact_metadata(ref)

    async def scenario():
        client, state = MissingRevision(), WorkerState()
        reader = (await make_tools(tmp_path, client, state))["read_artifact"]
        prefix = ("雪" * (128 * 1024) + "\n").encode()
        originals = {"before": prefix + b"16 A", "after": prefix + b"16 B"}
        refs = {k: client.seed("inputs", "room", "text/plain", v) for k, v in originals.items()}
        state.resources.invocation_artifacts = {
            **refs,
            "gone": refs["before"].model_copy(update={"revision": "unavailable"}),
        }
        client.seed("inputs", "room", "text/plain", b"unrelated")
        for key, original in originals.items():
            offset, position = 1, 0
            pieces = []
            for _ in range(6):
                page = await reader.read_input(key, offset=offset, line_offset=position, limit=1)
                assert page["artifact"]["revision"] == refs[key].revision
                pieces.append(page["text"].encode())
                if page["nextOffset"] is None:
                    break
                offset, position = page["nextOffset"], page["nextLineOffset"] or 0
            assert len(pieces) > 2 and b"".join(pieces) == original
        with pytest.raises(ToolInputError, match="unavailable exact version"):
            await reader.read_input("gone")
        assert client.read_calls == 2

    asyncio.run(scenario())


@pytest.mark.parametrize("interleave", [False, True])
def test_mixed_current_pages_need_complete_reread_before_replacement(tmp_path, interleave):
    async def scenario():
        state, client = WorkerState(), MemoryArtifactClient()
        tools = await make_tools(tmp_path, client, state)
        read, write = tools["read_artifact"], tools["write_text_artifact"]
        address = "worker-space", "draft"
        client.seed(*address, "text/plain", b"A\nB")
        first = await read(*address, limit=1)
        second = client.seed(*address, "text/plain", b"C\nB")
        state.resources.invocation_artifacts = {"assigned": second}
        if interleave:
            await read.read_input("assigned")
        await read(*address, offset=first["nextOffset"])
        versions = state.resources.selected_versions
        versions.begin_response()

        async def rejected():
            with pytest.raises(ToolInputError, match="reread"):
                await write(name="draft", text="A\nD", media_type="text/plain")
            assert client.write_calls == 0

        await rejected()
        await read.read_input("assigned")
        versions.begin_response()
        await rejected()
        start = await read(*address, limit=1)
        versions.begin_response()
        await rejected()
        tail = await read(*address, offset=start["nextOffset"])
        await rejected()  # A sibling cannot borrow a new base in this response.
        versions.begin_response()
        await write(name="draft", text=start["text"] + "D", media_type="text/plain")
        assert client.bindings[address].data == b"C\nD"
        assert tail["text"] == "B"

    asyncio.run(scenario())
