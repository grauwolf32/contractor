"""Current reads, immutable continuation and private cursor lifecycle."""

import asyncio
import json
from datetime import UTC, datetime, timedelta

import pytest
from fakes.model import scripted_model, text_result, tool_call
from fakes.worker_state import WorkerState
from google.adk.tools import FunctionTool
from test_adk_runtime import (
    CapturingScriptedLlm,
    RecordingInstrumentation,
    create_runtime,
    stage_request,
)
from test_text_artifacts_toolset import MemoryArtifactClient, make_tools

from contractor_runtime.core.input_errors import ToolInputError
from contractor_runtime.toolsets.common.versions import ModelArtifacts


def test_worker_exposes_required_read_selectors_and_repairs_bad_calls(tmp_path):
    async def scenario():
        state, client = WorkerState(), MemoryArtifactClient()
        old = client.seed("inputs", "report", "text/plain", b"old-head\nold-tail\n")
        read = (await make_tools(tmp_path, client, state))["read_artifact"]
        cursor = state.resources.artifact_cursors.issue(old, start_line=2, max_lines=1)
        new = client.seed("inputs", "report", "text/plain", b"new-head\n")
        named, exact = "read_artifact", "read_artifact_by_cursor"
        address = {"namespace": "inputs", "name": "report"}
        invalid = [
            (named, {}, "namespace and name"),
            (named, {"name": "report"}, "namespace and name"),
            (named, {"namespace": "inputs"}, "namespace and name"),
            (named, {**address, "cursor": cursor}, exact),
            (exact, {}, "readCursor"),
            (exact, {**address, "cursor": None}, "readCursor"),
            (exact, {"cursor": "invalid"}, "cursor"),
            (exact, {"cursor": cursor, "name": "another"}, "cursor"),
        ]
        model = CapturingScriptedLlm(
            model="worker-model",
            responses=[
                *(
                    tool_call(name, args, call_id=f"invalid-{i}")
                    for i, (name, args, _) in enumerate(invalid)
                ),
                tool_call(exact, {"cursor": cursor}, call_id="pinned"),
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
                stage_request().model_copy(update={"result_artifacts": {}})
            )
            assert result.failure is None
            declarations = {
                t["function"]["name"]: t["function"]["parameters"]
                for t in model.payloads[0]["tools"]
            }
            assert set(declarations) == {named, exact}
            assert set(declarations[named]["required"]) == set(address)
            assert declarations[exact]["required"] == ["cursor"]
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
            for reply, (_, _, hint) in zip(replies[:-2], invalid, strict=True):
                assert reply["error"]["code"] == "tool_input_invalid"
                assert hint in reply["error"]["message"]
                assert cursor not in reply["error"]["message"]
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


@pytest.mark.parametrize(
    "conflict",
    [
        {"namespace": "other"},
        {"name": "other"},
        {"start_line": 3},
        {"max_lines": 3},
        {"line_offset": 1},
    ],
)
def test_adk_cursor_conflict_is_repairable_without_reading_current(tmp_path, conflict):
    async def scenario():
        state, client = WorkerState(), MemoryArtifactClient()
        original = client.seed("inputs", "report", "text/plain", b"old-head\nold-tail\n")
        tools = await make_tools(tmp_path, client, state)
        read = FunctionTool(tools["read_artifact"])
        description = read._get_declaration().description
        assert 'read_artifact(namespace="inputs", name="report", max_lines=1)' in description
        exact = FunctionTool(tools["read_artifact"].by_cursor)
        assert "read_artifact_by_cursor(cursor=nextCursor)" in exact._get_declaration().description
        first = await read.run_async(
            args=dict(namespace="inputs", name="report", max_lines=1), tool_context=None
        )
        client.seed("inputs", "report", "text/plain", b"new-head\nnew-tail\n")
        before = client.read_calls
        with pytest.raises(ToolInputError, match="conflicts with cursor"):
            await exact.run_async(
                args=dict(cursor=first["nextCursor"], **conflict), tool_context=None
            )
        assert client.read_calls == before
        continued = await exact.run_async(args=dict(cursor=first["nextCursor"]), tool_context=None)
        assert continued["artifact"]["revision"] == original.revision
        assert continued["text"] == "old-tail\n"

    asyncio.run(scenario())


def test_fresh_reads_observe_current_and_cursors_preserve_exact_windows(tmp_path):
    async def scenario():
        state, client = WorkerState(), MemoryArtifactClient()
        original = client.seed("inputs", "report", "text/plain", b"old-head\nold-tail\n")
        tools = await make_tools(tmp_path, client, state)
        read = tools["read_artifact"]
        first = await read("inputs", "report", max_lines=1)
        newer = client.seed("inputs", "report", "text/plain", b"new-head\nnew-tail\n")
        continuation = await read.by_cursor(cursor=first["nextCursor"])
        current = await read("inputs", "report", max_lines=1)
        assert continuation["text"] == "old-tail\n"
        assert continuation["artifact"]["revision"] == original.revision
        assert current["text"] == "new-head\n" and current["artifact"]["revision"] == newer.revision
        assert not hasattr(read, "contractor_repeat_rule")
        assert read.by_cursor.contractor_repeat_rule({"cursor": first["readCursor"]}) is not None
        state.resources.selected_versions.assign([original])
        selected = await ModelArtifacts(client, state.resources.selected_versions).select(
            "inputs", "report"
        )
        assert selected == original
        before = client.read_calls
        for args in (
            {"cursor": first["nextCursor"] + "x"},
            {"cursor": first["nextCursor"], "start_line": True},
            {"cursor": first["nextCursor"], "namespace": "other"},
        ):
            with pytest.raises(ToolInputError):
                await read.by_cursor(**args)
        assert client.read_calls == before
        state.resources.artifact_cursors.reset()
        with pytest.raises(ToolInputError, match="expired"):
            await read.by_cursor(cursor=first["readCursor"])

    asyncio.run(scenario())


def test_empty_cursor_explains_fresh_or_exact_read_without_fallback(tmp_path):
    async def scenario():
        state, client = WorkerState(), MemoryArtifactClient()
        client.seed("inputs", "report", "text/plain", b"content\n")
        tools = await make_tools(tmp_path, client, state)
        read = tools["read_artifact"]
        before = client.read_calls
        for bad in ("", None, False, 0):
            with pytest.raises(ToolInputError, match="nonempty readCursor"):
                await read.by_cursor(cursor=bad, namespace="inputs", name="report")
        assert client.read_calls == before
        result = await read(namespace="inputs", name="report")
        assert result["text"] == "content\n"
        exact = await read.by_cursor(cursor=result["readCursor"])
        assert exact["artifact"] == result["artifact"]

    asyncio.run(scenario())


def test_worker_completion_revokes_previous_invocation_cursors(tmp_path):
    async def scenario():
        state, client = WorkerState(), MemoryArtifactClient()
        original = client.seed("inputs", "report", "text/plain", b"original\n")
        tools = await make_tools(tmp_path, client, state)
        read = tools["read_artifact"]
        cursor = state.resources.artifact_cursors.issue(original)
        model = scripted_model(
            [
                tool_call("read_artifact_by_cursor", {"cursor": cursor}, call_id="exact"),
                text_result("Read original"),
            ]
        )
        runtime = await create_runtime(tmp_path, state, {"read_artifact": read}, model)
        try:
            result = await runtime.invoke(
                stage_request().model_copy(update={"result_artifacts": {}})
            )
            assert result.failure is None
            with pytest.raises(ToolInputError, match="expired"):
                await read.by_cursor(cursor=cursor)
        finally:
            await runtime.finalize(datetime.now(UTC) + timedelta(seconds=2))

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"namespace": "inputs"},
        {"name": "report"},
        {"namespace": "inputs", "name": "report"},
        {
            "namespace": "inputs",
            "name": "report",
            "start_line": 2,
            "max_lines": 1,
            "line_offset": 0,
        },
        {"start_line": None, "max_lines": None, "line_offset": None},
    ],
)
def test_matching_cursor_assertions_preserve_nondefault_page(tmp_path, extra):
    async def scenario():
        state, client = WorkerState(), MemoryArtifactClient()
        original = client.seed("inputs", "report", "text/plain", b"old-head\nold-tail\n")
        read = (await make_tools(tmp_path, client, state))["read_artifact"]
        first = await read("inputs", "report", max_lines=1)
        client.seed("inputs", "report", "text/plain", b"new-head\nnew-tail\n")
        args = dict(cursor=first["nextCursor"], **extra)
        continued = await FunctionTool(read.by_cursor).run_async(args=args, tool_context=None)
        assert continued["artifact"]["revision"] == original.revision
        assert continued["text"] == "old-tail\n"
        assert read.by_cursor.contractor_repeat_rule(args) == read.by_cursor.contractor_repeat_rule(
            {"cursor": first["nextCursor"]}
        )

    asyncio.run(scenario())


def test_null_fresh_window_retains_defaults(tmp_path):
    async def scenario():
        client = MemoryArtifactClient()
        client.seed("inputs", "report", "text/plain", b"hello\n")
        read = (await make_tools(tmp_path, client, WorkerState()))["read_artifact"]
        result = await FunctionTool(read).run_async(
            args={
                "namespace": "inputs",
                "name": "report",
                "start_line": None,
                "max_lines": None,
                "line_offset": None,
            },
            tool_context=None,
        )
        assert result["text"] == "hello\n"

    asyncio.run(scenario())


def test_matching_cursor_preserves_partial_utf8_line_and_checks_values_before_io(tmp_path):
    async def scenario():
        client = MemoryArtifactClient()
        text = "ä" * (128 * 1024) + "\ntail\n"
        original = client.seed("inputs", "report", "text/plain", text.encode())
        read = (await make_tools(tmp_path, client, WorkerState()))["read_artifact"]
        first = await read("inputs", "report", max_lines=1)
        assert first["partialLine"]
        client.seed("inputs", "report", "text/plain", b"different\n")
        before = client.read_calls
        for extra in (
            {"start_line": True},
            {"max_lines": "1"},
            {"line_offset": -1},
            {"namespace": 1},
            {"name": False},
            {"max_lines": 200},
        ):
            with pytest.raises(ToolInputError, match="conflicts with cursor"):
                await read.by_cursor(cursor=first["nextCursor"], **extra)
        assert client.read_calls == before
        pieces = [first["text"]]
        page = first
        while page["partialLine"]:
            page = await read.by_cursor(
                cursor=page["nextCursor"], namespace="inputs", name="report"
            )
            assert page["artifact"]["revision"] == original.revision
            pieces.append(page["text"])
        assert "".join(pieces) == text.splitlines(keepends=True)[0]

    asyncio.run(scenario())


def test_new_worker_resumes_complete_line_without_persisting_cursor(tmp_path):
    async def scenario():
        client = MemoryArtifactClient()
        original = client.seed("inputs", "report", "text/plain", b"one\ntwo\nthree\n")
        first_state = WorkerState()
        first_tools = await make_tools(tmp_path, client, first_state)
        first = await FunctionTool(first_tools["read_artifact"]).run_async(
            args=dict(namespace="inputs", name="report", max_lines=1), tool_context=None
        )
        first_state.resources.artifact_cursors.reset()
        next_tools = await make_tools(tmp_path, client, WorkerState())
        reader = FunctionTool(next_tools["read_artifact"])
        before = client.read_calls
        with pytest.raises(ToolInputError, match="expired"):
            await FunctionTool(next_tools["read_artifact"].by_cursor).run_async(
                args=dict(cursor=first["nextCursor"]), tool_context=None
            )
        assert client.read_calls == before
        resumed = await reader.run_async(
            args=dict(
                namespace="inputs", name="report", start_line=first["endLine"] + 1, max_lines=1
            ),
            tool_context=None,
        )
        assert resumed["artifact"]["revision"] == original.revision
        assert resumed["text"] == "two\n"
        last = await FunctionTool(next_tools["read_artifact"].by_cursor).run_async(
            args=dict(cursor=resumed["nextCursor"]),
            tool_context=None,
        )
        assert last["text"] == "three\n" and last["nextCursor"] is None
        assert last["artifact"]["revision"] == original.revision

    asyncio.run(scenario())
