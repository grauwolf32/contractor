"""Authored JSON rejects before publication; models can correct complete bytes."""

import asyncio
from datetime import UTC, datetime, timedelta

import pytest
from fakes.model import scripted_model, text_result, tool_call
from fakes.worker_state import WorkerState
from test_adk_runtime import create_runtime, stage_request
from test_text_artifacts_toolset import MemoryArtifactClient, make_tools

from contractor_runtime.core.input_errors import ToolInputError


@pytest.mark.parametrize("media_type", ["application/json", "application/problem+json"])
@pytest.mark.parametrize(
    "invalid", [',"tail":1}', '{"a":1,"a":2}', '{"a":NaN}', "{} {}", "[" * 2000]
)
def test_invalid_json_preserves_prior_version_and_corrected_bytes(tmp_path, media_type, invalid):
    async def scenario():
        state, client = WorkerState(), MemoryArtifactClient()
        tools = await make_tools(tmp_path, client, state)
        write = tools["write_text_artifact"]
        first = await write(name="result", text='{"a":1}', media_type=media_type)
        before = client.write_calls
        with pytest.raises(ToolInputError, match="full corrected document"):
            await write(name="result", text=invalid, media_type=media_type)
        assert client.write_calls == before
        assert client.bindings[("worker-space", "result")].revision == first["artifact"]["revision"]
        assert (
            state.resources.selected_versions.base("worker-space", "result")
            == first["artifact"]["revision"]
        )
        corrected = ' {"a": 1, "tail": "☀"}\n'
        saved = await write(name="result", text=corrected, media_type=media_type)
        assert saved["artifact"]["revision"] != first["artifact"]["revision"]
        assert client.bindings[("worker-space", "result")].data == corrected.encode()
        # Raw textual evidence is not forced into a structured format.
        await write(name="evidence", text=invalid, media_type="text/plain")
        assert client.bindings[("worker-space", "evidence")].data == invalid.encode()

    asyncio.run(scenario())


def test_worker_corrects_json_tool_error_without_restarting_invocation(tmp_path):
    async def scenario():
        state, client = WorkerState(), MemoryArtifactClient()
        tools = await make_tools(tmp_path, client, state)

        def write(text, call_id):
            return tool_call(
                "write_text_artifact",
                {"name": "result", "text": text, "media_type": "application/json"},
                call_id=call_id,
            )

        model = scripted_model(
            [
                write(',"tail":1}', "invalid"),
                write('{"head":0,"tail":1}', "corrected"),
                text_result("Published complete result"),
            ]
        )
        runtime = await create_runtime(
            tmp_path,
            state,
            model=model,
            tools={"write_text_artifact": tools["write_text_artifact"]},
        )
        try:
            result = await runtime.invoke(
                stage_request().model_copy(update={"result_artifacts": {}})
            )
            assert result.failure is None
            assert client.write_calls == 1
            assert client.bindings[("worker-space", "result")].data == b'{"head":0,"tail":1}'
            assert state.metrics.tool_calls[0].error is not None
            assert state.metrics.tool_calls[1].error is None
        finally:
            await runtime.finalize(datetime.now(UTC) + timedelta(seconds=2))

    asyncio.run(scenario())


def test_cancelled_json_parse_is_joined_without_publication(tmp_path, monkeypatch):
    import threading

    from contractor_runtime.toolsets.text_artifacts import tools as authoring

    async def scenario():
        client = MemoryArtifactClient()
        tools = await make_tools(tmp_path, client, WorkerState())
        entered, cancelled = asyncio.Event(), asyncio.Event()
        release = threading.Event()
        loop = asyncio.get_running_loop()
        decode = authoring.strict_json_loads

        def blocked(text):
            loop.call_soon_threadsafe(entered.set)
            release.wait()
            return decode(text)

        monkeypatch.setattr(authoring, "strict_json_loads", blocked)
        task = asyncio.create_task(tools["write_text_artifact"]("result", "{}", "application/json"))
        try:
            await entered.wait()
            task.cancel()
            loop.call_soon(cancelled.set)
            await cancelled.wait()
            assert not task.done()
        finally:
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert client.write_calls == 0

    asyncio.run(scenario())
