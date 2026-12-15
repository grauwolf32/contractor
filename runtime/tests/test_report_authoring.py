"""Fixed report authoring uses the ordinary publisher and version authority."""

import asyncio
from types import SimpleNamespace

import grpc
import pytest
from fakes.worker_state import WorkerState
from test_text_artifacts_toolset import SECRET, MemoryArtifactClient, make_tools

from contractor_runtime.artifacts import ArtifactAPIError, ArtifactTransportError
from contractor_runtime.contracts.artifacts import ArtifactRef
from contractor_runtime.core.input_errors import ToolInputError
from contractor_runtime.toolsets.text_artifacts.tools import MAX_TEXT_WRITE_BYTES
from contractor_runtime.worker.function_tools import ContractorFunctionTool


def test_report_schema_and_model_boundary_expose_only_required_text(tmp_path):
    async def scenario():
        client, state = MemoryArtifactClient(), WorkerState()
        tools = await make_tools(tmp_path, client, state)
        tool = ContractorFunctionTool(tools["write_report"], logical_invocation_id=lambda _: "run")
        declaration = tool._get_declaration()
        assert declaration.name == "write_report"
        schema = declaration.parameters_json_schema
        assert set(schema["properties"]) == {"text"}
        assert schema["required"] == ["text"]
        for name in ["name", "namespace", "media_type", "revision", "expected_revision"]:
            with pytest.raises(ToolInputError, match="undeclared"):
                await tool.run_async(
                    args={"text": "report", name: None},
                    tool_context=SimpleNamespace(invocation_id="sdk"),
                )
        assert not client.bindings

    asyncio.run(scenario())


def test_report_shares_cas_bases_and_exact_provenance_with_generic_writer(tmp_path):
    async def scenario():
        client, state = MemoryArtifactClient(), WorkerState()
        tools = await make_tools(tmp_path, client, state)
        versions = state.resources.selected_versions
        report, generic = tools["write_report"], tools["write_text_artifact"]
        first = await report("# First")
        assert first["artifact"]["namespace"] == "worker-space"
        assert first["artifact"]["name"] == "report"
        assert first["mediaType"] == "text/markdown"
        versions.begin_response()
        second = await generic("report", "# Second", "text/markdown")
        with pytest.raises(ValueError, match="CAS"):
            await report("# Stale sibling")
        versions.begin_response()
        client.seed("worker-space", "report", "text/markdown", b"# External")
        with pytest.raises(ValueError, match="CAS"):
            await report("# Stale external")
        assert versions.base("worker-space", "report") == second["artifact"]["revision"]
        await tools["read_artifact"]("worker-space", "report")
        versions.begin_response()
        final = await report("# Reviewed")
        assert final["artifact"]["revision"] != first["artifact"]["revision"]
        assert final["artifact"]["revision"] in {ref.revision for ref in report.known_exact_refs}
        assert state.metrics.counters["tool_calls.write_report"] == 4
        assert state.metrics.counters["tool_calls.write_text_artifact"] == 1
        assert client.bindings[("worker-space", "report")].data == b"# Reviewed"

    asyncio.run(scenario())


@pytest.mark.parametrize("text", [None, {}, "\ud800", "é" * (MAX_TEXT_WRITE_BYTES // 2 + 1)])
def test_report_rejects_bad_text_before_any_write(tmp_path, text):
    async def scenario():
        client, state = MemoryArtifactClient(), WorkerState()
        tools = await make_tools(tmp_path, client, state)
        with pytest.raises(ToolInputError):
            await tools["write_report"](text)
        assert client.write_calls == 0
        assert not client.bindings
        assert state.metrics.counters["tool_calls.write_report"] == 1
        assert state.metrics.counters["tool_errors"] == 1

    asyncio.run(scenario())


def test_report_exact_utf8_byte_boundary_and_redacted_single_call(tmp_path):
    async def scenario():
        client, state = MemoryArtifactClient(), WorkerState()
        tools = await make_tools(tmp_path, client, state)
        text = SECRET + "é" * ((MAX_TEXT_WRITE_BYTES - len(SECRET)) // 2)
        text += "x" * (MAX_TEXT_WRITE_BYTES - len(text.encode()))
        result = await tools["write_report"](text)
        assert result["size"] == MAX_TEXT_WRITE_BYTES
        assert client.bindings[("worker-space", "report")].data == text.encode()
        assert len(state.metrics.tool_calls) == 1
        retained = repr(state.metrics.snapshot()) + repr(
            state.metrics.build_report(report_id="report", duration_ms=1)
        )
        assert SECRET not in retained
        assert text not in retained
        assert state.metrics.tool_calls[0].tool == "write_report"
        await tools["write_report"].close()
        assert tools["write_report"]._secrets == ()

    asyncio.run(scenario())


def test_report_reconciles_lost_reply_without_double_counting_or_new_revision(tmp_path):
    class LostReplyClient(MemoryArtifactClient):
        async def write_artifact(self, target, *, data, media_type, expected_revision):
            if self.write_calls == 0:
                await super().write_artifact(
                    target, data=data, media_type=media_type, expected_revision=expected_revision
                )
                raise ArtifactTransportError("lost committed reply")
            self.write_calls += 1
            raise ArtifactAPIError(grpc.StatusCode.FAILED_PRECONDITION, "artifact_conflict", False)

    async def scenario():
        client, state = LostReplyClient(), WorkerState()
        tools = await make_tools(tmp_path, client, state)
        result = await tools["write_report"]("# Exact é😀")
        stored = client.bindings[("worker-space", "report")]
        assert result["artifact"]["revision"] == stored.revision
        assert result["mediaType"] == "text/markdown"
        assert stored.data == "# Exact é😀".encode()
        assert client.write_calls == 2
        assert len(client.history) == 1
        assert state.metrics.counters["tool_calls.write_report"] == 1
        assert state.resources.selected_versions.base("worker-space", "report") == stored.revision

    asyncio.run(scenario())


@pytest.mark.parametrize("code", ["allocation_write_fenced", "artifact_access_denied"])
def test_report_does_not_retry_definite_authority_denial(tmp_path, code):
    class DeniedClient(MemoryArtifactClient):
        async def write_artifact(self, target, **kwargs):
            assert target == ArtifactRef(namespace="worker-space", name="report")
            assert kwargs["media_type"] == "text/markdown"
            self.write_calls += 1
            raise ArtifactAPIError(grpc.StatusCode.PERMISSION_DENIED, code, False)

    async def scenario():
        client, state = DeniedClient(), WorkerState()
        tools = await make_tools(tmp_path, client, state)
        with pytest.raises(ArtifactAPIError) as caught:
            await tools["write_report"]("# Denied")
        assert caught.value.code == code
        assert client.write_calls == 1
        assert not client.bindings
        assert state.resources.selected_versions.base("worker-space", "report") is None

    asyncio.run(scenario())


def test_report_cancellation_propagates_without_detached_write(tmp_path):
    async def scenario():
        entered = asyncio.Event()

        class BlockedClient(MemoryArtifactClient):
            async def write_artifact(self, target, **kwargs):
                self.write_calls += 1
                entered.set()
                await asyncio.Future()

        client, state = BlockedClient(), WorkerState()
        tools = await make_tools(tmp_path, client, state)
        task = asyncio.create_task(tools["write_report"]("# Pending"))
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert task.done()
        assert client.write_calls == 1
        assert not client.bindings
        assert state.resources.selected_versions.base("worker-space", "report") is None

    asyncio.run(scenario())
