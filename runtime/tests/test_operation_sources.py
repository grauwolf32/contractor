"""Model-visible operation references through real ADK and claim source preparation."""

import asyncio
import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fakes.model import tool_call
from fakes.worker_state import WorkerState
from test_adk_runtime import (
    CapturingScriptedLlm,
    FakeArtifactClient,
    create_runtime,
    selected_tools,
    stage_request,
    terminal_text,
)
from test_http_selected_evidence import result_tool
from test_security_findings_toolset import FakeFindingClient, _settings, _workspace
from test_source_preparation_admission import add_capture, preparer
from test_trace_findings import capture

from contractor_runtime.artifacts import ArtifactClient
from contractor_runtime.contracts import ArtifactRef
from contractor_runtime.core.diagnostics import bind_correlation
from contractor_runtime.projectfs.storage import WorkspaceStorageError
from contractor_runtime.toolsets.audit_results.evidence import EvidenceTool
from contractor_runtime.toolsets.common.http_capture import RecentHTTPCaptures
from contractor_runtime.toolsets.common.operations import (
    ObservedResult,
    OperationSources,
    WorkspaceWindow,
)
from contractor_runtime.toolsets.common.sources import SourceArgumentError, parse_sources
from contractor_runtime.toolsets.common.versions import MAX_SELECTED_VERSIONS
from contractor_runtime.toolsets.filesystem.tools import ReadWorkspaceFileTool, _FilesystemSession
from contractor_runtime.toolsets.http.tools import HTTPRequestTool
from contractor_runtime.toolsets.security_findings.facades import GeneralFindingsToolsetFactory


def test_adk_reads_then_cites_exact_revision_from_fact_and_finding(tmp_path):
    async def scenario():
        state = WorkerState()
        tools = await selected_tools(tmp_path, FakeArtifactClient(), state)
        transport = FakeFindingClient()
        tools.update(
            await GeneralFindingsToolsetFactory(
                lambda *_: ArtifactClient("allocation-1", transport)
            ).create_selected(
                selected=["fact", "finding"],
                allocation_id="allocation-1",
                run_id="run-1",
                namespace="builder",
                runtime_settings=_settings(),
                workspace=_workspace(),
                resources=state.resources,
            )
        )
        claim = {"title": "Version", "description": "As printed in the document"}
        model = CapturingScriptedLlm(
            model="deterministic-fake",
            responses=[
                tool_call(
                    "read_artifact", {"namespace": "inputs", "name": "source"}, call_id="abc"
                ),
                tool_call("fact", {**claim, "sources": [{"operationId": 1}]}, call_id="report-a"),
                tool_call(
                    "finding", {**claim, "sources": '[{"operationId":1}]'}, call_id="report-b"
                ),
                tool_call("fact", {**claim, "sources": [{"operationId": 2}]}, call_id="invalid"),
                terminal_text("Done"),
            ],
        )
        runtime = await create_runtime(tmp_path, state, tools, model)
        try:
            completed = await runtime.invoke(stage_request())
            assert completed.failure is None
            results = [
                json.loads(m["content"])
                for m in model.payloads[4]["messages"]
                if m["role"] == "tool"
            ]
            assert [r["operationId"] for r in results] == [1, 2, 3, 4]
            assert results[3]["ok"] is False
            assert len(transport.requests) == 2, results
            for request in transport.requests:
                assert request["evidenceRefs"] == [
                    {"namespace": "inputs", "name": "source", "revision": "read-r1"}
                ]
                assert "operationId" not in json.dumps(request)
            assert state.resources.operation_sources.lookup(1) is None
        finally:
            await runtime.finalize(datetime.now(UTC) + timedelta(seconds=5))

    asyncio.run(scenario())


def test_workspace_selects_only_complete_lines_and_detects_change_before_publication():
    async def scenario():
        selected, resources, writes = preparer()
        text = "a=1\nb=2\nc=3\n"
        reader = AsyncMock()
        reader.read_text.return_value = text
        read = ReadWorkspaceFileTool(_FilesystemSession(reader), resources.metrics)
        page = await read(path="src/app.py", start_line=2, max_lines=2, with_line_numbers=True)
        assert isinstance(page, ObservedResult)
        assert "digest" not in json.dumps(page)
        cache = resources.operation_sources
        number = cache.admit()
        cache.remember(number, page.source)
        with pytest.raises(SourceArgumentError, match="operationId"):
            await selected.prepare([{"operationId": number}], "a", "b")
        cache.begin_response()
        selected.workspace = AsyncMock()
        selected.workspace.capture_source_file.return_value = capture(text, text)
        with pytest.raises(SourceArgumentError, match="lines"):
            await selected.prepare([{"operationId": number, "lines": [1, 2]}], "a", "b")
        calls = [{"operationId": number, "lines": [2, 2]}]

        async def store(target, **kwargs):
            writes.append(json.loads(kwargs["data"]))
            return SimpleNamespace(artifact=target.model_copy(update={"revision": "proof-1"}))

        selected.client.write_artifact = store
        refs = await selected.prepare(calls, "a", "b")
        assert len(refs) == 2
        assert writes[0]["source"]["startLine"] == writes[0]["source"]["endLine"] == 2
        assert writes[0]["workspace"]["digest"] == page.source.digest
        selected.workspace.capture_source_file.return_value = capture(
            "a=4\nb=2\nc=3\n", "a=4\nb=2\nc=3\n"
        )
        with pytest.raises(SourceArgumentError, match="changed"):
            await selected.prepare_for_finding(calls, "a", "c")
        selected.workspace.capture_source_file.side_effect = WorkspaceStorageError(
            "workspace_source_unavailable"
        )
        with pytest.raises(SourceArgumentError, match="mapping"):
            await selected.prepare(calls, "a", "d")
        assert len(writes) == 1
        reader.read_text.return_value = "x" * (256 * 1024)
        partial = await read("src/app.py")
        assert partial["truncated"] and not isinstance(partial, ObservedResult)
        await read.close()

    asyncio.run(scenario())


def test_http_operation_uses_original_capture_and_acceptance_owner():
    async def scenario():
        _, tool, transport, _, _ = result_tool(RecentHTTPCaptures())
        resources = tool.evidence.resources
        await add_capture(resources, 1, body_bytes=3)
        cache = resources.operation_sources
        cache.admit()
        number = cache.admit()
        session = SimpleNamespace(
            metric_secrets=(),
            request_body_limit=1024,
            request=AsyncMock(
                return_value={
                    "request_id": 1,
                    "status": 200,
                    "body_kind": "text",
                    "content_length": 3,
                    "redirects": 0,
                    "retries": 0,
                }
            ),
        )
        result = await HTTPRequestTool(session, resources.metrics)("https://example.invalid/")
        cache.remember(number, result.source)
        cache.begin_response()
        context = SimpleNamespace(invocation_id="invocation-1", function_call_id="record")
        args = dict(
            item_key="check-authz",
            interpretation="An archived response",
            sources=[{"operationId": number}],
            tool_context=context,
        )
        accepted = await tool.evidence(**args)
        assert accepted["persistence"] == "accepted"
        assert json.loads(next(iter(transport.values.values())))["capture"]["request_id"] == "1"
        with pytest.raises(SourceArgumentError, match="duplicate"):
            await tool.evidence(
                **{**args, "sources": [*args["sources"], {"kind": "http", "request_id": 1}]}
            )
        resources.http_captures.clear("http")
        with pytest.raises(SourceArgumentError, match="unavailable"):
            await tool.evidence(**args)
        assert len(transport.receipts) == 1
        session.request.assert_awaited_once()

    asyncio.run(scenario())


def test_exact_read_never_rewinds_write_bases_or_grants_new_ones():
    async def scenario():
        selected, resources, _ = preparer()
        ref = ArtifactRef(namespace="reports", name="data", revision="r1")
        later = ref.model_copy(update={"revision": "r2"})
        cache = resources.operation_sources
        number = cache.admit()
        cache.remember(number, ref)
        cache.begin_response()
        resources.selected_versions.observe(later)
        assert await selected.prepare([{"operationId": number}], "a", "b") == [ref]
        assert resources.selected_versions.current("reports", "data") == later
        with pytest.raises(SourceArgumentError, match="lines"):
            await selected.prepare([{"operationId": number, "lines": [1, 1]}], "a", "b")
        cache.clear()
        cache.begin_response()
        assert cache.admit() > number
        with pytest.raises(SourceArgumentError, match="operationId"):
            await selected.prepare([{"operationId": number}], "a", "b")

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "bad",
    [{"operationId": v} for v in (0, -1, True, "1", 1.0, 2**53, None)]
    + [
        {"operationId": 1, "lines": v}
        for v in (None, [], [1], [1, 2, 3], [2, 1], [True, 1], [0, 1])
    ]
    + [{"operationId": 1, "kind": "http", "request_id": 1}, {"operationId": 1, "revision": "r1"}],
)
def test_operation_arguments_are_closed_and_strict(bad):
    for value in ([bad], json.dumps([bad])):
        with pytest.raises(SourceArgumentError):
            parse_sources(value)


def test_cache_honors_both_bounds_and_parallel_completion_order():
    for path in ("x", "界" * 500):
        cache = OperationSources()
        numbers = [cache.admit() for _ in range(MAX_SELECTED_VERSIONS + 1)]
        for n in reversed(numbers):
            cache.remember(n, WorkspaceWindow(file=path, digest="d", start=1, end=n))
        cache.begin_response()
        assert cache.lookup(numbers[-1]) is None
        assert cache.lookup(numbers[0]).end == numbers[0]
        assert (cache.lookup(numbers[-2]) is None) == (len(path) > 1)


def test_adk_file_selection_reused_by_check_and_project(tmp_path):
    async def scenario():
        state = WorkerState()
        tools = await selected_tools(tmp_path, FakeArtifactClient(), state)
        collector, _, audit, _, _ = result_tool(state.resources.http_captures)
        workspace = AsyncMock()
        text = "first\nsecond\nthird\n"
        workspace.read_text.return_value = text
        source = capture(text, text)
        workspace.capture_source_file.return_value = source
        ref = source.source_ref
        audit.values[f"/{ref.namespace}/{ref.name}"] = text.encode()

        class ProjectTransport(FakeFindingClient):
            async def request(self, method, path, **kwargs):
                if method == "PUT":
                    return await audit.request(method, path, **kwargs)
                return await super().request(method, path, **kwargs)

        project = ProjectTransport()
        tools["read_file"] = ReadWorkspaceFileTool(_FilesystemSession(workspace), state.metrics)
        tools["evidence"] = EvidenceTool(
            lambda: collector,
            ArtifactClient("allocation-1", audit),
            state.resources,
            "run-1",
            "builder",
            5,
            workspace,
        )
        tools.update(
            await GeneralFindingsToolsetFactory(
                lambda *_: ArtifactClient("allocation-1", project)
            ).create_selected(
                selected=["fact"],
                allocation_id="allocation-1",
                run_id="run-1",
                namespace="builder",
                runtime_settings=_settings(),
                workspace=_workspace(),
                resources=state.resources,
                project_workspace=workspace,
            )
        )
        selection = [{"operationId": 1, "lines": [2, 2]}]
        model = CapturingScriptedLlm(
            model="deterministic-fake",
            responses=[
                tool_call("read_file", {"path": "src/app.py"}, call_id="read"),
                tool_call(
                    "evidence",
                    {
                        "item_key": "check-authz",
                        "interpretation": "Second line",
                        "sources": selection,
                    },
                    call_id="associate",
                ),
                tool_call(
                    "fact",
                    {
                        "title": "Text",
                        "description": "Second line",
                        "sources": selection,
                    },
                    call_id="publish",
                ),
                terminal_text("Done"),
            ],
        )
        runtime = await create_runtime(tmp_path, state, tools, model)
        try:
            with bind_correlation(invocationId=collector.owner.invocation_id):
                completed = await runtime._invoke_traced(stage_request())
            assert completed.failure is None
            results = [
                json.loads(m["content"])
                for m in model.payloads[3]["messages"]
                if m["role"] == "tool"
            ]
            assert results[1].get("persistence") == "accepted", results
            assert len(audit.receipts) == len(project.requests) == 1, results
            assert len(project.requests[0]["evidenceRefs"]) == 2
            proofs = [json.loads(v) for k, v in audit.values.items() if "source-proof-" in k]
            assert len(proofs) == 2 and proofs[0] == proofs[1]
            assert proofs[0]["source"]["startLine"] == proofs[0]["source"]["endLine"] == 2
        finally:
            await runtime.finalize(datetime.now(UTC) + timedelta(seconds=5))

    asyncio.run(scenario())
