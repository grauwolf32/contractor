"""Model-visible operation references through real ADK and claim source preparation."""

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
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
from test_http_selected_evidence import EvidenceTransport, result_tool
from test_security_findings_toolset import FakeFindingClient, _settings, _workspace
from test_source_preparation_admission import add_capture, preparer
from test_trace_findings import capture

from contractor_runtime.artifacts import ArtifactClient, ArtifactTransportError
from contractor_runtime.contracts.artifacts import ArtifactRef
from contractor_runtime.core.diagnostics import bind_correlation
from contractor_runtime.projectfs.storage import WorkspaceStorageError
from contractor_runtime.toolsets.audit_results.evidence import EvidenceTool
from contractor_runtime.toolsets.common.http_capture import RecentHTTPCaptures
from contractor_runtime.toolsets.common.operations import (
    MAX_OPERATION_BYTES,
    OPERATION_MEDIA_TYPE,
    Observation,
    ObservedResult,
    OperationSources,
    Snapshot,
    WorkspaceWindow,
    freeze_observation,
)
from contractor_runtime.toolsets.common.sources import SourceArgumentError, parse_sources
from contractor_runtime.toolsets.common.versions import (
    MAX_SELECTED_VERSION_BYTES,
    MAX_SELECTED_VERSIONS,
)
from contractor_runtime.toolsets.filesystem.tools import ReadWorkspaceFileTool, _FilesystemSession
from contractor_runtime.toolsets.http.tools import HTTPRequestTool
from contractor_runtime.toolsets.security_findings.facades import GeneralFindingsToolsetFactory


@pytest.mark.parametrize("by_input", [False, True])
def test_adk_reads_then_cites_exact_revision_from_fact_and_finding(tmp_path, by_input):
    async def scenario():
        state = WorkerState()
        tools = await selected_tools(tmp_path, FakeArtifactClient(), state)
        archive = EvidenceTransport()

        class ProjectTransport(FakeFindingClient):
            async def request(self, method, path, **kwargs):
                if method == "PUT":
                    return await archive.request(method, path, **kwargs)
                return await super().request(method, path, **kwargs)

        transport = ProjectTransport()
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
                    "read_input" if by_input else "read_artifact",
                    {"name": "source"} if by_input else {"namespace": "inputs", "name": "source"},
                    call_id="abc",
                ),
                tool_call("fact", {**claim, "sources": [{"operationId": 1}]}, call_id="report-a"),
                tool_call(
                    "finding", {**claim, "sources": '[{"operationId":1}]'}, call_id="report-b"
                ),
                tool_call("fact", {**claim, "sources": [{"operationId": 2}]}, call_id="invalid"),
                tool_call(
                    "read_artifact", {"namespace": "inputs", "name": "unused"}, call_id="unused"
                ),
                terminal_text("Done"),
            ],
        )
        runtime = await create_runtime(tmp_path, state, tools, model)
        try:
            completed = await runtime.invoke(
                stage_request().model_copy(
                    update={
                        "artifacts": {
                            "source": ArtifactRef(
                                namespace="inputs", name="source", revision="read-r1"
                            )
                        }
                    }
                )
            )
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
            assert len(archive.values) == 1
            path, raw = next(iter(archive.values.items()))
            record = json.loads(raw)
            assert record["operationId"] == 1
            assert record["toolset"] == "run-artifacts@1"
            assert record["tool"] == "read_artifact"
            assert record["result"]["artifact"] == transport.requests[0]["evidenceRefs"][0]
            assert record["arguments"]["name"] == "source"
            assert "Cursor" not in raw.decode()
            assert transport.requests[0]["operationRefs"] == transport.requests[1]["operationRefs"]
            assert path.endswith("/" + transport.requests[0]["operationRefs"][0]["name"])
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
        cache.remember(
            number,
            freeze_observation(
                page, "read_file", number, "a", "allocation-1", "2026-12-13T00:00:00Z", 5, ()
            ),
        )
        with pytest.raises(SourceArgumentError, match="operationId"):
            await selected.prepare([{"operationId": number}], "a")
        cache.begin_response()
        selected.workspace = AsyncMock()
        selected.workspace.capture_source_file.return_value = capture(text, text)
        with pytest.raises(SourceArgumentError, match="lines"):
            await selected.prepare([{"operationId": number, "lines": [1, 2]}], "a")
        calls = [{"operationId": number, "lines": [2, 2]}]

        async def store(target, **kwargs):
            writes.append(json.loads(kwargs["data"]))
            return SimpleNamespace(artifact=target.model_copy(update={"revision": "proof-1"}))

        selected.client.write_artifact = store
        refs = await selected.prepare(calls, "a")
        assert len(refs) == 3
        assert writes[1]["tool"] == "read_file"
        assert "lines" not in writes[1]["result"]
        assert writes[0]["source"]["startLine"] == writes[0]["source"]["endLine"] == 2
        assert writes[0]["workspace"]["digest"] == page.source.digest
        selected.workspace.capture_source_file.return_value = capture(
            "a=4\nb=2\nc=3\n", "a=4\nb=2\nc=3\n"
        )
        with pytest.raises(SourceArgumentError, match="changed"):
            await selected.prepare_for_finding(calls, "a")
        selected.workspace.capture_source_file.side_effect = WorkspaceStorageError(
            "workspace_source_unavailable"
        )
        with pytest.raises(SourceArgumentError, match="mapping"):
            await selected.prepare(calls, "a")
        assert len(writes) == 2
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
        cache.remember(
            number,
            freeze_observation(
                result,
                "http_request",
                number,
                "invocation-1",
                "allocation-1",
                "2026-12-13T00:00:00Z",
                5,
                (),
            ),
        )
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
        assert len(accepted["sourceSelectors"]) == 1 and len(accepted["sources"]) == 2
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
        cache.remember(number, Observation(ref, b"{}", "operation-test"))
        selected.client.write_artifact = AsyncMock(
            return_value=SimpleNamespace(
                artifact=ArtifactRef(namespace="worker", name="operation-test", revision="r3")
            )
        )
        cache.begin_response()
        resources.selected_versions.observe(later)
        assert (await selected.prepare([{"operationId": number}], "a"))[0] == ref
        assert resources.selected_versions.current("reports", "data") == later
        with pytest.raises(SourceArgumentError, match="lines"):
            await selected.prepare([{"operationId": number, "lines": [1, 1]}], "a")
        cache.clear()
        cache.begin_response()
        assert cache.admit() > number
        with pytest.raises(SourceArgumentError, match="operationId"):
            await selected.prepare([{"operationId": number}], "a")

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
            cache.remember(
                n,
                Observation(
                    WorkspaceWindow(file=path, digest="d", start=1, end=n), b"{}", "operation-test"
                ),
            )
        cache.begin_response()
        assert cache.lookup(numbers[-1]) is None
        assert cache.lookup(numbers[0]).source.end == numbers[0]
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
                if method == "PUT" or (method == "GET" and "/source-proof-" in path):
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
            assert len(results[1]["sourceSelectors"]) == 2
            assert len(project.requests[0]["operationRefs"]) == 1
            record = project.requests[0]["operationRefs"][0]
            assert sum(k.endswith("/" + record["name"]) for k in audit.values) == 1
            assert any(row["ref"]["name"] == record["name"] for row in results[1]["sources"])
            [(path, raw)] = [(k, v) for k, v in audit.values.items() if "/source-proof-" in k]
            proof = json.loads(raw)
            assert proof["source"]["startLine"] == proof["source"]["endLine"] == 2
            [project_ref] = [
                ref
                for ref in project.requests[0]["evidenceRefs"]
                if ref["name"].startswith("source-proof-")
            ]
            assert path.endswith("/" + project_ref["name"])
            [check_ref] = [
                row["ref"]
                for row in results[1]["sources"]
                if row["ref"]["name"].startswith("source-proof-")
            ]
            assert check_ref["name"] == project_ref["name"]
            assert check_ref["revision"] == project_ref["revision"]
        finally:
            await runtime.finalize(datetime.now(UTC) + timedelta(seconds=5))

    asyncio.run(scenario())


def test_shared_operation_history():
    from contractor_runtime.digests import sha256_digest

    fixture = json.loads(
        (Path(__file__).parents[2] / "api/testdata/operation-history.json").read_text()
    )
    record = fixture["record"]
    value = ObservedResult(
        {"nextCursor": "never-copy"},
        None,
        toolset=record["toolset"],
        arguments=record["arguments"],
        output=record["result"],
    )
    operation = freeze_observation(
        value,
        record["tool"],
        2,
        record["invocationId"],
        record["allocationId"],
        record["startedAt"],
        record["durationUs"],
        ("never-copy",),
    )
    assert operation.name == fixture["runRef"]["name"]
    assert json.loads(operation.record) == record
    assert isinstance(operation.source, Snapshot)
    assert record["operationId"] == 2
    exact = fixture["history"]["operations"][0]
    assert exact["digest"] == sha256_digest(operation.record)
    assert exact["sizeBytes"] == len(operation.record)
    assert exact["mediaType"] == OPERATION_MEDIA_TYPE
    assert fixture["maxRecordBytes"] == MAX_OPERATION_BYTES
    assert fixture["maxHistoryBytes"] == MAX_SELECTED_VERSION_BYTES
    assert (
        len(parse_sources([{"operationId": n + 1} for n in range(fixture["maxOperations"])])) == 256
    )


def test_snapshot_listing_has_stable_material_and_distinct_call_identity():
    from contractor_runtime.toolsets.run_artifacts.tools import ListArtifactsTool

    async def scenario():
        client = AsyncMock()
        client.list_artifact_page.return_value = SimpleNamespace(
            artifacts=[ArtifactRef(namespace="inputs", name="document")], next_cursor="not-exported"
        )
        tool = ListArtifactsTool(client, WorkerState().metrics, ())
        page = await tool(namespace="inputs")
        first, second = [
            freeze_observation(
                page, "list_artifacts", n, "call", "slot", "2026-12-13T00:00:00Z", n, ()
            )
            for n in (1, 2)
        ]
        assert first.name != second.name and first.source == second.source
        page["artifacts"][0]["name"] = "edited"
        assert b"document" in first.record
        assert b"not-exported" not in first.record
        assert b"not-exported" not in first.source.data
        assert (
            freeze_observation(page, "list_artifacts", 3, "call", "slot", "now", 1, ("edited",))
            is None
        )
        page.output["artifacts"] = ["x" * MAX_OPERATION_BYTES]
        assert freeze_observation(page, "list_artifacts", 4, "call", "slot", "now", 1, ()) is None
        prepared, resources, writes = preparer()
        cache = resources.operation_sources
        cache.remember(cache.admit(), first)
        cache.begin_response()
        with pytest.raises(SourceArgumentError, match="limit"):
            await prepared.prepare([{"operationId": 1}], "call", max_sources=1)
        assert not writes

        async def write(target, **kwargs):
            writes.append(kwargs["data"])
            return SimpleNamespace(artifact=target.model_copy(update={"revision": "exact"}))

        prepared.client.write_artifact = write
        refs = await prepared.prepare([{"operationId": 1}], "call")
        assert len(refs) == 2 and writes == [first.source.data, first.record]
        assert json.loads(writes[0])["result"]["artifacts"][0]["name"] == "document"
        assert resources.selected_versions.current("inputs", "document") is None

    asyncio.run(scenario())


def test_parallel_operation_publication_reconciles_lost_reply_and_rejects_mismatch():
    from contractor_runtime.toolsets.common.artifact_write import ArtifactReconciliationFailed

    async def scenario():
        ref = ArtifactRef(namespace="worker", name="operation-test", revision="saved")
        observation = Observation(ref, b'{"result":1}', ref.name)
        client = AsyncMock()
        client.write_artifact.side_effect = ArtifactTransportError("lost reply")
        client.read_artifact.return_value = SimpleNamespace(
            artifact=ref,
            media_type=OPERATION_MEDIA_TYPE,
            data=observation.record,
        )

        async def submit():
            return await observation.publication.publish(client, "worker", observation)

        refs = await asyncio.gather(*(submit() for _ in range(8)))
        assert refs == [ref] * 8
        assert client.write_artifact.await_count == 2
        assert all(
            call.kwargs["data"] == observation.record
            for call in client.write_artifact.await_args_list
        )
        client.read_artifact.assert_awaited_once()
        other = Observation(ref, b'{"result":2}', ref.name)
        with pytest.raises(ArtifactReconciliationFailed):
            await other.publication.publish(client, "worker", other)
        assert other.publication.ref is None

    asyncio.run(scenario())


def test_proof_reuse_uses_exact_bytes_across_positions_and_checks_conflicts():
    from contractor_runtime.toolsets.common.artifact_write import ArtifactReconciliationFailed

    async def scenario():
        selected, resources, _ = preparer()
        store = EvidenceTransport(lose_reply=True)
        selected.client = ArtifactClient("allocation-1", store)
        revision = "r1"

        async def source(file, start, end):
            return {
                "source": {
                    "artifact": {"namespace": "inputs", "name": "document", "revision": revision},
                    "file": file,
                    "startLine": start,
                    "endLine": end,
                },
                "text": "a" * (MAX_OPERATION_BYTES + 1),
            }

        resources.source_evidence = source
        first = {"kind": "code", "file": "document.txt", "start_line": 1, "end_line": 1}
        second = {**first, "start_line": 2, "end_line": 2}
        _, one, two = await selected.prepare([first, second], "invocation")
        assert one.name != two.name
        refs, _, _ = await selected.prepare_for_finding([second, first], "invocation")
        assert refs[1:] == [two, one]
        assert len(store.values) == 2

        revision = "r2"
        _, changed = await selected.prepare([first], "invocation")
        assert changed.name != one.name and len(store.values) == 3
        path = next(p for p in store.values if p.endswith("/" + changed.name))
        store.values[path] = b"unrelated content"
        with pytest.raises(ArtifactReconciliationFailed):
            await selected.prepare([first], "invocation")

    asyncio.run(scenario())


def test_typed_claim_cannot_silently_substitute_assigned_or_later_revision():
    selected, resources, writes = preparer()
    versions = resources.selected_versions
    first = ArtifactRef(namespace="reports", name="data", revision="r1")
    second = first.model_copy(update={"revision": "r2"})
    selector = {"kind": "artifact", "namespace": "reports", "name": "data"}
    versions.assign([first])
    assert selected._resolve([selector], None)[0][0][0] == first
    versions.observe(second)
    with pytest.raises(SourceArgumentError, match="operationId"):
        selected._resolve([selector], None)
    # Even returning to the assigned version does not resolve the ambiguity.
    versions.observe(first)
    with pytest.raises(SourceArgumentError, match="operationId"):
        selected._resolve([selector], None)
    assert versions.selected(first.namespace, first.name) == first
    cache = resources.operation_sources
    number = cache.admit()
    cache.remember(number, Observation(second, b"{}", "operation-test"))
    cache.begin_response()
    assert selected._resolve([{"operationId": number}], None)[0][0][0] == second
    assert not writes
    versions.clear()
    versions.observe(second)
    assert selected._resolve([selector], None)[0][0][0] == second
