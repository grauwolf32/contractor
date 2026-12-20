from __future__ import annotations

import asyncio
import hashlib
import json
from types import SimpleNamespace

import pytest
from fakes.engagement_engine import reply
from fakes.worker_state import WorkerState
from google.adk.tools import FunctionTool
from google.genai import types
from test_engagement_identity import owner_for
from test_security_findings_toolset import FakeFindingClient, _settings, _workspace
from test_tool_worker import ArtifactStore, request, tool_spec, worker

from contractor_runtime.artifacts import ArtifactClient
from contractor_runtime.contracts.artifacts import ArtifactRef
from contractor_runtime.contracts.tool_execution import ToolArgumentBinding
from contractor_runtime.core.input_errors import ToolInputError
from contractor_runtime.llm.request import _tools
from contractor_runtime.toolsets.http.probe import (
    LEDGER_SCHEMA,
    PLAN_SCHEMA,
    ProbeToolsetFactory,
)
from contractor_runtime.toolsets.security_findings.facades import (
    ProbeFindingsToolsetFactory,
    ProbeFindingTool,
)


class FindingArtifactStore(ArtifactStore):
    def __init__(self):
        super().__init__()
        self.findings = FakeFindingClient()

    async def request(self, method, path, **kwargs):
        if path.endswith("/finding-proposals"):
            return await self.findings.request(method, path, **kwargs)
        return await super().request(method, path, **kwargs)


def plan_document(requests):
    return {"schema": PLAN_SCHEMA, "requests": requests}


def probe_request(key, path, *, mode="anonymous", credential=None, body=None):
    return {
        "key": key,
        "method": "GET" if body is None else "POST",
        "url": "http://target.example" + path,
        "body_type": "none" if body is None else "json",
        "body": body,
        "auth": {"mode": mode, "credential_id": credential},
    }


async def write_json(client, namespace, name, value):
    result = await client.write_artifact(
        ArtifactRef(namespace=namespace, name=name),
        data=json.dumps(value, separators=(",", ":")).encode(),
        media_type="application/json",
        expected_revision=None,
    )
    return result.artifact.require_exact()


async def make_probe(store, owner, state):
    tools = await ProbeToolsetFactory(
        lambda allocation, _settings: ArtifactClient(allocation, store)
    ).create_selected(
        selected=["execute_probe_plan"],
        allocation_id="allocation-test",
        run_id="run-test",
        namespace="probe",
        runtime_settings=owner._settings,
        workspace=None,
        resources=state.resources,
        controlled_http=owner,
    )
    return tools["execute_probe_plan"]


def test_probe_auth_matrix_stops_after_actor_credential_rejection():
    async def scenario():
        owner, _, exchanges = owner_for(responses=[reply(401), reply(), reply(401), reply()])
        store, state = ArtifactStore(), WorkerState()
        client = ArtifactClient("allocation-test", store)
        document = plan_document(
            [
                probe_request("anonymous", "/resource"),
                probe_request(
                    "actor", "/resource", mode="actor", credential="credential-account-a"
                ),
                probe_request(
                    "cross-owner",
                    "/resource",
                    mode="cross_owner",
                    credential="credential-account-b",
                ),
                probe_request(
                    "must-not-run",
                    "/after",
                    mode="admin_control",
                    credential="credential-account-a",
                ),
            ]
        )
        plan = await write_json(client, "inputs", "plan", document)
        try:
            tool = await make_probe(store, owner, state)
            observation = await tool(plan_ref=plan.model_dump(by_alias=True))
            observation = await tool.publish_outputs(
                observation,
                {
                    "report": ArtifactRef(namespace="probe", name="report"),
                    "ledger": ArtifactRef(namespace="probe", name="ledger"),
                },
            )
            assert observation["outcome"] == "credential_rejected"
            assert [item["outcome"] for item in observation["results"]] == [
                "response",
                "response",
                "credential_rejected",
            ]
            assert observation["ledgerCount"] == 3
            assert len(observation["evidence"]) == 3
            assert len(exchanges.attempts) == 3
            first, second, third = (item.request.headers for item in exchanges.attempts)
            assert not any(name.lower() in {b"authorization", b"cookie"} for name, _ in first)
            assert (b"Cookie", b"session=private-cookie") in second
            assert (b"Authorization", b"Bearer private-token") in third

            ledger_ref = ArtifactRef.model_validate(observation["artifacts"]["ledger"])
            repeated = await make_probe(store, owner, state)
            before = len(exchanges.attempts)
            duplicate = await repeated(
                plan_ref=plan.model_dump(by_alias=True),
                ledger_ref=ledger_ref.model_dump(by_alias=True),
            )
            assert duplicate["outcome"] == "duplicate_rejected"
            assert duplicate["results"] == []
            assert duplicate["ledgerCount"] == 3
            assert len(exchanges.attempts) == before
        finally:
            await owner.close()

    asyncio.run(scenario())


def test_probe_distinct_actors_and_bodies_execute_but_exact_plan_repeat_does_not():
    async def scenario():
        owner, _, exchanges = owner_for()
        owner._assignment.routes[0].methods.append("POST")
        store, state = ArtifactStore(), WorkerState()
        client = ArtifactClient("allocation-test", store)
        requests = [
            probe_request(
                "actor-a",
                "/change",
                mode="actor",
                credential="credential-account-a",
                body={"value": 1},
            ),
            probe_request(
                "actor-b",
                "/change",
                mode="cross_owner",
                credential="credential-account-b",
                body={"value": 1},
            ),
            probe_request(
                "other-body",
                "/change",
                mode="actor",
                credential="credential-account-a",
                body={"value": 2},
            ),
        ]
        plan = await write_json(client, "inputs", "plan", plan_document(requests))
        try:
            tool = await make_probe(store, owner, state)
            observation = await tool(plan_ref=plan.model_dump(by_alias=True))
            assert observation["outcome"] == "completed"
            assert len(exchanges.attempts) == 3
            assert len({item["fingerprint"] for item in observation["results"]}) == 3

            repeated_request = {**requests[0], "key": "actor-a-repeat"}
            repeated = await write_json(
                client,
                "inputs",
                "repeat-plan",
                plan_document([requests[0], repeated_request]),
            )
            before = len(exchanges.attempts)
            duplicate = await tool(plan_ref=repeated.model_dump(by_alias=True))
            assert duplicate["outcome"] == "duplicate_rejected"
            assert duplicate["results"] == []
            assert len(exchanges.attempts) == before
        finally:
            await owner.close()

    asyncio.run(scenario())


def test_probe_ledger_exhaustion_admits_no_target_request():
    async def scenario():
        owner, _, exchanges = owner_for()
        store, state = ArtifactStore(), WorkerState()
        client = ArtifactClient("allocation-test", store)
        ledger = {
            "schema": LEDGER_SCHEMA,
            "requests": [
                {"fingerprint": hashlib.sha256(f"request-{index}".encode()).hexdigest()}
                for index in range(128)
            ],
        }
        ledger_ref = await write_json(client, "inputs", "ledger", ledger)
        plan = await write_json(
            client, "inputs", "plan", plan_document([probe_request("new", "/new")])
        )
        try:
            tool = await make_probe(store, owner, state)
            observation = await tool(
                plan_ref=plan.model_dump(by_alias=True),
                ledger_ref=ledger_ref.model_dump(by_alias=True),
            )
            assert observation["outcome"] == "ledger_exhausted"
            assert observation["results"] == []
            assert not exchanges.attempts
        finally:
            await owner.close()

    asyncio.run(scenario())


def test_probe_actual_provider_schema_has_no_model_authored_sources():
    publisher = SimpleNamespace(artifacts=object())
    declaration = FunctionTool(ProbeFindingTool(publisher))._get_declaration()
    wire = _tools([types.Tool(function_declarations=[declaration])])[0]["function"]
    schema = wire["parameters"]
    assert wire["name"] == "finding"
    assert set(schema["required"]) == {"title", "description", "url", "method", "probe_report"}
    assert "sources" not in schema["properties"]
    assert set(schema["$defs"]["MaterialSelector"]["required"]) == {"namespace", "name"}


async def run_probe_worker(tmp_path, store, owner, state):
    tool = await make_probe(store, owner, state)
    spec = tool_spec()
    spec.agent_template.execution.tool = "execute_probe_plan"
    spec.agent_template.execution.result_artifact = "report"
    spec.agent_template.execution.arguments = {
        "plan_ref": ToolArgumentBinding(source="artifact", name="plan"),
        "ledger_ref": ToolArgumentBinding(source="artifact", name="ledger", optional=True),
    }
    client = ArtifactClient(spec.allocation_id, store)
    plan = await write_json(
        client,
        "inputs",
        "plan",
        plan_document([probe_request("anonymous", "/allowed")]),
    )
    runtime = await worker(tmp_path, store, tool, spec=spec)
    stage = request(spec)
    stage.parameters = {}
    stage.artifacts = {"plan": plan}
    stage.result_artifacts["ledger"] = ArtifactRef(namespace=spec.namespace, name="ledger")
    completion = await runtime.invoke(stage)
    return spec, tool, runtime, completion


def test_shared_probe_tool_worker_and_native_finding_publish_exact_evidence(tmp_path):
    async def scenario():
        owner, _, exchanges = owner_for()
        store, probe_state = FindingArtifactStore(), WorkerState()
        spec, tool, runtime, completion = await run_probe_worker(
            tmp_path, store, owner, probe_state
        )
        try:
            assert completion.failure is None, completion
            report_ref = completion.result.artifacts["report"]
            report = json.loads(store.values[(spec.namespace, "report")][0])
            evidence = report["observation"]["evidence"]
            assert len(evidence) == 1
            assert evidence[0]["ref"]["namespace"] == "http-exchanges"
            assert evidence[0]["ref"]["revision"]
            assert completion.result.artifacts["ledger"].revision
            assert report["observation"]["ledger"]["requests"][0]["fingerprint"]
            repeated = await make_probe(store, owner, probe_state)
            plan_value = await ArtifactClient("allocation-test", store).read_artifact(
                ArtifactRef(namespace="inputs", name="plan"), max_bytes=65536
            )
            duplicate = await repeated(
                plan_ref=plan_value.artifact.model_dump(by_alias=True),
                ledger_ref=report_ref.model_dump(by_alias=True),
            )
            assert duplicate["outcome"] == "duplicate_rejected"
            assert len(exchanges.attempts) == 1
            await repeated.close()
            invocation = (await runtime.agent_state_snapshot()).state.last_completed_invocation
            assert invocation.metrics.model_calls == 0
            assert invocation.metrics.total_tokens == 0
            state = WorkerState()
            state.resources.selected_versions.observe(report_ref)
            finding = await ProbeFindingsToolsetFactory(
                lambda allocation, _settings: ArtifactClient(allocation, store)
            ).create_selected(
                selected=["finding"],
                allocation_id="research-allocation",
                run_id="research-run",
                namespace="researcher",
                runtime_settings=_settings(),
                workspace=_workspace(),
                resources=state.resources,
            )
            finding = finding["finding"]
            context = SimpleNamespace(
                invocation_id="research-invocation", function_call_id="finding-call"
            )
            with pytest.raises(ToolInputError):
                await finding(
                    title="No selected report",
                    description="Rejected before intake",
                    url="http://target.example/allowed",
                    method="GET",
                    probe_report={"namespace": spec.namespace, "name": "missing"},
                    tool_context=context,
                )
            research_client = ArtifactClient("research-allocation", store)
            invalid_reports = {
                "empty-evidence": {
                    "tool": "execute_probe_plan",
                    "observation": {"status": "completed", "results": [], "evidence": []},
                },
                "malformed-evidence": {
                    "tool": "execute_probe_plan",
                    "observation": {
                        "status": "completed",
                        "results": [],
                        "evidence": [
                            {
                                "request_id": 1,
                                "ref": {"namespace": "http-exchanges", "name": "missing"},
                            }
                        ],
                    },
                },
            }
            rejected_before = len(store.findings.requests)
            for name, document in invalid_reports.items():
                invalid_ref = await write_json(research_client, "researcher", name, document)
                state.resources.selected_versions.observe(invalid_ref)
                with pytest.raises(ToolInputError):
                    await finding(
                        title="Invalid evidence",
                        description="Must be rejected before intake",
                        url="http://target.example/allowed",
                        method="GET",
                        probe_report={"namespace": "researcher", "name": name},
                        tool_context=context,
                    )
            assert len(store.findings.requests) == rejected_before
            result = await finding(
                title="Demonstrated HTTP problem",
                description="The exchange and its control demonstrate the effect.",
                url="http://target.example/allowed",
                method="GET",
                probe_report={"namespace": spec.namespace, "name": "report"},
                tool_context=context,
            )
            assert result["finding_id"] == "finding-1"
            submitted = store.findings.requests[-1]
            assert submitted["evidenceRefs"] == [evidence[0]["ref"]]
            assert "httpEvidence" not in submitted
            assert submitted["proposal"]["evidence_ids"] == ["evidence-1"]
            assert len(exchanges.attempts) == 1
        finally:
            await tool.close()

    asyncio.run(scenario())


def test_shared_probe_tool_worker_has_zero_model_counters(tmp_path):
    async def scenario():
        owner, _, _ = owner_for()
        store, state = ArtifactStore(), WorkerState()
        _spec, tool, runtime, completion = await run_probe_worker(tmp_path, store, owner, state)
        try:
            assert completion.failure is None, completion
            invocation = (await runtime.agent_state_snapshot()).state.last_completed_invocation
            assert invocation.metrics.model_calls == 0
            assert invocation.metrics.model_errors == 0
            assert invocation.metrics.input_tokens == 0
            assert invocation.metrics.output_tokens == 0
            assert invocation.metrics.total_tokens == 0
        finally:
            await tool.close()

    asyncio.run(scenario())
