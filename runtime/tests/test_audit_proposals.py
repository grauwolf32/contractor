"""Exercise the producer's real Runtime assembler with the shared wire cases."""

import json
from pathlib import Path

import grpc
import pytest
from jsonschema.exceptions import ValidationError

from contractor_runtime.contracts.audit_documents import decode_audit_document
from contractor_runtime.toolsets.audit_results.proposals import assemble_proposals


@pytest.mark.parametrize(
    "case",
    json.loads(
        (Path(__file__).parents[2] / "api/testdata/audit-common/proposals.json").read_text()
    )["cases"],
    ids=lambda case: case["name"],
)
def test_shared_producer_assembler_cases(case):
    def assemble():
        kind = json.loads(case["document"])["schema"]
        value = decode_audit_document(case["document"].encode(), schema=kind)
        if kind == "contractor.audit.proposal-context.v1":
            return case["document"].encode()
        return assemble_proposals(
            json.dumps(value["hypotheses"]),
            json.dumps(value["work"]),
            case["context"].encode(),
            selected_materials_json=json.dumps(value.get("selected_materials", {})),
            selected_metadata=case.get("selected_metadata"),
        )

    if case["valid"]:
        result = json.loads(assemble())
        assert result["schema"] == json.loads(case["document"])["schema"]
    else:
        with pytest.raises((ValueError, TypeError, KeyError, ValidationError)):
            assemble()


def test_shared_tool_resolves_configured_roles_cas_and_cumulative_selections():
    import asyncio
    from datetime import UTC, datetime

    import jcs
    from fakes.worker_state import WorkerState

    from contractor_runtime.artifacts import ArtifactAPIError, ArtifactValue
    from contractor_runtime.contracts.artifacts import (
        ArtifactMetadataResult,
        ArtifactRef,
        ArtifactWriteResult,
    )
    from contractor_runtime.core.input_errors import ToolInputError
    from contractor_runtime.toolsets.audit_results.proposals import SubmitHypothesisProposalsTool
    from contractor_runtime.worker.instrumentation import _safe_tool_response

    cases = json.loads(
        (Path(__file__).parents[2] / "api/testdata/audit-common/proposals.json").read_text()
    )["cases"]
    context = json.loads(cases[0]["context"])
    target = ArtifactRef(namespace="explorer", name="drafts")
    roles = {
        "schema": "contractor.audit.proposal-binding.v1",
        "run_id": "run-1",
        "context": {"namespace": "inputs", "name": "research", "revision": "r1"},
        "result": target.model_dump(exclude_none=True),
    }

    class Client:
        allocation_id = "allocation-1"

        def __init__(self):
            self.data = None
            self.revision = None
            self.writes = 0

        async def read_artifact(self, ref, *, max_bytes):
            if ref.namespace == "audit-context":
                data = jcs.canonicalize(roles)
            elif ref.name == "research":
                data = jcs.canonicalize(context)
            elif self.data is not None:
                data = self.data
                ref = ref.model_copy(update={"revision": self.revision})
            else:
                raise ArtifactAPIError(grpc.StatusCode.NOT_FOUND, "artifact_not_found", False)
            assert len(data) <= max_bytes
            return ArtifactValue(
                ref, "application/json", data, datetime.now(UTC), datetime.now(UTC)
            )

        async def read_artifact_metadata(self, ref):
            return ArtifactMetadataResult(
                apiVersion="contractor/v1alpha1",
                artifact=ref,
                mediaType="application/zip",
                size=42,
                contentCacheKey="opaque-key",
            )

        async def write_artifact(self, ref, *, data, media_type, expected_revision):
            assert ref == target
            if expected_revision != self.revision:
                raise ArtifactAPIError(
                    grpc.StatusCode.FAILED_PRECONDITION, "artifact_conflict", False
                )
            self.writes += 1
            self.revision = f"r{self.writes}"
            self.data = data
            return ArtifactWriteResult(
                apiVersion="contractor/v1alpha1",
                artifact=ref.model_copy(update={"revision": self.revision}),
                mediaType=media_type,
                size=len(data),
            )

    async def scenario():
        client = Client()
        tool = SubmitHypothesisProposalsTool(
            client, WorkerState().resources.metrics, (), "explorer", "run-1"
        )
        refs = {
            f"choice-{i}": {"namespace": "explorer", "name": f"snapshot-{i}", "revision": "r1"}
            for i in range(30)
        }
        for i in range(32):
            tool._versions.observe(
                ArtifactRef(namespace="explorer", name=f"snapshot-{i}", revision="r1")
            )
        refs = {
            key: {k: v for k, v in value.items() if k != "revision"} for key, value in refs.items()
        }
        seed = {
            "candidate": {
                "statement": "A selected actor can cross a boundary",
                "scope": {},
                "grounds": "Exact selected snapshot",
                "sources": ["choice-0"],
            }
        }
        private_alias = "PRIVATE_ALIAS_SENTINEL"
        private_value = "PRIVATE_VALUE_SENTINEL"
        valid = {"statement": "An actor crosses a boundary", "scope": {}, "grounds": "Evidence"}
        invalid = [
            ([], [], "hypotheses_json", "object", "array"),
            ({private_alias: valid}, {}, "work_json", "array", "object"),
            ({private_alias: valid}, [private_value], "work_json[<item>]", "object", "string"),
            (
                {private_alias: valid | {"scope": private_value}},
                [],
                "hypotheses_json[<name>].scope",
                "object",
                "string",
            ),
            (
                {private_alias: valid | {"scope": {private_alias: [private_value]}}},
                [],
                "hypotheses_json[<name>].scope[<field>]",
                "string",
                "array",
            ),
            (
                {private_alias: {"statement": "An actor crosses", "grounds": private_value}},
                [],
                "hypotheses_json[<name>].scope",
                "object",
                None,
            ),
            (
                {private_alias: valid | {private_alias: private_value}},
                [],
                "hypotheses_json[<name>]",
                None,
                None,
            ),
        ]
        check = {
            "key": "check-candidate",
            "workflow": "inspect",
            "objective": "Check selected assertion",
            "hypothesis": "candidate",
        }
        binding_errors = [
            (check | {"workflow": private_alias}, "work_json[<item>].workflow", "workflow alias"),
            (
                check | {"hypothesis": private_alias},
                "work_json[<item>].hypothesis",
                "local hypothesis",
            ),
            (
                check | {"inputs": {"context": "generated-material"}},
                "work_json[<item>].inputs[<slot>]",
                "system-owned",
            ),
            (
                check | {"inputs": {private_alias: "generated-material"}},
                "work_json[<item>].inputs[<slot>]",
                "input slots",
            ),
            (
                check | {"inputs": {"source": private_alias}},
                "work_json[<item>].inputs[<slot>]",
                "material handle",
            ),
            (
                check | {"inputs": {"source": {private_alias: private_value}}},
                "work_json[<item>].inputs[<slot>]",
                "opaque material handle",
            ),
            (
                check | {"inputs": {"source": "/private/source.py"}},
                "work_json[<item>].inputs[<slot>]",
                "opaque material handle",
            ),
        ]
        for item, field, hint in binding_errors:
            with pytest.raises(ToolInputError) as rejected:
                await tool(json.dumps({"candidate": valid}), json.dumps([item]))
            response = _safe_tool_response(tool.name, rejected.value)
            assert response["error"]["code"] == "tool_input_invalid"
            assert response["error"]["field"] == field
            assert hint in response["error"]["message"]
            assert not response["error"]["retryable"]
            assert client.writes == 0
            assert private_alias not in json.dumps(response)
            assert private_value not in json.dumps(response)
            assert len(json.dumps(response).encode()) < 512
        for sources in ([private_alias], [{private_alias: private_value}], ["/private/source.py"]):
            with pytest.raises(ToolInputError) as rejected:
                await tool(json.dumps({"candidate": valid | {"sources": sources}}), "[]")
            response = _safe_tool_response(tool.name, rejected.value)
            assert response["error"]["field"].startswith("hypotheses_json[<name>].sources")
            assert private_alias not in json.dumps(response)
            assert private_value not in json.dumps(response)
            assert client.writes == 0
        for hypotheses, work, field, expected, actual in invalid:
            calls_before = len(tool._metrics.tool_calls)
            with pytest.raises(ToolInputError) as rejected:
                await tool(json.dumps(hypotheses), json.dumps(work))
            response = _safe_tool_response(tool.name, rejected.value)
            assert response["error"]["code"] == "tool_input_invalid"
            assert not response["error"]["retryable"]
            assert client.writes == 0
            assert len(tool._metrics.tool_calls) == calls_before + 1
            assert private_alias not in json.dumps(response)
            assert private_value not in json.dumps(response)
            assert len(json.dumps(response).encode()) < 512
            if field is not None:
                assert response["error"]["field"] == field
                if expected is not None:
                    assert response["error"]["expected_type"] == expected
                else:
                    assert "expected_type" not in response["error"]
                if actual is not None:
                    assert response["error"]["actual_type"] == actual
                else:
                    assert "actual_type" not in response["error"]
            else:
                assert "field" not in response["error"]
        for malformed in [
            '{"PRIVATE_ALIAS_SENTINEL": {}, "PRIVATE_ALIAS_SENTINEL": {}}',
            "PRIVATE_VALUE_SENTINEL is not JSON",
        ]:
            with pytest.raises(ToolInputError) as rejected:
                await tool(malformed, "[]")
            response = _safe_tool_response(tool.name, rejected.value)
            assert private_alias not in json.dumps(response)
            assert private_value not in json.dumps(response)
            assert client.writes == 0
        # A syntax error used to become an opaque rejection. Exercise the real
        # callable and model-visible response, before any metadata/write side effect.
        malformed_arguments = [
            ("hypotheses_json", '{"PRIVATE_ALIAS_SENTINEL":{} "other":{}}', "line 1"),
            ("work_json", '[{"key":"PRIVATE_VALUE_SENTINEL" "workflow":"inspect"}]', "line 1"),
            ("selected_materials_json", '{"PRIVATE_ALIAS_SENTINEL":{} "other":{}}', "line 1"),
            (
                "hypotheses_json",
                '{"PRIVATE_ALIAS_SENTINEL":{},"PRIVATE_ALIAS_SENTINEL":{}}',
                "duplicate",
            ),
            ("work_json", '[{"PRIVATE_ALIAS_SENTINEL":1,"PRIVATE_ALIAS_SENTINEL":2}]', "duplicate"),
            (
                "selected_materials_json",
                '{"PRIVATE_ALIAS_SENTINEL":{},"PRIVATE_ALIAS_SENTINEL":{}}',
                "duplicate",
            ),
            ("hypotheses_json", '{"PRIVATE_ALIAS_SENTINEL":NaN}', "non-standard"),
            ("work_json", '[{"PRIVATE_ALIAS_SENTINEL":Infinity}]', "non-standard"),
            ("selected_materials_json", '{"PRIVATE_ALIAS_SENTINEL":-Infinity}', "non-standard"),
        ]
        for field, malformed, hint in malformed_arguments:
            arguments = {
                "hypotheses_json": "{}",
                "work_json": "[]",
                "selected_materials_json": "{}",
            }
            arguments[field] = malformed
            calls_before = len(tool._metrics.tool_calls)
            with pytest.raises(ToolInputError) as rejected:
                await tool(**arguments)
            response = _safe_tool_response(tool.name, rejected.value)
            assert response["error"]["code"] == "tool_input_invalid"
            assert response["error"]["field"] == field
            assert hint in response["error"]["message"]
            assert "submit_hypothesis_proposals again" in response["error"]["message"]
            assert "Expecting" not in response["error"]["message"]
            assert not response["error"]["retryable"]
            assert client.writes == 0
            assert len(tool._metrics.tool_calls) == calls_before + 1
            assert private_alias not in json.dumps(response)
            assert private_value not in json.dumps(response)
            assert len(json.dumps(response).encode()) < 512
        with pytest.raises(ToolInputError, match="Remove identical work"):
            await tool(
                json.dumps(seed),
                json.dumps([check, check | {"key": "renamed"}]),
                selected_materials_json=json.dumps(refs),
            )
        assert client.writes == 0
        # Two individually valid, distinct records still cannot fit a snapshot
        # with one slot. Every rejection precedes the ordinary output write.
        original_budget = dict(context["remaining_budget"])
        for field in ("tasks", "hypotheses", "hypothesis_revisions"):
            context["remaining_budget"] = original_budget | {field: 1}
            hypotheses = {"candidate": valid}
            work = [check]
            if field == "tasks":
                work.append(check | {"key": "different", "objective": "Check another condition"})
            else:
                hypotheses[private_alias] = valid | {"statement": private_value}
            with pytest.raises(ToolInputError) as rejected:
                await tool(json.dumps(hypotheses), json.dumps(work))
            response = _safe_tool_response(tool.name, rejected.value)
            assert response["error"]["field"] == (
                "work_json" if field == "tasks" else "hypotheses_json"
            )
            assert "at most 1" in response["error"]["message"]
            assert private_alias not in json.dumps(response)
            assert private_value not in json.dumps(response)
            assert len(json.dumps(response).encode()) < 512
            assert client.writes == 0
        context["remaining_budget"] = original_budget
        # A fresh ordinary tool call corrects the rejected content. No automatic
        # retry, relaxed schema, alternate write or synthetic success is involved.
        corrected = json.dumps([check | {"inputs": {"source": "generated-material"}}])
        first = await tool(json.dumps(seed), corrected, selected_materials_json=json.dumps(refs))
        assert first["artifact"]["name"] == "drafts"
        await tool(json.dumps(seed), corrected, selected_materials_json=json.dumps(refs))
        assert client.writes == 1
        one = {"choice-30": {"namespace": "explorer", "name": "snapshot-30"}}
        await tool("{}", "[]", selected_materials_json=json.dumps(one))
        assert len(json.loads(client.data)["selected_materials"]) == 31
        overflow = {"choice-31": {"namespace": "explorer", "name": "snapshot-31"}}
        with pytest.raises(ToolInputError):
            await tool("{}", "[]", selected_materials_json=json.dumps(overflow))
        for ref in [
            {"namespace": "skills", "name": "private", "revision": "r1"},
            {"namespace": "inputs", "name": "context", "revision": "r1"},
            {"namespace": "explorer", "name": "drafts", "revision": "r1"},
            {"namespace": "elsewhere", "name": "missing-version"},
        ]:
            with pytest.raises(ToolInputError):
                await tool("{}", "[]", selected_materials_json=json.dumps({"forbidden": ref}))
        seed = {
            "candidate": {
                "statement": "A selected actor can cross a boundary",
                "scope": {},
                "grounds": "Exact selected snapshot",
                "sources": ["choice-0"],
            }
        }
        client.revision = "external-r3"
        with pytest.raises(ArtifactAPIError, match="artifact_conflict"):
            await tool(json.dumps(seed), "[]")
        client.revision = "r2"
        await tool(json.dumps(seed), "[]")
        assert client.writes == 3
        roles["run_id"] = "foreign-run"
        with pytest.raises(ToolInputError):
            await tool("{}", "[]")
        assert client.writes == 3

    asyncio.run(scenario())


def test_shared_exact_parent_on_an_accepted_assertion():
    fixture = Path(__file__).parents[2] / "api/testdata/audit-common/boundaries.json"
    h = json.loads(fixture.read_text())["hypothesis"]
    h["parent"] = {"id": "parent-1", "revision": 1}

    def read():
        return decode_audit_document(json.dumps(h).encode(), schema=h["schema"])

    with pytest.raises(ValueError, match="parent"):
        read()
    h["origin"].update(kind="run", task_id="task-1", run_id="run-1")
    assert read()["parent"] == h["parent"]
    h["parent"]["revision"] = 2
    with pytest.raises(ValueError, match="parent"):
        read()
    h["parent"].update(id=h["id"], revision=1)
    with pytest.raises(ValueError, match="parent"):
        read()
