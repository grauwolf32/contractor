"""Exact selected results, gaps and bounded excerpts through the real tool callable."""

import asyncio
import copy
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import jcs
import pytest
from fakes.worker_state import WorkerState

from contractor_runtime.artifacts import ArtifactValue
from contractor_runtime.contracts.settings import RuntimeSettings
from contractor_runtime.core.input_errors import ToolInputError
from contractor_runtime.toolsets.audit_results.proposal_context import ReadHypothesisResultsTool
from contractor_runtime.toolsets.audit_results.proposals import (
    AuditProposalsToolsetFactory,
    QualifiedProposalsToolsetFactory,
)
from contractor_runtime.toolsets.common.versions import SelectedVersions


class ContextClient:
    def __init__(self):
        cases = json.loads(
            (Path(__file__).parents[2] / "api/testdata/audit-common/proposals.json").read_text()
        )["cases"]
        self.context = json.loads(cases[0]["context"])
        self.source = copy.deepcopy(self.context["input_sources"]["generated-material"])
        self.context.update(materials={}, input_sources={}, observations=[])
        self.roles = {
            "schema": "contractor.audit.proposal-binding.v1",
            "run_id": "run-1",
            "context": {"namespace": "inputs", "name": "research", "revision": "r1"},
            "result": {"namespace": "generator", "name": "proposals"},
        }
        self.payloads, self.reads = {}, []

    def add(self, number, *, verdict="supported", gap=None, shared=None, hypothesis=True):
        task = f"task-{number}"
        h = {
            "schema": "contractor.audit.hypothesis.v1",
            "id": "hypothesis-1",
            "revision": 1,
            "statement": "A selected actor can cross the boundary",
            "scope": {"actor": "selected reader"},
            "grounds": "Selected source",
            "origin": {"kind": "manual", "audit_id": "audit-1"},
        }
        observation = {"task_id": task, "workflow": "inspect", "key": shared or f"result-{number}"}
        if hypothesis:
            observation["hypothesis"] = h
        if gap:
            observation["gap"] = gap
        self.context["observations"].append(observation)
        if verdict is None:
            return
        item = {
            "author": "model",
            "item_key": f"item-{number}",
            "rationale": f"Observed result {number}",
            "tested_conditions": ["Exact fixture and actor"],
            "limitations": ["Only the selected conditions were examined"],
            "evidence": [self.source],
            "origin": {"audit_id": "audit-1", "task_id": task, "run_id": f"check-{number}"},
        }
        if hypothesis:
            item["verdict"] = verdict
            item["origin"]["hypothesis"] = {"id": h["id"], "revision": h["revision"]}
        key = observation["key"]
        doc = self.payloads.setdefault(key, {"schema": "contractor.audit.result.v1", "items": []})
        doc["items"].append(item)
        self.refresh(key)

    def refresh(self, key):
        data = jcs.canonicalize(self.payloads[key])
        material = {
            "scope_kind": "run",
            "scope_id": "run-1",
            "ref": {"namespace": "inputs", "name": key, "revision": "r1"},
            "digest": "sha256:" + hashlib.sha256(data).hexdigest(),
            "size_bytes": len(data),
            "media_type": "application/json",
        }
        self.context["materials"][key] = material
        self.context["input_sources"][key] = {
            **copy.deepcopy(material),
            "scope_kind": "audit",
            "scope_id": "audit-1",
        }

    async def read_artifact(self, ref, *, max_bytes):
        self.reads.append(ref)
        if ref.namespace == "audit-context":
            data = jcs.canonicalize(self.roles)
        elif ref.name == "research":
            data = jcs.canonicalize(self.context)
        else:
            data = jcs.canonicalize(self.payloads[ref.name])
        assert len(data) <= max_bytes
        return ArtifactValue(ref, "application/json", data, datetime.now(UTC), datetime.now(UTC))


def reader(client):
    versions = SelectedVersions()
    return ReadHypothesisResultsTool(
        client, WorkerState().resources.metrics, (), "generator", "run-1", versions
    ), versions


def test_shared_exact_results_preserve_failed_then_supported_in_one_overview():
    async def scenario():
        client = ContextClient()
        client.add(1, verdict=None, gap="worker_output_limit_exceeded")
        client.add(2, verdict="supported")
        client.add(3, verdict="refuted")
        client.add(4, verdict="inconclusive", gap="worker_output_limit_exceeded")
        client.add(5, hypothesis=False)
        tool, _ = reader(client)
        first = await tool()
        assert first["remaining_budget"] == client.context["remaining_budget"]
        assert first["budget_is_frozen_snapshot"] is True
        assert first["history_is_bounded"] and first["observation_count"] == 5
        assert "next_offset" not in first
        assert first["observations"][0]["result"] is None
        assert first["observations"][0]["gap"] == "worker_output_limit_exceeded"
        assert first["observations"][1]["result"]["verdict"] == "supported"
        assert [r["result"].get("verdict") for r in first["observations"][2:]] == [
            "refuted",
            "inconclusive",
            None,
        ]
        assert first["observations"][3]["gap"] == "worker_output_limit_exceeded"
        assert tool._cursors.decode(first["observations"][2]["readCursor"])["revision"] == "r1"

    asyncio.run(scenario())


def test_shared_batch_is_read_once_and_excerpts_disclose_omissions():
    async def scenario():
        client = ContextClient()
        client.add(1, shared="batch")
        client.add(2, shared="batch")
        item = client.payloads["batch"]["items"][0]
        item["rationale"] = "я" * 3000
        item["tested_conditions"] = [str(n) + "x" * 300 for n in range(10)]
        item["limitations"] = [str(n) + "y" * 300 for n in range(10)]
        client.refresh("batch")
        tool, _ = reader(client)
        result = await tool()
        assert sum(ref.name == "batch" for ref in client.reads) == 1
        summary = result["observations"][0]["result"]
        assert len(summary["rationale"].encode()) <= 192
        assert summary["truncated_fields"] == ["rationale", "tested_conditions", "limitations"]
        assert len(summary["tested_conditions"]) == 1
        assert all(len(value.encode()) <= 64 for value in summary["tested_conditions"])
        assert len(jcs.canonicalize(result)) <= 65536
        assert result["observations"][1]["result"]["rationale"] == "Observed result 2"

    asyncio.run(scenario())


@pytest.mark.parametrize("qualified", [False, True])
def test_shared_all_32_results_fit_one_overview_even_with_escaped_text(qualified):
    async def scenario():
        client = ContextClient()
        for index in range(32):
            client.add(index)
            observation = client.context["observations"][-1]
            handle = "material-" + hashlib.sha256(jcs.canonicalize(client.source)).hexdigest()
            observation["direct_inputs"] = {handle: {"binding": 1, "revision": 1, "created_us": 10}}
            observation["hypothesis"]["statement"] = "Observed " + "\t" * 3000
            item = client.payloads[f"result-{index}"]["items"][0]
            item["rationale"] = "Observed " + "\t" * 3000
            item["tested_conditions"] = [str(n) + "\t" * 300 for n in range(8)]
            item["limitations"] = [str(n) + "\t" * 300 for n in range(8)]
            client.refresh(f"result-{index}")
        tool, _ = reader(client)
        if qualified:
            tool = await selected_reader(client, WorkerState(), QualifiedProposalsToolsetFactory)
        result = await tool()
        assert len(result["observations"]) == result["observation_count"] == 32
        assert len(jcs.canonicalize(result)) <= 65536
        assert {row["task_id"] for row in result["observations"]} == {
            f"task-{index}" for index in range(32)
        }
        assert all(row["result"]["verdict"] == "supported" for row in result["observations"])
        assert all(row["statement_truncated"] for row in result["observations"])
        assert all(row["grounds"] == ["g1"] for row in result["observations"])
        assert len(client.reads) == 34

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "corruption", ["digest", "task", "audit", "hypothesis", "duplicate", "shape", "run"]
)
def test_shared_rejects_changed_foreign_or_malformed_result(corruption):
    async def scenario():
        client = ContextClient()
        client.add(1)
        doc = client.payloads["result-1"]
        if corruption == "digest":
            doc["items"][0]["rationale"] = "Changed after exact selection"
        elif corruption in ("task", "audit"):
            doc["items"][0]["origin"][corruption + "_id"] = "foreign"
        elif corruption == "hypothesis":
            doc["items"][0]["origin"]["hypothesis"]["revision"] = 2
        elif corruption == "duplicate":
            doc["items"].append(copy.deepcopy(doc["items"][0]))
        elif corruption == "shape":
            doc["items"][0]["verdict"] = "invented"
        elif corruption == "run":
            client.roles["run_id"] = "foreign"
        if corruption != "digest":
            client.refresh("result-1")
        tool, _ = reader(client)
        with pytest.raises(ToolInputError):
            await tool()

    asyncio.run(scenario())


def test_shared_empty_history_and_ordinary_material_do_not_invent_conclusions():
    async def scenario():
        client = ContextClient()
        tool, _ = reader(client)
        assert (await tool())["observations"] == []
        client.add(1, hypothesis=False)
        normalized_looking = copy.deepcopy(client.payloads["result-1"])
        client.payloads["result-1"] = {"observation": "An ordinary research artifact"}
        client.context["program"]["workflows"]["inspect"]["outputs"] = {"material": "material"}
        client.refresh("result-1")
        result = (await tool())["observations"][0]
        assert result["result"] is None and result["result_unavailable"] == "ordinary_material"
        assert tool._cursors.decode(result["readCursor"])["name"] == "result-1"
        # A payload's self-declared result schema cannot replace its Workflow role.
        client.payloads["result-1"] = normalized_looking
        client.refresh("result-1")
        assert (await tool())["observations"][0]["result"] is None

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "arguments", [{"offset": -1}, {"offset": True}, {"offset": 33}, {"limit": 0}, {"limit": 5}]
)
def test_shared_removed_pagination_arguments_precede_reads(arguments):
    async def scenario():
        client = ContextClient()
        tool, _ = reader(client)
        with pytest.raises(TypeError):
            await tool(**arguments)
        assert not client.reads

    asyncio.run(scenario())


def test_shared_factory_issues_full_read_cursor_from_the_invocation_owner():
    async def scenario():
        client = ContextClient()
        client.add(1)
        state = WorkerState()
        settings = RuntimeSettings(
            llmGatewayUrl="https://gateway.example/v1",
            artifactApiUrl="https://control.example",
            requestTimeoutSeconds=10,
        )
        tools = await AuditProposalsToolsetFactory(lambda *_: client).create_selected(
            selected=["read_hypothesis_results"],
            allocation_id="allocation-1",
            namespace="generator",
            run_id="run-1",
            runtime_settings=settings,
            resources=state.resources,
        )
        assert set(tools) == {"read_hypothesis_results"}
        row = (await tools["read_hypothesis_results"]())["observations"][0]
        selection = state.resources.artifact_cursors.decode(row["readCursor"])
        assert selection == {
            "namespace": "inputs",
            "name": "result-1",
            "revision": "r1",
            "start_line": 1,
            "max_lines": 200,
            "line_offset": 0,
        }
        state.resources.artifact_cursors.reset()
        with pytest.raises(ToolInputError):
            state.resources.artifact_cursors.decode(row["readCursor"])

    asyncio.run(scenario())


def _origin_examples():
    return json.loads(
        (
            Path(__file__).parents[2] / "api/testdata/audit-common/observation-origins.json"
        ).read_text()
    )


def test_shared_direct_grounds_compare_only_cited_members_in_selected_exact_revisions():
    async def scenario():
        client = ContextClient()
        examples = _origin_examples()
        for index, row in enumerate(examples, 1):
            client.add(index, verdict=row["verdict"], shared="batch")
            client.context["observations"][-1]["direct_inputs"] = {row["handle"]: row["origin"]}
            source = row["input"]
            material = {
                **source["original"],
                "scope_kind": "audit",
                "scope_id": "audit-1",
                "ref": source["copy"],
            }
            client.payloads["batch"]["items"][-1]["evidence"] = [material]
        client.add(6, shared="batch")
        client.add(7, verdict=None, gap="worker_output_limit_exceeded")
        tool, _ = reader(client)
        rows = (await tool())["observations"]
        assert len(client.reads) == 3
        assert [row["grounds"] for row in rows[:5]] == [["g1"], ["g1"], ["g2"], ["g3"], ["g4"]]
        assert [row.get("earlier_revision", False) for row in rows[:5]] == [
            case["earlier"] for case in examples
        ]
        assert [row["result"]["verdict"] for row in rows[:5]] == [
            case["verdict"] for case in examples
        ]
        assert "grounds" not in rows[5] and "grounds" not in rows[6] and rows[6]["result"] is None
        assert "created_us" not in json.dumps(rows)
        # Input presence alone (or an unselected sibling in the same file)
        # cannot establish that the newer revision was used.
        del client.context["observations"][3:5]
        assert all("earlier_revision" not in row for row in (await tool())["observations"])
        client.context["observations"][1]["direct_inputs"][examples[1]["handle"]] = {
            **examples[1]["origin"],
            "binding": 2,
        }
        with pytest.raises(ToolInputError):
            await tool()

    asyncio.run(scenario())


async def selected_reader(client, state, factory):
    tools = await factory(lambda *_: client).create_selected(
        selected=["read_hypothesis_results"],
        allocation_id="example",
        namespace="generator",
        run_id="run-1",
        runtime_settings=RuntimeSettings(
            llmGatewayUrl="https://gateway.example/v1",
            artifactApiUrl="https://control.example",
            requestTimeoutSeconds=10,
        ),
        resources=state.resources,
    )
    return tools["read_hypothesis_results"]


async def paired_views(client):
    state = WorkerState()
    ordinary = await selected_reader(client, state, AuditProposalsToolsetFactory)
    qualified = await selected_reader(client, state, QualifiedProposalsToolsetFactory)
    client.reads.clear()
    a = await ordinary()
    reads = client.reads.copy()
    client.reads.clear()
    b = await qualified()
    assert reads == client.reads
    return a, b


def test_shared_qualification_escaped_boundary_and_first_overflow(monkeypatch):
    from contractor_runtime.toolsets.audit_results import proposal_context

    case = json.loads(
        (
            Path(__file__).parents[2] / "api/testdata/audit-common/overview-qualification.json"
        ).read_text()
    )
    assert AuditProposalsToolsetFactory.ref == "audit-proposals@" + case["ordinary"]
    assert QualifiedProposalsToolsetFactory.ref == "audit-proposals@" + case["qualified"]

    async def scenario():
        client = ContextClient()
        client.add(1, shared="sheet")
        client.add(2, shared="sheet")
        first, second = client.payloads["sheet"]["items"]
        first["limitations"] = case["limitations"]
        second["limitations"] = ["also", "short"]
        client.refresh("sheet")
        a, b = await paired_views(client)
        assert len(client.reads) == 3
        limit = len(jcs.canonicalize(b))
        assert limit - len(jcs.canonicalize(a)) == case["extra_bytes"] == 512
        assert b["observations"][0]["result"]["limitations"] == first["limitations"]
        assert b["observations"][1] == a["observations"][1]
        monkeypatch.setattr(proposal_context, "MAX_RESULT_OVERVIEW_BYTES", limit)
        assert (await paired_views(client))[1]["observations"][0]["result"][
            "truncated_fields"
        ] == []
        monkeypatch.setattr(proposal_context, "MAX_RESULT_OVERVIEW_BYTES", limit - 1)
        a, b = await paired_views(client)
        assert a == b
        monkeypatch.setattr(proposal_context, "MAX_RESULT_OVERVIEW_BYTES", 65536)
        first["limitations"][1] += "x"
        client.refresh("sheet")
        a, b = await paired_views(client)
        assert a == b

    asyncio.run(scenario())


def test_shared_qualification_in_frozen_order_across_batches_keeps_markers_and_gap():
    async def scenario():
        client = ContextClient()
        client.add(1, shared="batch")
        client.add(2, gap="worker_output_limit_exceeded")
        client.add(3, shared="batch")
        first, last = client.payloads["batch"]["items"]
        first["rationale"] = "Long " * 100
        last["limitations"] = ["late", "should stay clipped"]
        middle = client.payloads["result-2"]["items"][0]
        middle.update(
            rationale="Complete, no other conditions.",
            limitations=["first", "two totals"],
            tested_conditions=["front", "back"],
        )
        client.refresh("result-2")
        client.refresh("batch")
        a, b = await paired_views(client)
        assert len(client.reads) == 4
        expected = a["observations"][1]["result"]
        expected["limitations"] = middle["limitations"]
        expected["truncated_fields"] = ["tested_conditions"]
        assert a == b
        # The first eligible clip can also be the only tested condition.
        middle["limitations"] = []
        middle["tested_conditions"] = ["Итого " * 15]
        client.refresh("result-2")
        a, b = await paired_views(client)
        assert b["observations"][1]["result"]["tested_conditions"] == middle["tested_conditions"]
        assert b["observations"][2] == a["observations"][2]

    asyncio.run(scenario())


def test_shared_qualification_complete_and_invalid_results():
    async def scenario():
        client = ContextClient()
        client.add(1)
        a, b = await paired_views(client)
        assert a == b
        client.payloads["result-1"]["items"][0]["limitations"].append("different")
        tool = await selected_reader(client, WorkerState(), QualifiedProposalsToolsetFactory)
        with pytest.raises(ToolInputError):
            await tool()

    asyncio.run(scenario())
