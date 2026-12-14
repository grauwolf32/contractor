"""Independent schema conformance for the common Audit boundary.

The independent validator and production completion decoder both consume the
shared fixtures. Runtime assembly is exercised separately through real Workers.
"""

from __future__ import annotations

import json
from pathlib import Path

import jcs
import jsonschema
import pytest
from referencing import Registry, Resource

from contractor_runtime.contracts.base import _require_selector
from contractor_runtime.strict_json import strict_json_loads

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = json.loads((ROOT / "api/audit/v1/contract.schema.json").read_text())
COMMON = json.loads((ROOT / "api/v1alpha1/common.schema.json").read_text())
MATERIAL = json.loads((ROOT / "api/v1alpha1/material-set.schema.json").read_text())
REGISTRY = Registry().with_resources(
    (doc["$id"], Resource.from_contents(doc)) for doc in (SCHEMA, COMMON, MATERIAL)
)
VALIDATOR = jsonschema.Draft202012Validator(SCHEMA, registry=REGISTRY)


def _decode(data: str):
    if not 0 < len(data.encode("utf-8")) <= 8 << 20:
        raise ValueError("document byte bound")
    value = strict_json_loads(data)
    VALIDATOR.validate(value)

    def bytes_and_depth(v, depth=1):
        if depth > 64:
            raise ValueError("depth")
        if type(v) is float:
            raise ValueError("integer JSON token required")
        if isinstance(v, str) and ("\x00" in v or len(v.encode("utf-8")) > 65536):
            raise ValueError("string bytes")
        if isinstance(v, dict):
            for key, item in v.items():
                if (
                    key == "parameters"
                    and isinstance(item, dict)
                    and any(
                        len(text.encode()) > 4096 for text in item.values() if isinstance(text, str)
                    )
                ):
                    raise ValueError("parameter bytes")
                if (
                    key == "limitations"
                    and isinstance(item, list)
                    and any(len(text.encode()) > 512 for text in item if isinstance(text, str))
                ):
                    raise ValueError("limitation bytes")
                bytes_and_depth(key, depth + 1)
                bytes_and_depth(item, depth + 1)
        elif isinstance(v, list):
            for item in v:
                bytes_and_depth(item, depth + 1)

    bytes_and_depth(value)
    if value["schema"] == "contractor.audit.proposals.v1" and (
        len(data.encode()) > 1 << 20 or len(jcs.canonicalize(value)) > 1 << 20
    ):
        raise ValueError("proposal bytes")
    if value["schema"] in {"contractor.audit.program.v1", "contractor.audit.proposals.v1"} and any(
        len(jcs.canonicalize(seed)) > 32768 for seed in value["hypotheses"].values()
    ):
        raise ValueError("hypothesis seed bytes")
    if value["schema"] in {
        "contractor.audit.proposal-context.v1",
        "contractor.audit.prepared-work-context.v1",
    }:
        _decode(jcs.canonicalize(value["program"]).decode())
    if value["schema"] == "contractor.audit.proposal-context.v1" and any(
        len(jcs.canonicalize(member["hypothesis"])) > 32768
        for member in value.get("observations", [])
        if "hypothesis" in member
    ):
        raise ValueError("observation hypothesis bytes")
    if value["schema"] == "contractor.audit.context.v1" and any(
        len(jcs.canonicalize(member["hypothesis"])) > 32768
        for member in value["items"]
        if "hypothesis" in member
    ):
        raise ValueError("hypothesis snapshot bytes")
    if value["schema"] == "contractor.audit.assertions.v1":
        if len(data.encode()) > 1 << 20 or len(jcs.canonicalize(value)) > 1 << 20:
            raise ValueError("source bytes")
        keys = [item["key"] for item in value["items"]]
        if len(keys) != len(set(keys)):
            raise ValueError("duplicate source keys")
        for item in value["items"]:
            for field in ("allowed_methods", "required_evidence"):
                if item[field] != sorted(set(item[field])):
                    raise ValueError("source ordering")
            if (
                len(jcs.canonicalize({key: item[key] for key in ("statement", "scope", "grounds")}))
                > 32768
            ):
                raise ValueError("source seed bytes")
    if value["schema"] == "contractor.audit.context.v1":
        for field in ("item_key", "task_id"):
            values = [item.get(field, item.get("finding_id")) for item in value["items"]]
            if len(values) != len(set(values)):
                raise ValueError("duplicate context membership")
        if "finding" in value:
            finding = value["finding"]
            if len(finding["assertion"].encode()) > 32768 or len(value["items"]) != 1:
                raise ValueError("Finding assignment bound")
            member = value["items"][0]
            if (
                member.get("finding_id") != finding["findingId"]
                or member["objective"] != finding["assertion"]
            ):
                raise ValueError("Finding membership")
        elif any("finding_id" in item for item in value["items"]):
            raise ValueError("Audit finding member")
    if value["schema"] == "contractor.audit.mutation.v1":
        for record in value["records"]:
            _decode(jcs.canonicalize(record).decode())
    if value["schema"] == "contractor.audit.context.v1":
        _require_selector("workflow_ref", value["workflow_ref"])
    if value["schema"] == "contractor.audit.program.v1":
        for binding in value["workflows"].values():
            _require_selector("ref", binding["ref"])
    if value["schema"] == "contractor.audit.hypothesis.v1" and len(data.encode()) > 32768:
        raise ValueError("hypothesis bytes")
    if value["schema"] == "contractor.audit.mutation.v1" and len(data.encode()) > 1 << 20:
        raise ValueError("mutation bytes")
    if value["schema"] == "contractor.audit.program.v1" and len(data.encode()) > 4 << 20:
        raise ValueError("program bytes")
    if value["schema"] == "contractor.audit.prepared-work.v1" and len(data.encode()) > 1 << 20:
        raise ValueError("prepared work bytes")
    return value


def _validate_case(case):
    value = _decode(case["document"])
    if value["schema"] == "contractor.audit.prepared-work-context.v1":
        _validate_case({"document": json.dumps(value["program"])})
        keys = [json.dumps(material["ref"], sort_keys=True) for material in value["materials"]]
        if len(keys) != len(set(keys)) or any(
            material["scope_kind"] != "run" or material["scope_id"] != value["producer_run_id"]
            for material in value["materials"]
        ):
            raise ValueError("prepared source set")
        return
    if value["schema"] == "contractor.audit.prepared-work.v1":
        keys = [item["key"] for item in value["work"]]
        if len(keys) != len(set(keys)):
            raise ValueError("duplicate prepared work")
        if "context" not in case:
            return
        trusted = _decode(case["context"])
        if trusted["schema"] != "contractor.audit.prepared-work-context.v1":
            raise ValueError("prepared context required")
        _validate_case({"document": case["context"]})
        admitted = {jcs.canonicalize(material) for material in trusted["materials"]}
        for item in value["work"]:
            binding = trusted["program"]["workflows"].get(item["workflow"])
            if binding is None:
                raise ValueError("prepared workflow")
            for slot, material in item["inputs"].items():
                mapping = binding["inputs"].get(slot)
                if (
                    mapping is None
                    or mapping["source"] not in {"audit-input", "task-input"}
                    or jcs.canonicalize(material) not in admitted
                ):
                    raise ValueError("prepared material selection")
        return
    if value["schema"] == "contractor.audit.program.v1":
        bindings, limits = value["workflows"], value["limits"]
        if value["policy"].get("hypothesis_tree") == "single_seed" and (
            len(value["hypotheses"]) != 1 or "seed_source" in value
        ):
            raise ValueError("one pinned seed required")
        declared = set(value.get("parameters", {}))
        referenced = {
            name
            for binding in bindings.values()
            for name in binding.get("parameter_inputs", {}).values()
        }
        if declared != referenced:
            raise ValueError("unknown or unused launch parameter")
        if source := value.get("seed_source"):
            binding = bindings.get(source["workflow"])
            if (
                binding is None
                or "result" not in binding["outputs"]
                or not any(item["source"] == "task-context" for item in binding["inputs"].values())
            ):
                raise ValueError("seed checking binding")
            if "input" in source and not value["inputs"].get(source["input"], {}).get("required"):
                raise ValueError("required seed input")
        keys = [task["key"] for task in value["initial_work"]]
        if len(keys) != len(set(keys)):
            raise ValueError("duplicate work")
        for task in value["initial_work"]:
            for slot, name in task.get("inputs", {}).items():
                binding = bindings[task["workflow"]]
                if (
                    slot not in binding["inputs"]
                    or binding["inputs"][slot]["source"] not in {"audit-input", "task-input"}
                    or name not in value["inputs"]
                ):
                    raise ValueError("initial material selection")
            if task["workflow"] not in bindings or (
                "hypothesis" in task and task["hypothesis"] not in value["hypotheses"]
            ):
                raise ValueError("unknown task binding")
            if "hypothesis" in task:
                binding = bindings[task["workflow"]]
                if "result" not in binding["outputs"] or not any(
                    source["source"] == "task-context" for source in binding["inputs"].values()
                ):
                    raise ValueError("checking input/result")
        for binding in bindings.values():
            if binding.get("max_attempts", limits["max_attempts"]) > limits["max_attempts"]:
                raise ValueError("binding attempt limit exceeds program")
            for source in binding["inputs"].values():
                if source["source"] == "audit-input" and source["name"] not in value["inputs"]:
                    raise ValueError("unknown material")
        if not limits["batch_size"] <= limits["max_tasks_per_iteration"] <= limits["max_tasks"]:
            raise ValueError("incoherent work budgets")
        if (
            limits["max_submitted_runs"]
            < (limits["max_tasks"] + limits["batch_size"] - 1) // limits["batch_size"]
        ):
            raise ValueError("incoherent Run budget")
        if limits["max_hypothesis_revisions"] < limits["max_hypotheses"]:
            raise ValueError("incoherent revision budget")
        if "continuation" in value and value["continuation"]["workflow"] not in bindings:
            raise ValueError("unknown continuation")
        return
    if value["schema"] == "contractor.audit.proposal-context.v1":
        if any(
            count > value["program"]["limits"]["max_" + field]
            for field, count in value["remaining_budget"].items()
        ):
            raise ValueError("remaining budget")
        if set(value["input_sources"]) != set(value["materials"]):
            raise ValueError("material membership")
        distinct = {jcs.canonicalize(m) for m in value["input_sources"].values()}
        if len(distinct) > 32 or sum(map(len, distinct)) > 1 << 20:
            raise ValueError("cumulative materials")
        if any(
            m["scope_kind"] != "run" or m["scope_id"] != value["run_id"]
            for m in value["materials"].values()
        ):
            raise ValueError("local material authority")
        tasks = set()
        for item in value.get("observations", []):
            binding = value["program"]["workflows"].get(item["workflow"])
            if binding is None or ("hypothesis" in item and "result" not in binding["outputs"]):
                raise ValueError("observation Workflow")
            if item["task_id"] in tasks:
                raise ValueError("observation membership")
            tasks.add(item["task_id"])
            if item["key"] not in value["materials"] and "gap" not in item:
                raise ValueError("missing selected source")
        _validate_case({"document": json.dumps(value["program"])})
        return
    if value["schema"] in {
        "contractor.audit.assertions.v1",
        "contractor.audit.control.v1",
        "contractor.audit.task.v1",
        "contractor.audit.hypothesis.v1",
        "contractor.audit.context.v1",
        "contractor.audit.mutation.v1",
    }:
        return
    if value["schema"] == "contractor.audit.proposals.v1":
        trusted = _decode(case["context"])
        if trusted["schema"] != "contractor.audit.proposal-context.v1":
            raise ValueError("proposal context required")
        _validate_case({"document": json.dumps(trusted)})
        budget = trusted["remaining_budget"]
        if len(value["work"]) > budget["tasks"] or len(value["hypotheses"]) > min(
            budget["hypotheses"], budget["hypothesis_revisions"]
        ):
            raise ValueError("remaining record capacity")
        _validate_case({"document": json.dumps(trusted["program"])})
        materials = dict(trusted["materials"])
        distinct = {jcs.canonicalize(m) for m in trusted["input_sources"].values()}
        local = {
            jcs.canonicalize(m["ref"]): jcs.canonicalize(trusted["input_sources"][key])
            for key, m in materials.items()
        }
        for key, ref in value.get("selected_materials", {}).items():
            if key in materials:
                raise ValueError("handle collision")
            distinct.add(local.get(jcs.canonicalize(ref), b"selected:" + jcs.canonicalize(ref)))
            materials[key] = case.get("selected_metadata", {}).get(key, {"media_type": ""})
        if len(distinct) > 32:
            raise ValueError("cumulative materials")
        for seed in value["hypotheses"].values():
            if any(key not in materials for key in seed.get("sources", [])):
                raise ValueError("unknown grounds")
        program = trusted["program"]
        seeds = set(program["hypotheses"]) | set(value["hypotheses"])
        if set(program["hypotheses"]) & set(value["hypotheses"]):
            raise ValueError("seed collision")
        if len(value["hypotheses"]) + len(value["work"]) > 128:
            raise ValueError("proposal slice")
        for key in value["hypotheses"]:
            path = set()
            while key in value["hypotheses"]:
                if key in path:
                    raise ValueError("cyclic derivation")
                path.add(key)
                key = value["hypotheses"][key].get("parent")
            if key is None and program["policy"].get("hypothesis_tree") == "single_seed":
                raise ValueError("detached family")
            if key is not None and key not in program["hypotheses"]:
                raise ValueError("unbound parent")
        content = [
            jcs.canonicalize(
                [
                    task["workflow"],
                    task["objective"],
                    task.get("inputs", {}),
                    ["local", value["hypotheses"][task["hypothesis"]]]
                    if task.get("hypothesis") in value["hypotheses"]
                    else task.get("hypothesis"),
                ]
            )
            for task in value["work"]
        ]
        if len(content) != len(set(content)):
            raise ValueError("identical proposed work")
        seen = set()
        for task in value["work"]:
            if task["key"] in seen or task["workflow"] not in program["workflows"]:
                raise ValueError("work binding")
            seen.add(task["key"])
            binding = program["workflows"][task["workflow"]]
            if "proposals" in binding["outputs"]:
                raise ValueError("producer self-loop")
            for slot, name in task.get("inputs", {}).items():
                if (
                    slot not in binding["inputs"]
                    or binding["inputs"][slot]["source"] not in {"audit-input", "task-input"}
                    or name not in materials
                ):
                    raise ValueError("proposal material selection")
                if binding["inputs"][slot]["source"] == "task-input":
                    continue
                declaration = program["inputs"][binding["inputs"][slot]["name"]]
                if (
                    "*/*" not in declaration["media_types"]
                    and materials[name]["media_type"] not in declaration["media_types"]
                ):
                    raise ValueError("selected media type")
            if "hypothesis" in task:
                binding = program["workflows"][task["workflow"]]
                if (
                    task["hypothesis"] not in seeds
                    or "result" not in binding["outputs"]
                    or not any(
                        source["source"] == "task-context" for source in binding["inputs"].values()
                    )
                ):
                    raise ValueError("hypothesis binding")
        return
    context = _decode(case["context"])
    members = {member["item_key"]: member for member in context["items"]}
    if len(members) != len(context["items"]) or len(members) != len(value["items"]):
        raise ValueError("membership")
    seen = set()
    for item in value["items"]:
        key = item["item_key"]
        if key not in members or key in seen:
            raise ValueError("membership")
        seen.add(key)
        member = members[key]
        if ("hypothesis" in member or "finding_id" in member) != ("verdict" in item):
            raise ValueError("checking context")
        if item.get("verdict") in {"supported", "refuted"} and (
            not item["evidence"] or not item["tested_conditions"]
        ):
            raise ValueError("unsupported conclusion")
        if item.get("verdict") == "inconclusive" and not item["limitations"]:
            raise ValueError("missing gap")
        if any(evidence not in member["evidence"] for evidence in item["evidence"]):
            raise ValueError("foreign evidence")
        expected = (
            {"finding": context["finding"], "run_id": context["run_id"]}
            if "finding" in context
            else dict(
                audit_id=context["audit_id"], run_id=context["run_id"], task_id=member["task_id"]
            )
        )
        if "hypothesis" in member:
            expected["hypothesis"] = {key: member["hypothesis"][key] for key in ("id", "revision")}
        if value["schema"] == "contractor.audit.result.v1" and (
            item["author"] != "model"
            or item["origin"] != expected
            or item.get("finding_receipts") != member.get("finding_receipts")
        ):
            raise ValueError("forged provenance")


def test_shared_audit_common_documents():
    for name in (
        "programs.json",
        "assertions.json",
        "results.json",
        "controls.json",
        "proposals.json",
        "tasks.json",
        "prepared-work.json",
    ):
        fixtures = json.loads((ROOT / "api/testdata/audit-common" / name).read_text())
        assert fixtures["cases"]
        for case in fixtures["cases"]:
            if case["valid"]:
                _validate_case(case)
            else:
                with pytest.raises((ValueError, jsonschema.ValidationError)):
                    _validate_case(case)


def test_shared_prepared_work_bounds():
    fixture = json.loads((ROOT / "api/testdata/audit-common/prepared-work.json").read_text())
    bounds = fixture["limits"]
    assert SCHEMA["$defs"]["prepared_work"]["properties"]["work"]["maxItems"] == bounds["work"]
    assert (
        SCHEMA["$defs"]["prepared_context"]["properties"]["materials"]["maxItems"]
        == bounds["materials"]
    )
    assert SCHEMA["$defs"]["prepared_work"]["x-maxEncodedBytes"] == bounds["metadata_bytes"]
    case = fixture["cases"][0]
    value = json.loads(case["document"])
    original = value["work"][0]
    value["work"] = [dict(original, key=f"operation-{i}") for i in range(bounds["work"])]
    _validate_case(dict(case, document=json.dumps(value)))
    value["work"].append(dict(original, key="overflow"))
    with pytest.raises(jsonschema.ValidationError):
        _validate_case(dict(case, document=json.dumps(value)))
    data = case["document"]
    padded = data + " " * (bounds["metadata_bytes"] - len(data.encode()))
    _decode(padded)
    with pytest.raises(ValueError):
        _decode(padded + " ")


def test_shared_audit_common_boundaries():
    bounds = json.loads((ROOT / "api/testdata/audit-common/boundaries.json").read_text())
    raw = json.dumps(bounds["hypothesis"])
    _decode(raw.ljust(bounds["hypothesis_bytes"]))
    with pytest.raises(ValueError):
        _decode(raw.ljust(bounds["hypothesis_bytes"] + 1))
    records = [dict(bounds["hypothesis"], id=f"hypothesis-{i}") for i in range(128)]
    raw = json.dumps(dict(schema="contractor.audit.mutation.v1", records=records))
    _decode(raw.ljust(bounds["mutation_bytes"]))
    with pytest.raises(ValueError):
        _decode(raw.ljust(bounds["mutation_bytes"] + 1))
    records.append(bounds["hypothesis"])
    with pytest.raises(jsonschema.ValidationError):
        _decode(json.dumps(dict(schema="contractor.audit.mutation.v1", records=records)))


def test_shared_production_completion_contexts_and_owner_bounds():
    from contractor_runtime.contracts.audit_documents import decode_audit_document
    from contractor_runtime.toolsets.audit_results import contracts

    cases = json.loads((ROOT / "api/testdata/audit-common/results.json").read_text())["cases"]
    for case in cases:
        if not case.get("context"):
            continue
        data = case["context"]
        try:
            expected = _decode(data)
        except (ValueError, jsonschema.ValidationError):
            with pytest.raises((ValueError, jsonschema.ValidationError)):
                decode_audit_document(data.encode(), schema="contractor.audit.context.v1")
        else:
            assert (
                decode_audit_document(data.encode(), schema="contractor.audit.context.v1")
                == expected
            ), case["name"]
    bounds = json.loads((ROOT / "api/testdata/audit-common/boundaries.json").read_text())
    assert bounds["limits"]["batch_size"] == contracts.MAX_ITEMS
    assert bounds["evidence_per_item"] == contracts.MAX_EVIDENCE
    assert bounds["coverage_values"] == contracts.MAX_VALUES
    assert bounds["document_bytes"] == contracts.MAX_DOCUMENT_BYTES


def test_shared_production_audit_context_structural_budget():
    from copy import deepcopy

    from contractor_runtime.contracts.audit_documents import decode_audit_document
    from contractor_runtime.toolsets.audit_results.encoding import CanonicalAuditResultEncoder

    fixture = json.loads((ROOT / "api/testdata/audit-common/structural-bounds.json").read_text())
    context = fixture["context"]
    evidence = []
    for index in range(fixture["evidencePerMember"]):
        item = deepcopy(fixture["evidence"])
        item["ref"]["name"] = f"evidence-{index:03d}"
        evidence.append(item)
    context["items"] = [
        {
            "item_key": f"item-{index:02d}",
            "task_id": f"task-{index:02d}",
            "objective": "Review the admitted evidence.",
            "evidence": evidence,
        }
        for index in range(fixture["members"])
    ]
    data = json.dumps(context, separators=(",", ":")).encode()
    records = CanonicalAuditResultEncoder().context_records(data)
    assert len(records.items) == fixture["members"]
    context["over_budget"] = [0] * fixture["valueLimit"]
    with pytest.raises(ValueError, match="structure"):
        decode_audit_document(json.dumps(context).encode(), schema=context["schema"])
    del context["over_budget"]
    for invalid_name in ("bad\x00name", "x" * 65537):
        context[invalid_name] = "value"
        with pytest.raises(ValueError, match="string"):
            decode_audit_document(json.dumps(context).encode(), schema=context["schema"])
        del context[invalid_name]
