"""Prepare exact visible datasets and external Managed Eval membership; no model calls."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import time
from pathlib import Path

import live
import playground_evals
import review
import trace_recipe as r
from playground_evals.adapters.bindings import CONTRACTOR_REGISTRATION
from playground_evals.adapters.contractor import ContractorAdapter
from playground_evals.experiments import freeze_plan, write_bundle
from playground_evals.formats import (
    Registrations,
    ScorerRegistration,
    freeze_record,
    public_projection,
)
from playground_evals.managed import ManagedClient


def prepare(args):
    folder = args.folder
    if (folder / "manifest.json").exists():
        raise ValueError("inspect existing immutable comparison before preparing again")
    folder.mkdir(parents=True, exist_ok=True)
    client = live.h.Client(args.api, args.token_file.read_text().strip())
    model_selection = client.request("GET", "/v1/operations/settings/models")
    resources = {}

    def get(path):
        resources[path] = client.request("GET", path)
        return resources[path]

    for version in ["1", "3"]:
        get("/v1/workflows/eval-trace-annotations/versions/" + version)
        get("/v1/configurations/agent-templates/eval_trace_analyst/versions/" + version)
        get(
            "/v1/configurations/agent-templates/eval_trace_analyst/versions/"
            + version
            + "/instructions"
        )
    get("/v1/configurations/model-policies/eval-trace-annotations/versions/1")
    get("/v1/configurations/llm-gateways/local-litellm/versions/1")
    skills = {}
    for name in ["trace", "trace-evidence"]:
        meta = client.request("GET", "/v1/artifacts/skills/" + name + "/metadata")
        raw = client.request(
            "GET",
            "/v1/artifacts/skills/" + name + "?revision=" + meta["artifact"]["revision"],
            raw=True,
        )
        skills[name] = {"ref": meta["artifact"], "sha256": r.digest(raw), "size": len(raw)}
    snapshot = client.request("GET", "/v1/operations/snapshot")
    owned_probe = folder / "development-2-receipt.json"
    allowed_runs = {json.loads(owned_probe.read_text())["runId"]} if owned_probe.exists() else set()
    if (
        any(a["runId"] not in allowed_runs for a in snapshot["allocations"])
        or len(snapshot["runtimeAgents"]) != 4
        or any(a["state"] not in {"idle", "busy"} for a in snapshot["runtimeAgents"])
    ):
        raise ValueError(
            "foreign demo work or unavailable Runtime;do not freeze across maintenance"
        )
    pins = r.source_pins(args.playground)
    implementation = r.implementation_digest()
    intent_path = folder / "prepare-intent.json"
    intent = (
        json.loads(intent_path.read_text())
        if intent_path.exists()
        else {
            "createdAt": datetime.datetime.now(datetime.UTC).isoformat(),
            "implementationSHA256": implementation,
            "sourcePins": pins,
        }
    )
    if intent["implementationSHA256"] != implementation or intent["sourcePins"] != pins:
        raise ValueError("preparation intent drift; reconcile retained metadata")
    live.save(intent_path, intent)
    files = {}

    def doc(path, value):
        frozen = freeze_record(value)
        files[path] = frozen.raw
        return {"resource": path, "sha256": frozen.sha256}

    case_docs, native, frozen_cases = [], {}, {}
    source = {
        "system": "security-playground",
        "id": "trace-annotations-20261129",
        "revision": "2",
        "sourceSha256": r.digest(
            r.encoded({case: value["sourceSHA256"] for case, value in pins.items()})
        ),
    }
    registrations = Registrations(
        providers={"contractor@1": CONTRACTOR_REGISTRATION},
        scorers={
            "trace-annotation-review@1": ScorerRegistration(
                implementation,
                {"type": "object", "properties": {}, "additionalProperties": False},
                {},
            )
        },
    )
    sdk_root = Path(playground_evals.__file__).resolve().parents[2]
    sdk_files = sorted(
        p
        for root in [sdk_root / "src/playground_evals", sdk_root / "schemas"]
        for p in root.rglob("*")
        if p.is_file() and p.suffix in [".py", ".json"] and "__pycache__" not in p.parts
    )
    if len(sdk_files) > 1000 or sum(p.stat().st_size for p in sdk_files) > 16 << 20:
        raise ValueError("SDK closure bound")
    with ManagedClient(args.api, args.token_file.read_text().strip()) as managed:
        project = managed.create_evaluation_project(
            name="Trace annotations four-language comparison",
            description=(
                "Static source-bound annotations;no target;"
                "attributed review,not exploit verification"
            ),
            idempotency_key="v505001-project-v2",
        )
        pid = project["projectId"]
        for case_id in r.CASES:
            raw, parameters, private = r.case_inputs(case_id, args.playground)
            if private != pins[case_id]:
                raise ValueError("source changed during preparation")
            path = "inputs/" + case_id + ".zip"
            (folder / "inputs").mkdir(exist_ok=True)
            destination = folder / path
            if destination.exists() and destination.read_bytes() != raw:
                raise ValueError("frozen source archive drift")
            destination.write_bytes(raw)
            files[path] = raw
            frozen_cases[case_id] = {"archive": path, "parameters": parameters}
            task = {
                "kind": "workflow",
                "objective": parameters["objective"],
                "parameters": {k: v for k, v in parameters.items() if k != "objective"},
            }
            value = {
                "schema_version": "playground.case/v2",
                "id": case_id,
                "task": task,
                "inputs": {
                    "source": {
                        "resource": path,
                        "sha256": r.digest(raw),
                        "size_bytes": len(raw),
                        "media_type": "application/zip",
                    }
                },
                "requires": [],
                "outputs": {},
                "evaluation": {"ground_truth": {}, "assertions": {}},
                "provenance": {"sources": []},
            }
            case_docs.append(doc("cases/" + case_id + ".json", value))
            receipt_path = folder / ("input-" + case_id + ".json")
            if receipt_path.exists():
                ref = json.loads(receipt_path.read_text())
            else:
                ref = managed.put_exact_project_artifact(
                    pid,
                    namespace="trace-source",
                    name=case_id,
                    media_type="application/zip",
                    data=raw,
                )
                live.save(receipt_path, ref)
            native[case_id] = {
                "id": case_id,
                "task": task,
                "inputs": {
                    "source": {
                        "scope": "project",
                        "scopeId": pid,
                        **ref,
                        "sha256": r.digest(raw),
                        "mediaType": "application/zip",
                        "sizeBytes": len(raw),
                    }
                },
                "requires": ["input.artifact@1"],
                "outputs": {},
                "source": source,
            }
        dataset = managed.import_dataset(
            pid,
            {
                "datasetId": "trace-annotations-r10b",
                "name": "Four-language exact source targets",
                "source": source,
                "privateChecks": [],
                "cases": list(native.values()),
            },
            key="v505001-dataset-v2",
        )
        live.save(folder / "dataset.json", dataset)
        suite = doc(
            "suite.json",
            {
                "schema_version": "playground.suite/v2",
                "id": "trace-annotations",
                "cases": case_docs,
                "scoring": {
                    "decision": "all_required_pass",
                    "checks": [
                        {
                            "id": "annotation-quality",
                            "scorer": "trace-annotation-review@1",
                            "implementation_sha256": implementation,
                            "parameters": {},
                            "ground_truth_role": None,
                            "required": True,
                        }
                    ],
                },
                "provenance": {"sources": []},
            },
        )
        bindings = {}
        for arm, version in [("control", "1"), ("candidate", "3")]:
            bindings[arm] = doc(
                "bindings/" + arm + ".json",
                {
                    "schema_version": "playground.binding/v1",
                    "id": arm,
                    "provider": "contractor@1",
                    "capabilities": [],
                    "connection": "existing-demo",
                    "settings": {
                        "mode": "workflow",
                        "workflow": "eval-trace-annotations@" + version,
                        "runtime_labels": ["facts-ab-debug"],
                        "parameter_mapping": {
                            "target": "parameters.target",
                            "objective": "objective",
                            "context": "parameters.context",
                        },
                    },
                    "input_mapping": {
                        "source": {
                            "slot": "source",
                            "namespace": "inputs",
                            "media_type": "application/zip",
                        }
                    },
                    "output_mapping": {
                        name: {"kind": "run_output", "name": name}
                        for name in ["taint_report", "workspace_state", "workspace_diff"]
                    },
                    "normalizers": [],
                },
            )
        allowed = ["workflow", "instructions", "skill_refs"]
        exp = doc(
            "experiment.json",
            {
                "schema_version": "playground.experiment/v1",
                "id": "trace-annotations-20261129-v2",
                "suites": [suite],
                "variants": [{"id": arm, "binding": value} for arm, value in bindings.items()],
                "repetitions": 3,
                "order": {"kind": "seeded_shuffle", "seed": 505001},
                "budgets": {
                    "max_members": 24,
                    "max_in_flight": 8,
                    "wall_ms": 14400000,
                    "max_observed_total_tokens": 30000000,
                },
                "comparison": {
                    "baseline": "control",
                    "candidate": "candidate",
                    "required_equal": ["source", "tasks", "scorers"],
                    "allowed_differences": allowed,
                },
                "publication": {
                    "provider": "contractor@1",
                    "connection": "existing-demo",
                    "enabled": True,
                },
                "extensions": {
                    "playground:comparison-gates": {
                        "min_candidate_end_to_end_pass": 1,
                        "max_quality_drop": 0,
                    }
                },
            },
        )
        frozen = freeze_plan(
            exp,
            files,
            registrations=registrations,
            adapters={
                ("contractor@1", "existing-demo"): ContractorAdapter(managed, "existing-demo")
            },
            created_at=intent["createdAt"],
        )
        plan = frozen.plan.data
        if len(plan["members"]) != 24 or any(
            v["eligibility"] != "eligible" for v in plan["members"]
        ):
            live.save(folder / "rejected-preflight.json", plan)
            raise ValueError("portable preflight failed;zero submissions")
        if not (folder / "plan").exists():
            write_bundle(frozen, folder / "plan")
        elif (folder / "plan/plan.json").read_bytes() != frozen.plan.raw:
            raise ValueError("immutable portable plan drift")
        registration = {
            "schemaVersion": "contractor.eval-registration/v1",
            "sourcePlanSha256": frozen.plan.sha256,
            "manifest": public_projection(frozen.plan),
            "source": {**source, "revision": dataset["revision"]},
            "variants": [
                {
                    "id": arm,
                    "kind": "workflow",
                    "selector": "eval-trace-annotations@" + version,
                    "runtimeLabels": ["facts-ab-debug"],
                    "parameters": {
                        "target": "$task.parameters.target",
                        "objective": "$task.objective",
                        "context": "$task.parameters.context",
                    },
                    "inputMapping": {"source": "source"},
                    "outputMapping": {},
                }
                for arm, version in [("control", "1"), ("candidate", "3")]
            ],
            "recipes": [
                {"memberId": item["member_id"], "case": native[item["case_id"]]}
                for item in plan["members"]
            ],
            "checks": [
                {
                    "id": "annotation-quality",
                    "evaluator": "trace-annotation-review@1",
                    "implementationSha256": implementation,
                    "required": True,
                }
            ],
            "comparison": {
                "baseline": "control",
                "candidate": "candidate",
                "requiredEqual": ["source", "tasks"],
                "allowedDifferences": allowed,
                "gates": {"minCandidateEndToEndPass": 1, "maxQualityDrop": 0},
            },
            "budgets": {
                "maxMembers": 24,
                "maxInFlight": 8,
                "wallMs": 14400000,
                "maxObservedTotalTokens": 30000000,
            },
        }
        create = {
            "name": "Trace annotations R10 control versus candidate",
            "controlMode": "external",
            "registration": registration,
        }
        live.save(folder / "create.json", create)
        receipt = live.h.keyed_post(
            client, "/v1/projects/" + pid + "/eval-experiments", create, key="v505001-register-v2"
        )
        live.save(folder / "registration.json", receipt)
        deadline = time.monotonic() + 60
        while True:
            current = client.request("GET", "/v1/eval-experiments/" + receipt["experimentId"])
            if current["state"] == "ready":
                break
            if current["state"] != "preparing" or time.monotonic() >= deadline:
                raise ValueError("native preparation did not settle;reconcile exact receipt")
            time.sleep(0.5)
    if client.request("GET", "/v1/operations/settings/models") != model_selection:
        raise ValueError("configured model changed during preparation")
    manifest = {
        "schemaVersion": "trace-annotations-live/v1",
        "api": args.api,
        "tokenFile": str(args.token_file),
        "playground": str(args.playground),
        "traceDirectory": str(args.trace_directory),
        "expected": 24,
        "concurrency": 8,
        "cases": frozen_cases,
        "sourcePins": pins,
        "implementationSHA256": implementation,
        "modelSelection": model_selection,
        "skills": skills,
        "runtimeIds": sorted(a["instanceId"] for a in snapshot["runtimeAgents"]),
        "resources": [
            {"path": path, "sha256": r.digest(r.encoded(value))}
            for path, value in sorted(resources.items())
        ],
        "sdkFiles": {str(p): r.digest(p.read_bytes()) for p in sdk_files},
        "projectId": pid,
        "dataset": dataset,
        "memberOrder": plan["execution_order"],
        "experiment": {
            "id": receipt["experimentId"],
            "planSHA256": current["planSha256"],
            "setupSHA256": r.digest(r.encoded(current["setup"])),
            "portablePlanSHA256": frozen.plan.sha256,
        },
        "budgets": {
            "memberMs": 4500000,
            "wallMs": 14400000,
            "reservation": 3032768,
            "maxKnownTokens": 30000000,
        },
        "rubric": review.RUBRIC,
    }
    live.save(folder / "resource-documents.json", resources)
    live.save(folder / "manifest-preflight.json", manifest)
    live.verify(client, manifest)
    live.save(folder / "manifest.json", manifest)
    print("Frozen24 native members/12verified pairs;no model submissions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", required=True)
    for name in ["token-file", "folder", "playground", "trace-directory"]:
        parser.add_argument("--" + name, required=True, type=Path)
    os.umask(0o077)
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
