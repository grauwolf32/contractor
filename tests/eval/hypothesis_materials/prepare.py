"""Freeze a common visible dataset and six paired external Managed Evals.

Requires the opt-in catalog already published on the existing demo. This makes
no model calls and submits no members. The normal Playground planner validates
portable contracts before native registration; the ordinary Audit owner selects
one bundle for its child Run.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import recipe as r
import live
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
import playground_evals


def prepare(api, token_file, folder, release_file, trace_directory, development_proof):
    if (folder / "manifest.json").exists():
        raise ValueError("inspect frozen manifest before any repeated preparation")
    proof = r.decode(development_proof.read_bytes())
    if (
        not proof["structural"]
        or not proof["canaryIsolationVerified"]
        or not proof["debugObserved"]
    ):
        raise ValueError("development mechanism proof incomplete")
    release = r.decode(release_file.read_bytes())
    token = token_file.read_text().strip()
    resources = {}
    hclient = live.h.Client(api, token)

    def get(path):
        if path not in resources:
            resources[path] = hclient.request("GET", path)
        return resources[path]

    for condition in r.CONDITIONS:
        get("/v1/audit-profiles/eval-hypotheses-" + condition + "/versions/1")
    workflow = get("/v1/workflows/eval-hypothesis-materials/versions/2")
    get("/v1/configurations/agent-templates/eval_hypothesis_generator/versions/2")
    get(
        "/v1/configurations/agent-templates/eval_hypothesis_generator/versions/2/instructions"
    )
    get("/v1/configurations/model-policies/eval-hypothesis-materials/versions/1")
    get("/v1/configurations/llm-gateways/local-litellm/versions/1")
    model_selection = get("/v1/operations/settings/models")
    if workflow["stageTimeoutSeconds"] != 3600:
        raise ValueError("Workflow deadline drift")
    bindings, files, case_inputs = {}, {}, {}

    def doc(target, path, value):
        frozen = freeze_record(value)
        target[path] = frozen.raw
        return {"resource": path, "sha256": frozen.sha256}

    implementation = r.implementation_digest()
    registrations = Registrations(
        providers={"contractor@1": CONTRACTOR_REGISTRATION},
        scorers={
            "hypothesis-materials@1": ScorerRegistration(
                implementation,
                {"type": "object", "properties": {}, "additionalProperties": False},
                {},
            )
        },
    )
    task = {"kind": "audit", "objective": r.OBJECTIVE, "parameters": {}}
    for condition in r.CONDITIONS:
        raw = r.bundle(condition)
        path = "inputs/" + condition + ".txt"
        files[path] = raw
        case_inputs[condition] = {
            "resource": path,
            "sha256": r.digest(raw),
            "size_bytes": len(raw),
            "media_type": "text/plain",
        }
    case = {
        "schema_version": "playground.case/v2",
        "id": "invoice-lab-static",
        "task": task,
        "inputs": case_inputs,
        "requires": [],
        "outputs": {},
        "evaluation": {"ground_truth": {}, "assertions": {}},
        "provenance": {"sources": []},
    }
    case_ref = doc(files, "cases/invoice-lab-static.json", case)
    suite = doc(
        files,
        "suite.json",
        {
            "schema_version": "playground.suite/v2",
            "id": "hypothesis-materials",
            "cases": [case_ref],
            "scoring": {
                "decision": "all_required_pass",
                "checks": [
                    {
                        "id": "hypothesis-quality",
                        "scorer": "hypothesis-materials@1",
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
    corpus_sha = r.digest(
        r.encoded({name: ref["sha256"] for name, ref in case_inputs.items()})
    )
    source = {
        "system": "security-playground",
        "id": "hypothesis-materials-20261129",
        "revision": "1",
        "sourceSha256": corpus_sha,
    }
    manifest = {
        "schemaVersion": "hypothesis-materials-live/v1",
        "api": api,
        "tokenFile": str(token_file),
        "traceDirectory": str(trace_directory),
        "expected": 60,
        "concurrency": 8,
        "implementationSha256": implementation,
        "sourcePins": r.source_pins(),
        "modelSelection": model_selection,
        "skillPins": proof["skillPins"],
        "serverSource": release["source_commit"],
        "runtimeSource": release["runtime_source_commit"],
        "integratedMain": release["integrated_main_commit"],
        "schemaVersionNumber": release["schema_version"],
        "runtimeLockSha256": r.digest(
            (r.ROOT.parents[2] / "runtime/uv.lock").read_bytes()
        ),
        "adapterBuildSha256": ContractorAdapter.build_digest(),
        "normalizer": {
            "id": "contractor-output@5",
            "implementationSha256": "sha256:85e0d1b05eefd86a4e2e405d7e96c22ff257cdf7fbb3535113d47313417c4308",
        },
        "budgets": {
            "memberMs": 4500000,
            "wallMs": 86400000,
            "maxObservedTotalTokens": 30000000,
            "memberTokenReservation": 3032768,
        },
        "experiments": [],
        "variants": {},
    }
    sdk_root = Path(playground_evals.__file__).resolve().parents[2]
    sdk_files = sorted(
        p
        for folder in [sdk_root / "src/playground_evals", sdk_root / "schemas"]
        for p in folder.rglob("*")
        if p.is_file() and p.suffix in {".py", ".json"} and "__pycache__" not in p.parts
    )
    if len(sdk_files) > 1000 or sum(p.stat().st_size for p in sdk_files) > 16 << 20:
        raise ValueError("SDK closure bound")
    manifest["sdkFiles"] = {str(p): r.digest(p.read_bytes()) for p in sdk_files}
    with ManagedClient(api, token) as client:
        project = client.create_evaluation_project(
            name="Hypothesis materials R8 20261129",
            description="One common frozen corpus, seven selected-material conditions; agent quality review, not vulnerability verification",
            idempotency_key="v500021-evaluation-project-v1",
        )
        pid = project["projectId"]
        inputs = {}
        for condition in r.CONDITIONS:
            raw = r.bundle(condition)
            exact = client.put_exact_project_artifact(
                pid,
                namespace="hypothesis-corpus",
                name=condition,
                media_type="text/plain",
                data=raw,
            )
            inputs[condition] = {
                "scope": "project",
                "scopeId": pid,
                **exact,
                "sha256": r.digest(raw),
                "mediaType": "text/plain",
                "sizeBytes": len(raw),
            }
        native_case = {
            "id": case["id"],
            "task": task,
            "inputs": inputs,
            "requires": ["input.artifact@1"],
            "outputs": {},
            "source": source,
        }
        dataset = client.import_dataset(
            pid,
            {
                "datasetId": "hypothesis-materials-r8",
                "name": "Hypothesis materials R8",
                "source": source,
                "privateChecks": [],
                "cases": [native_case],
            },
            key="v500021-dataset-v1",
        )
        manifest.update(projectId=pid, dataset=dataset)
        live.save(folder / "dataset.json", dataset)
        for condition in r.CONDITIONS:
            binding = {
                "schema_version": "playground.binding/v1",
                "id": condition,
                "provider": "contractor@1",
                "capabilities": [],
                "connection": "existing-demo",
                "settings": {
                    "mode": "audit",
                    "audit_profile": {
                        "name": "eval-hypotheses-" + condition,
                        "version": "1",
                    },
                    "runtime_labels": ["facts-ab-debug"],
                },
                "input_mapping": {
                    name: {
                        "slot": name,
                        "namespace": "inputs",
                        "media_type": "text/plain",
                    }
                    for name in r.CONDITIONS
                },
                "output_mapping": {},
                "normalizers": [],
            }
            bindings[condition] = doc(files, "bindings/" + condition + ".json", binding)
            manifest["variants"][condition] = {
                "profile": "eval-hypotheses-" + condition + "@1",
                "selectedMaterialSHA256": r.digest(r.bundle(condition)),
                "bindingSha256": bindings[condition]["sha256"],
            }
        for index, alternative in enumerate(list(r.CONDITIONS)[1:], 1):
            pair = ["source", alternative]
            closure = dict(files)
            comparison = {
                "baseline": pair[0],
                "candidate": pair[1],
                "required_equal": ["source", "tasks", "scorers"],
                "allowed_differences": ["audit_profile", "instructions", "workflow"],
            }
            exp_ref = doc(
                closure,
                "experiment.json",
                {
                    "schema_version": "playground.experiment/v1",
                    "id": "hypothesis-materials-r8-20261129-" + str(index),
                    "suites": [suite],
                    "variants": [
                        {"id": name, "binding": bindings[name]} for name in pair
                    ],
                    "repetitions": 5,
                    "order": {"kind": "seeded_shuffle", "seed": 500021 + index},
                    "budgets": {
                        "max_members": 10,
                        "max_in_flight": 8,
                        "wall_ms": 86400000,
                        "max_observed_total_tokens": None,
                    },
                    "comparison": comparison,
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
                exp_ref,
                closure,
                registrations=registrations,
                adapters={
                    ("contractor@1", "existing-demo"): ContractorAdapter(
                        client, "existing-demo"
                    )
                },
                created_at="2026-11-29T00:00:00Z",
            )
            plan = frozen.plan.data
            if any(m["eligibility"] != "eligible" for m in plan["members"]):
                live.save(folder / ("rejected-preflight-" + str(index) + ".json"), plan)
                raise ValueError("portable preflight not fully eligible")
            destination = folder / "plans" / str(index)
            if not destination.exists():
                write_bundle(frozen, destination)
            elif (destination / "plan.json").read_bytes() != frozen.plan.raw:
                raise ValueError("immutable plan changed")
            registration = {
                "schemaVersion": "contractor.eval-registration/v1",
                "sourcePlanSha256": frozen.plan.sha256,
                "manifest": public_projection(frozen.plan),
                "source": {**source, "revision": dataset["revision"]},
                "variants": [
                    {
                        "id": name,
                        "kind": "audit",
                        "selector": "eval-hypotheses-" + name + "@1",
                        "runtimeLabels": ["facts-ab-debug"],
                        "inputMapping": {name: name for name in r.CONDITIONS},
                        "outputMapping": {},
                    }
                    for name in pair
                ],
                "recipes": [
                    {"memberId": m["member_id"], "case": native_case}
                    for m in plan["members"]
                ],
                "checks": [
                    {
                        "id": "hypothesis-quality",
                        "evaluator": "hypothesis-materials@1",
                        "implementationSha256": implementation,
                        "required": True,
                    }
                ],
                "comparison": {
                    "baseline": pair[0],
                    "candidate": pair[1],
                    "requiredEqual": ["source", "tasks"],
                    "allowedDifferences": comparison["allowed_differences"],
                    "gates": {"minCandidateEndToEndPass": 1, "maxQualityDrop": 0},
                },
                "budgets": {
                    "maxMembers": 10,
                    "maxInFlight": 8,
                    "wallMs": 86400000,
                    "maxObservedTotalTokens": None,
                },
            }
            create = {
                "name": "Hypothesis R8 source versus " + alternative,
                "controlMode": "external",
                "registration": registration,
            }
            live.save(folder / ("create-" + str(index) + ".json"), create)
            receipt = live.h.keyed_post(
                hclient,
                "/v1/projects/" + pid + "/eval-experiments",
                create,
                key="v500021-register-" + str(index),
            )
            live.save(folder / ("registration-" + str(index) + ".json"), receipt)
            current = hclient.request(
                "GET", "/v1/eval-experiments/" + receipt["experimentId"]
            )
            manifest["experiments"].append(
                {
                    "id": receipt["experimentId"],
                    "variants": pair,
                    "planSha256": current["planSha256"],
                    "setupSha256": r.digest(r.encoded(current["setup"])),
                    "portablePlanSha256": frozen.plan.sha256,
                    "memberOrder": plan["execution_order"],
                }
            )
        manifest["globalMemberOrder"] = [
            mid for e in manifest["experiments"] for mid in e["memberOrder"]
        ]
        random.Random(500021).shuffle(manifest["globalMemberOrder"])
    manifest["resources"] = [
        {"path": path, "sha256": r.digest(r.encoded(value))}
        for path, value in sorted(resources.items())
    ]
    live.save(folder / "resource-documents.json", resources)
    live.save(folder / "manifest-preflight.json", manifest)
    live.verify_remote(hclient, manifest)
    live.save(folder / "manifest.json", manifest)
    print(
        "Dataset imported; six frozen native/portable comparisons,60 unique eligible members, zero submissions"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://127.0.0.1:8080")
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--release-file", type=Path, required=True)
    parser.add_argument("--trace-directory", type=Path, required=True)
    parser.add_argument("--development-proof", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    args.folder.mkdir(parents=True, exist_ok=True)
    prepare(
        args.api,
        args.token_file,
        args.folder,
        args.release_file,
        args.trace_directory,
        args.development_proof,
    )
