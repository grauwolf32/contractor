"""Freeze actual public resources and native membership before measured model calls."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path

import study_live as live
import study_protocol as protocol
import study_recipe as r
import study_scoring as scoring


def prepare(
    args,
    *,
    materialize=None,
    implementation_digest=None,
    selectors_override=None,
    expected=24,
    repetitions_override=None,
    seed_override=None,
    project_name=None,
    scorer_name="source-domain-review@1",
    allowed_differences=None,
    rubric=None,
    verify_manifest=None,
    wall_ms=14400000,
    max_known_tokens=30000000,
    receipts_file="producer-library.json",
    receipts_key="producerLibrarySHA256",
    schema_version="source-graph-annotations-live/v2",
    quality_file=Path(scoring.__file__),
    parameter_mapping=None,
):
    sys.path.insert(0, str(args.playground / "evals/src"))
    import playground_evals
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

    campaign = protocol.identity(args.campaign, args.study)
    folder = args.folder
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "manifest.json").exists():
        raise ValueError("inspect the existing immutable plan;do not prepare over it")
    client = live.h.Client(args.api, args.token_file.read_text().strip())
    model = client.request("GET", "/v1/operations/settings/models")
    snapshot = client.request("GET", "/v1/operations/snapshot")
    if (
        snapshot["allocations"]
        or len(snapshot["runtimeAgents"]) != 4
        or any(
            a["state"] != "idle" or a["pendingReleaseAllocationIds"]
            for a in snapshot["runtimeAgents"]
        )
    ):
        raise ValueError("shared demo not idle;do not freeze during another lane")
    repetitions = (
        repetitions_override
        if repetitions_override is not None
        else (3 if args.study == "i1" else 1)
    )
    differences = ["workflow"] if allowed_differences is None else allowed_differences
    if expected < 2 or expected > 128 or expected % 2 or repetitions < 1:
        raise ValueError("bounded paired protocol")
    source_cases, truth, producers = (materialize or r.materials)(
        args.study, args.playground, args.producers
    )
    if len(source_cases) * repetitions * 2 != expected:
        raise ValueError("fixed matrix")
    original = None
    if materialize is None:
        original = protocol.verify_original_corpus(
            args.baseline, args.study, source_cases, truth, producers, scoring.RUBRIC
        )
    implementation = (implementation_digest or r.implementation_digest)()
    resources = {}

    def get(path):
        resources[path] = client.request("GET", path)
        return resources[path]

    selectors = selectors_override or protocol.selectors(args.study)
    for selector in selectors.values():
        name, version = selector.split("@")
        wf = get("/v1/workflows/" + name + "/versions/" + version)
        for stage in wf["stages"].values():
            for agent in stage["agents"].values():
                t = agent["template"]
                base = (
                    "/v1/configurations/agent-templates/"
                    + t["templateId"]
                    + "/versions/"
                    + t["version"]
                )
                get(base)
                get(base + "/instructions")
    get("/v1/configurations/model-policies/eval-i1-m1/versions/1")
    get("/v1/configurations/llm-gateways/local-litellm/versions/1")
    label = get("/v1/operations/runtime-labels/" + args.debug_label)
    debug = label["config"]
    get("/v1/operations/runtime-configs/" + debug["name"] + "/versions/" + debug["version"])
    intent_path = folder / "prepare-intent.json"
    new_intent = {
        "campaign": campaign,
        "createdAt": datetime.datetime.now(datetime.UTC).isoformat(),
        "implementationSHA256": implementation,
        "visibleSHA256": r.digest(
            r.encoded(
                {
                    k: {n: r.digest(raw) for n, (_media, raw) in v["inputs"].items()}
                    for k, v in source_cases.items()
                }
            )
        ),
        "truthSHA256": r.digest(r.encoded(truth)),
    }
    intent = json.loads(intent_path.read_text()) if intent_path.exists() else new_intent
    if any(
        intent[k] != new_intent[k]
        for k in ["campaign", "implementationSHA256", "visibleSHA256", "truthSHA256"]
    ):
        raise ValueError("preparation intent drift")
    live.save(intent_path, intent)
    live.save(folder / "private-truth.json", truth)
    live.save(folder / receipts_file, producers)
    files = {}
    case_docs = []
    native = {}
    frozen_cases = {}

    def doc(path, value):
        frozen = freeze_record(value)
        files[path] = frozen.raw
        return {"resource": path, "sha256": frozen.sha256}

    source = {
        "system": "security-playground",
        "id": campaign,
        "revision": "1",
        "sourceSha256": intent["visibleSHA256"],
    }
    registrations = Registrations(
        providers={"contractor@1": CONTRACTOR_REGISTRATION},
        scorers={
            scorer_name: ScorerRegistration(
                implementation,
                {"type": "object", "properties": {}, "additionalProperties": False},
                {},
            )
        },
    )
    with ManagedClient(args.api, args.token_file.read_text().strip()) as managed:
        project = managed.create_evaluation_project(
            name=project_name
            or (
                "I1 graph availability" if args.study == "i1" else "M1 fixed annotation consumption"
            ),
            description="Passive source judgments;debug;attributed review;no active target",
            idempotency_key=campaign + "-project",
        )
        pid = project["projectId"]
        for case, value in source_cases.items():
            refs = {}
            inputs = {}
            frozen_inputs = {}
            for role, (media, raw) in value["inputs"].items():
                path = "inputs/" + case + "/" + role + ".zip"
                destination = folder / path
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.exists() and destination.read_bytes() != raw:
                    raise ValueError("frozen archive drift")
                destination.write_bytes(raw)
                files[path] = raw
                sha = r.digest(raw)
                inputs[role] = {
                    "resource": path,
                    "sha256": sha,
                    "size_bytes": len(raw),
                    "media_type": media,
                }
                receipt = folder / "uploads" / (case + "-" + role + ".json")
                ref = (
                    json.loads(receipt.read_text())
                    if receipt.exists()
                    else managed.put_exact_project_artifact(
                        pid,
                        namespace="eval-material",
                        name=case + "-" + role,
                        media_type=media,
                        data=raw,
                    )
                )
                live.save(receipt, ref)
                refs[role] = {
                    "scope": "project",
                    "scopeId": pid,
                    **ref,
                    "sha256": sha,
                    "mediaType": media,
                    "sizeBytes": len(raw),
                }
                frozen_inputs[role] = {"path": str(destination), "sha256": sha}
            program = folder / "program" / (case + ".zip")
            program.parent.mkdir(exist_ok=True)
            program.write_bytes(value["programArchive"])
            params = value["parameters"]
            task = {
                "kind": "workflow",
                "objective": params["objective"],
                "parameters": {k: v for k, v in params.items() if k != "objective"},
            }
            case_docs.append(
                doc(
                    "cases/" + case + ".json",
                    {
                        "schema_version": "playground.case/v2",
                        "id": case,
                        "task": task,
                        "inputs": inputs,
                        "requires": [],
                        "outputs": {},
                        "evaluation": {"ground_truth": {}, "assertions": {}},
                        "provenance": {"sources": []},
                    },
                )
            )
            native[case] = {
                "id": case,
                "task": task,
                "inputs": refs,
                "requires": ["input.artifact@1"],
                "outputs": {},
                "source": source,
            }
            frozen_cases[case] = {
                "parameters": params,
                "inputs": frozen_inputs,
                "programArchive": str(program),
                "programSHA256": r.digest(value["programArchive"]),
                "sourceCase": value["sourceCase"],
                **(
                    {"producerMemberId": value["producerMemberId"]}
                    if "producerMemberId" in value
                    else {}
                ),
            }
        dataset = managed.import_dataset(
            pid,
            {
                "datasetId": campaign,
                "name": args.study + " exact source cases",
                "source": source,
                "privateChecks": [],
                "cases": list(native.values()),
            },
            key=campaign + "-dataset",
        )
        live.save(folder / "dataset.json", dataset)
        suite = doc(
            "suite.json",
            {
                "schema_version": "playground.suite/v2",
                "id": "source-" + args.study,
                "cases": case_docs,
                "scoring": {
                    "decision": "all_required_pass",
                    "checks": [
                        {
                            "id": "source-quality",
                            "scorer": scorer_name,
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
        roles = list(next(iter(source_cases.values()))["inputs"])
        for arm, selector in selectors.items():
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
                        "workflow": selector,
                        "runtime_labels": [args.debug_label],
                        "parameter_mapping": parameter_mapping
                        if parameter_mapping is not None
                        else {
                            "target": "parameters.target",
                            "objective": "objective",
                            "context": "parameters.context",
                        },
                    },
                    "input_mapping": {
                        key: {
                            "slot": key,
                            "namespace": "inputs",
                            "media_type": next(iter(source_cases.values()))["inputs"][key][0],
                        }
                        for key in roles
                    },
                    "output_mapping": {},
                    "normalizers": [],
                },
            )
        experiment = doc(
            "experiment.json",
            {
                "schema_version": "playground.experiment/v1",
                "id": campaign,
                "suites": [suite],
                "variants": [{"id": arm, "binding": binding} for arm, binding in bindings.items()],
                "repetitions": repetitions,
                "order": {
                    "kind": "seeded_shuffle",
                    "seed": seed_override
                    if seed_override is not None
                    else (511301 if args.study == "i1" else 511302),
                },
                "budgets": {
                    "max_members": expected,
                    "max_in_flight": 8,
                    "wall_ms": wall_ms,
                    "max_observed_total_tokens": max_known_tokens,
                },
                "comparison": {
                    "baseline": "control",
                    "candidate": "candidate",
                    "required_equal": ["source", "tasks", "scorers"],
                    "allowed_differences": differences,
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
            experiment,
            files,
            registrations=registrations,
            adapters={
                ("contractor@1", "existing-demo"): ContractorAdapter(managed, "existing-demo")
            },
            created_at=intent["createdAt"],
        )
        plan = frozen.plan.data
        if len(plan["members"]) != expected or any(
            v["eligibility"] != "eligible" for v in plan["members"]
        ):
            live.save(folder / "rejected-preflight.json", plan)
            raise ValueError("preflight rejected;zero model submissions")
        if not (folder / "plan").exists():
            write_bundle(frozen, folder / "plan")
        elif (folder / "plan/plan.json").read_bytes() != frozen.plan.raw:
            raise ValueError("portable freeze drift")
        registration = {
            "schemaVersion": "contractor.eval-registration/v1",
            "sourcePlanSha256": frozen.plan.sha256,
            "manifest": public_projection(frozen.plan),
            "source": {**source, "revision": dataset["revision"]},
            "variants": [
                {
                    "id": arm,
                    "kind": "workflow",
                    "selector": selector,
                    "runtimeLabels": [args.debug_label],
                    "parameters": {"objective": "$task.objective"},
                    "inputMapping": {key: key for key in roles},
                    "outputMapping": {},
                }
                for arm, selector in selectors.items()
            ],
            "recipes": [
                {"memberId": item["member_id"], "case": native[item["case_id"]]}
                for item in plan["members"]
            ],
            "checks": [
                {
                    "id": "source-quality",
                    "evaluator": scorer_name,
                    "implementationSha256": implementation,
                    "required": True,
                }
            ],
            "comparison": {
                "baseline": "control",
                "candidate": "candidate",
                "requiredEqual": ["source", "tasks"],
                "allowedDifferences": differences,
                "gates": {"minCandidateEndToEndPass": 1, "maxQualityDrop": 0},
            },
            "budgets": {
                "maxMembers": expected,
                "maxInFlight": 8,
                "wallMs": wall_ms,
                "maxObservedTotalTokens": max_known_tokens,
            },
        }
        r.tr.validate_native_tasks(registration["variants"], native, frozen_cases)
        create = {
            "name": args.study.upper() + " source evidence comparison",
            "controlMode": "external",
            "registration": registration,
        }
        live.save(folder / "create.json", create)
        receipt = live.h.keyed_post(
            client,
            "/v1/projects/" + pid + "/eval-experiments",
            create,
            key=campaign + "-register",
        )
        live.save(folder / "registration.json", receipt)
        until = time.monotonic() + 90
        while True:
            current = client.request("GET", "/v1/eval-experiments/" + receipt["experimentId"])
            if current["state"] == "ready":
                break
            if current["state"] != "preparing" or time.monotonic() >= until:
                raise ValueError("native preparation did not settle;reconcile exact receipt")
            time.sleep(0.5)
    protocol.await_comparison_views(client, receipt["experimentId"], expected_pairs=expected // 2)
    sdk_root = Path(playground_evals.__file__).resolve().parents[2]
    sdk_files = sorted(
        p
        for base in [sdk_root / "src/playground_evals", sdk_root / "schemas"]
        for p in base.rglob("*")
        if p.is_file() and p.suffix in [".py", ".json"] and "__pycache__" not in p.parts
    )
    if len(sdk_files) > 1000 or sum(p.stat().st_size for p in sdk_files) > 16 << 20:
        raise ValueError("SDK closure bound")
    manifest = {
        "schemaVersion": schema_version,
        "campaign": campaign,
        "debugLabel": args.debug_label,
        "debugLabelSelection": label,
        **({"originalExperiment": original["experiment"]} if original is not None else {}),
        "qualitySHA256": r.digest(quality_file.read_bytes()),
        "study": args.study,
        "api": args.api,
        "tokenFile": str(args.token_file),
        "demo": str(args.demo),
        "serverRelease": str((args.demo / "current").resolve()),
        "runtimeRelease": str((args.demo / "runtime-current").resolve()),
        "traceDirectory": str(args.trace_directory),
        "expected": expected,
        "concurrency": 8,
        "implementationSHA256": implementation,
        "modelSelection": model,
        "skills": {},
        "runtimeIds": sorted(a["instanceId"] for a in snapshot["runtimeAgents"]),
        "resources": [
            {"path": path, "sha256": r.digest(r.encoded(value))}
            for path, value in sorted(resources.items())
        ],
        "sdkFiles": {str(p): r.digest(p.read_bytes()) for p in sdk_files},
        "cases": frozen_cases,
        "truthSHA256": intent["truthSHA256"],
        receipts_key: r.digest(r.encoded(producers)),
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
            "wallMs": wall_ms,
            "reservation": 3032768,
            "maxKnownTokens": max_known_tokens,
        },
        "rubric": scoring.RUBRIC if rubric is None else rubric,
    }
    live.save(folder / "resource-documents.json", resources)
    live.save(folder / "manifest-preflight.json", manifest)
    (verify_manifest or live.verify)(client, manifest)
    live.save(folder / "manifest.json", manifest)
    print(
        "Frozen",
        args.study,
        expected,
        "members",
        expected // 2,
        "verified native pairs;zero model submissions",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default="http://127.0.0.1:8080")
    parser.add_argument("--study", choices=["i1", "m1"], required=True)
    parser.add_argument("--campaign", required=True)
    parser.add_argument("--debug-label", required=True)
    for name in [
        "folder",
        "token-file",
        "playground",
        "producers",
        "demo",
        "trace-directory",
        "baseline",
    ]:
        parser.add_argument("--" + name, type=Path, required=True)
    os.umask(0o077)
    prepare(parser.parse_args())
