"""Resolve the prepared package through Playground and register one native external Eval.

This performs metadata/artifact writes only. Dispatch is a separate explicit CLI.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import live
import playground_evals
from fixtures import ROOT, case_bytes, cases, digest, encoded, verify_lock
from playground_evals.adapters.bindings import CONTRACTOR_REGISTRATION
from playground_evals.adapters.contractor import ContractorAdapter
from playground_evals.experiments import freeze_plan, write_bundle
from playground_evals.formats import (
    Registrations,
    ScorerRegistration,
    public_projection,
)
from playground_evals.managed import ManagedClient
from prepare import authoring


def prepare(api, token_file, folder, trace_directory, release_file, routes_file):
    if (folder / "manifest.json").exists():
        raise ValueError(
            "reconcile existing immutable experiment before preparing again"
        )
    if api.rstrip("/") != "http://127.0.0.1:8080":
        raise ValueError("existing demo required")
    route_rows = live.route_services.route_config(routes_file)
    if not live.route_services.check(route_rows):
        raise ValueError("healthy supervised demo routes required")
    route_pin = live.route_services.route_pin(route_rows)
    lock = verify_lock()
    scorer = digest(encoded(lock))
    protocol = json.loads((ROOT / "protocol.json").read_bytes())
    version = protocol["studyConfigVersion"]
    debug_label = protocol["debugRuntimeLabel"]
    token = token_file.read_text().strip()
    client = live.h.Client(api, token)
    snapshot = client.request("GET", "/v1/operations/snapshot")
    models = client.request("GET", "/v1/operations/settings/models")
    scheduler = client.request("GET", "/v1/operations/settings/scheduler")
    queue = client.request("GET", "/v1/queue/control")
    if (
        queue["paused"]
        or snapshot["allocations"]
        # This fixed protocol has explicit policy pins. Qualify every deployed
        # route conservatively before freezing a new immutable comparison.
        or not scheduler["modelLimits"]
        or min(scheduler["modelLimits"].values()) < protocol["concurrency"]
    ):
        raise ValueError("idle demo/open queue/admission at least12 required")
    if (
        len(snapshot["runtimeAgents"]) != 4
        or sum(a["availableSlots"] for a in snapshot["runtimeAgents"]) != 16
    ):
        raise ValueError("four Runtime owners/sixteen slots required")
    protocol = json.loads((ROOT / "protocol.json").read_bytes())
    intent_path = folder / "prepare-intent.json"
    intent = (
        live.h.load(intent_path)
        if intent_path.exists()
        else {
            "createdAt": datetime.now(UTC).isoformat(),
            "scorerSha256": scorer,
            "sourceLockSha256": digest(encoded(lock)),
            "models": models,
            "scheduler": scheduler,
            "debugBinding": client.request(
                "GET", "/v1/operations/runtime-labels/" + debug_label
            ),
        }
    )
    if intent["scorerSha256"] != scorer:
        raise ValueError("retained preparation source changed")
    if (
        intent["models"] != models
        or intent["scheduler"] != scheduler
        or intent["debugBinding"]
        != client.request("GET", "/v1/operations/runtime-labels/" + debug_label)
    ):
        raise ValueError("retained preparation model/admission/debug selection changed")
    live.save_immutable(intent_path, intent)
    package = folder / "authoring"
    if not package.exists():
        from playground_evals import formats

        authoring(package, formats)
    prepared = live.h.load(package / "prepared.json")
    if prepared["sourceLockSha256"] != scorer:
        raise ValueError("unpublished authoring source changed")
    files = {
        name: (package / "public" / name).read_bytes()
        for name in prepared["resourceDigests"]
    }
    resources = {}
    paths = ["/v1/configurations/llm-gateways/local-litellm/versions/1"]
    for policy, policy_version in [
        ("planner-worker-eval-worker", protocol["workerPolicyVersion"]),
        ("planner-worker-eval-planner", protocol["plannerPolicyVersion"]),
        tuple(protocol["summarizerPolicy"].split("@")),
        tuple(protocol["compactorPolicy"].split("@")),
    ]:
        paths.append(
            "/v1/configurations/model-policies/"
            + policy
            + "/versions/"
            + policy_version
        )
    for arm in protocol["arms"]:
        name = "planner-worker-eval-" + arm
        paths += [
            "/v1/workflows/" + name + "/versions/" + version,
            "/v1/configurations/agent-templates/" + name + "/versions/" + version,
            "/v1/configurations/agent-templates/"
            + name
            + "/versions/"
            + version
            + "/instructions",
        ]
    for path in paths:
        resources[path] = client.request("GET", path)
    for arm in protocol["arms"]:
        if (
            resources[
                "/v1/workflows/planner-worker-eval-" + arm + "/versions/" + version
            ]["stageTimeoutSeconds"]
            != 3600
        ):
            raise ValueError("Workflow Stage pin changed")
    public_source = {
        "system": "security-playground",
        "id": protocol["id"],
        "revision": protocol["id"],
        "sourceSha256": digest(encoded(lock["cases"])),
    }
    fixtures = cases()
    with ManagedClient(api, token) as managed:
        project = managed.create_evaluation_project(
            name="Planner Worker comparison 20261130",
            description="Forty frozen ordinary Workflow members; debug; unchanged models; native early metadata feedback",
            idempotency_key=protocol["id"] + "-project",
        )
        pid = project["projectId"]
        native_cases = {}
        for case_id, fixture in fixtures.items():
            raw = case_bytes(fixture["case"])
            ref_path = folder / ("input-" + case_id + ".json")
            if ref_path.exists():
                ref = live.h.load(ref_path)
            else:
                ref = managed.put_exact_project_artifact(
                    pid,
                    namespace="planner-worker",
                    name=case_id,
                    media_type="application/json",
                    data=raw,
                )
                live.save(ref_path, ref)
            native_cases[case_id] = {
                "id": case_id,
                "task": {
                    "kind": "context-analysis",
                    "objective": "Complete the full source-declared analysis and publish its required JSON report.",
                    "parameters": {},
                },
                "inputs": {
                    "source": {
                        "scope": "project",
                        "scopeId": pid,
                        **ref,
                        "sha256": digest(raw),
                        "mediaType": "application/json",
                        "sizeBytes": len(raw),
                    }
                },
                # Native execution capabilities describe artifact access;
                # `report` remains the portable output role mapped below.
                "requires": ["output.artifact@1"],
                "outputs": {
                    "report": {"required": True, "mediaTypes": ["application/json"]}
                },
                "source": public_source,
            }
        dataset = managed.import_dataset(
            pid,
            {
                "datasetId": protocol["id"],
                "name": "Planner Worker four fixed cases",
                "source": public_source,
                "privateChecks": [],
                "cases": list(native_cases.values()),
            },
            key=protocol["id"] + "-dataset",
        )
        live.save(folder / "dataset.json", dataset)
        frozen = freeze_plan(
            prepared["experimentResource"],
            files,
            registrations=Registrations(
                providers={"contractor@1": CONTRACTOR_REGISTRATION},
                scorers={
                    protocol["scorerId"]: ScorerRegistration(
                        scorer,
                        {
                            "type": "object",
                            "properties": {},
                            "additionalProperties": False,
                        },
                        {},
                    )
                },
            ),
            adapters={
                ("contractor@1", "existing-demo"): ContractorAdapter(
                    managed, "existing-demo"
                )
            },
            created_at=intent["createdAt"],
        )
        plan = frozen.plan.data
        if len(plan["members"]) != 40 or any(
            m["eligibility"] != "eligible" for m in plan["members"]
        ):
            live.save(folder / "rejected-preflight.json", plan)
            raise ValueError("all forty portable members must be actually eligible")
        destination = folder / "plan"
        if not destination.exists():
            write_bundle(frozen, destination)
        elif (destination / "plan.json").read_bytes() != frozen.plan.raw:
            raise ValueError("immutable plan changed")
        check = {
            "id": "artifact-quality",
            "evaluator": protocol["scorerId"],
            "implementationSha256": scorer,
            "required": True,
        }
        registration = {
            "schemaVersion": "contractor.eval-registration/v1",
            "sourcePlanSha256": frozen.plan.sha256,
            "manifest": public_projection(frozen.plan),
            "source": {**public_source, "revision": dataset["revision"]},
            "variants": [
                {
                    "id": arm,
                    "kind": "workflow",
                    "selector": "planner-worker-eval-" + arm + "@" + version,
                    "runtimeLabels": [debug_label],
                    "inputMapping": {"source": "source"},
                    "outputMapping": {"report": "result"},
                }
                for arm in protocol["arms"]
            ],
            "recipes": [
                {"memberId": m["member_id"], "case": native_cases[m["case_id"]]}
                for m in plan["members"]
            ],
            "checks": [check],
            "comparison": {
                "baseline": protocol["arms"][0],
                "candidate": protocol["arms"][1],
                "requiredEqual": ["source", "tasks"],
                "allowedDifferences": ["workflow", "instructions", "skill_refs"],
                "gates": {
                    "minCandidateEndToEndPass": 1,
                    "maxQualityDrop": 0,
                    "maxTotalTokensRatio": 1.0,
                },
            },
            "budgets": {
                "maxMembers": 40,
                "maxInFlight": protocol["concurrency"],
                "wallMs": protocol["wallMs"],
                "maxObservedTotalTokens": None,
            },
        }
        create = {
            "name": "Streamline summary versus Passthrough compaction",
            "controlMode": "external",
            "registration": registration,
        }
        live.save(folder / "create.json", create)
        receipt = live.h.keyed_post(
            client,
            "/v1/projects/" + pid + "/eval-experiments",
            create,
            key=protocol["id"] + "-registration",
        )
        live.save(folder / "registration.json", receipt)
    current = client.request("GET", "/v1/eval-experiments/" + receipt["experimentId"])
    sdk_root = Path(playground_evals.__file__).resolve().parents[2]
    sdk_files = sorted(
        p
        for directory in [sdk_root / "src/playground_evals", sdk_root / "schemas"]
        for p in directory.rglob("*")
        if p.is_file() and p.suffix in {".py", ".json"} and "__pycache__" not in p.parts
    )
    if len(sdk_files) > 1000 or sum(p.stat().st_size for p in sdk_files) > 16 << 20:
        raise ValueError("SDK closure bound")
    manifest = {
        "schemaVersion": "planner-worker-live/v7",
        "concurrency": protocol["concurrency"],
        "expected": protocol["expected"],
        "debugLabel": debug_label,
        "contextThresholdTokens": protocol["contextThresholdTokens"],
        "completionPolicy": protocol["completionPolicy"],
        "api": api,
        "tokenFile": str(token_file),
        "traceDirectory": str(trace_directory),
        "routesFile": str(routes_file.resolve()),
        "routesSha256": route_pin,
        "experimentId": receipt["experimentId"],
        "projectId": pid,
        "planSha256": current["planSha256"],
        "setupSha256": digest(encoded(current["setup"])),
        "source": current["setup"]["source"],
        "scorerSha256": scorer,
        "models": models,
        "scheduler": scheduler,
        "debugBinding": client.request(
            "GET", "/v1/operations/runtime-labels/" + debug_label
        ),
        "resources": [
            {"path": path, "sha256": digest(encoded(value))}
            for path, value in sorted(resources.items())
        ],
        "sdkFiles": {str(p): digest(p.read_bytes()) for p in sdk_files},
        "release": live.h.load(release_file),
        "releaseManifestPath": str(release_file),
        "memberOrder": plan["execution_order"],
        "memberMs": protocol["memberMs"],
        "wallMs": protocol["wallMs"],
        "check": check,
        "normalizer": {
            "id": "contractor-output@5",
            "implementationSha256": "sha256:85e0d1b05eefd86a4e2e405d7e96c22ff257cdf7fbb3535113d47313417c4308",
        },
        "maxObservedTotalTokens": None,
    }
    live.save(folder / "resource-documents.json", resources)
    live.save(folder / "manifest-preflight.json", manifest)
    rows = live.verify_remote(client, manifest, initial=True)
    pairs = client.pages("/v1/eval-experiments/" + receipt["experimentId"] + "/pairs")
    if len(pairs) != 20 or any(
        "pins-unverified" in pair["exclusions"] for pair in pairs
    ):
        raise ValueError("native equal source/task pin coverage")
    live.save(folder / "manifest.json", manifest)
    safe = {
        k: manifest[k]
        for k in [
            "experimentId",
            "projectId",
            "planSha256",
            "setupSha256",
            "scorerSha256",
            "source",
            "memberOrder",
            "memberMs",
            "wallMs",
            "normalizer",
        ]
    }
    safe.update(
        expected=40,
        concurrency=protocol["concurrency"],
        eligible=len(rows),
        modelSelectionSHA256=digest(encoded(models)),
        debugBindingSHA256=digest(encoded(manifest["debugBinding"])),
        resources=manifest["resources"],
        release={
            key: manifest["release"][key]
            for key in [
                "source_commit",
                "runtime_source_commit",
                "cloud_runtime_revision",
                "integrated_main_commit",
                "server_binary_sha256",
                "schema_version",
                "ui_version",
            ]
        },
        releaseManifestSHA256=digest(encoded(manifest["release"])),
        privateTruthUploaded=False,
        submissions=0,
        originPush=False,
    )
    live.save(folder / "safe-freeze.json", safe)
    print(
        "One external Managed Eval frozen:40eligible members,20verified pairs,concurrency12,zero submissions",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["token-file", "folder", "trace-directory", "release-file"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--api", default="http://127.0.0.1:8080")
    parser.add_argument("--routes-file", type=Path, required=True)
    args = parser.parse_args()
    prepare(
        args.api,
        args.token_file,
        args.folder,
        args.trace_directory,
        args.release_file,
        args.routes_file,
    )


if __name__ == "__main__":
    main()
