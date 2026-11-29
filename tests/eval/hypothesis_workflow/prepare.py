"""Freeze16 ordinary demo Audit members; preparation submits no model work."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import harness_live as live
import harness_recipe as r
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


def prepare(api, token_file, folder, trace_directory, release_file):
    if (folder / "manifest.json").exists():
        raise ValueError("inspect existing immutable pilot before preparing again")
    r.verify_documents()
    token = token_file.read_text().strip()
    client = live.h.Client(api, token)
    resources = {}

    def get(path):
        if path not in resources:
            resources[path] = client.request("GET", path)
        return resources[path]

    for variant, version in r.VARIANTS.items():
        get("/v1/audit-profiles/eval-hypothesis-workflow-" + variant + "/versions/1")
        workflow = get(
            "/v1/workflows/eval-hypothesis-workflow-" + variant + "/versions/1"
        )
        if workflow["stageTimeoutSeconds"] != 3600:
            raise ValueError("published Stage deadline drift")
    for version in ["1", "2"]:
        get(
            "/v1/configurations/agent-templates/audit_hypothesis_generator/versions/"
            + version
        )
        get(
            "/v1/configurations/agent-templates/audit_hypothesis_generator/versions/"
            + version
            + "/instructions"
        )
    get("/v1/configurations/model-policies/eval-hypothesis-materials/versions/1")
    get("/v1/configurations/llm-gateways/local-litellm/versions/1")
    models = get("/v1/operations/settings/models")
    skills = {}
    for name in ["stride", "stride-grounded-v2"]:
        meta = client.request("GET", "/v1/artifacts/skills/" + name + "/metadata")
        ref = meta["artifact"]
        raw = client.request(
            "GET",
            "/v1/artifacts/skills/" + name + "?revision=" + ref["revision"],
            raw=True,
        )
        skills[name] = {
            "ref": ref,
            "digest": r.digest(raw),
            "size": len(raw),
            "snapshot": {
                "name": name,
                "source": ref,
                "sourceDigest": r.digest(raw),
                "sourceSize": len(raw),
            },
        }
    state_path = folder / "prepare-intent.json"
    intent = (
        r.decode(state_path.read_bytes())
        if state_path.exists()
        else {
            "protocol": "v500027-v1",
            "createdAt": __import__("datetime")
            .datetime.now(__import__("datetime").UTC)
            .isoformat(),
            "implementationSha256": r.implementation_digest(),
            "sourcePins": r.source_pins(),
        }
    )
    if (
        intent["implementationSha256"] != r.implementation_digest()
        or intent["sourcePins"] != r.source_pins()
    ):
        raise ValueError("preparation intent drift; reconcile retained resources")
    live.save(state_path, intent)
    implementation = r.implementation_digest()
    registrations = Registrations(
        providers={"contractor@1": CONTRACTOR_REGISTRATION},
        scorers={
            "hypothesis-workflow@1": ScorerRegistration(
                implementation,
                {"type": "object", "properties": {}, "additionalProperties": False},
                {},
            )
        },
    )
    files, cases, native_cases = {}, [], {}

    def doc(path, value):
        frozen = freeze_record(value)
        files[path] = frozen.raw
        return {"resource": path, "sha256": frozen.sha256}

    task = {"kind": "audit", "objective": r.OBJECTIVE, "parameters": {}}
    for case_id in r.CASES:
        raw = r.bundle(case_id)
        path = "inputs/" + case_id + ".txt"
        files[path] = raw
        case = {
            "schema_version": "playground.case/v2",
            "id": case_id,
            "task": task,
            "inputs": {
                "material": {
                    "resource": path,
                    "sha256": r.digest(raw),
                    "size_bytes": len(raw),
                    "media_type": "text/plain",
                }
            },
            "requires": [],
            "outputs": {},
            "evaluation": {"ground_truth": {}, "assertions": {}},
            "provenance": {"sources": []},
        }
        cases.append(doc("cases/" + case_id + ".json", case))
    suite = doc(
        "suite.json",
        {
            "schema_version": "playground.suite/v2",
            "id": "hypothesis-workflow",
            "cases": cases,
            "scoring": {
                "decision": "all_required_pass",
                "checks": [
                    {
                        "id": "hypothesis-quality",
                        "scorer": "hypothesis-workflow@1",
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
    source = {
        "system": "security-playground",
        "id": "hypothesis-workflow-20261129",
        "revision": "1",
        "sourceSha256": r.digest(
            r.encoded({case: r.digest(r.bundle(case)) for case in r.CASES})
        ),
    }
    release = r.decode(release_file.read_bytes())
    manifest = {
        "schemaVersion": "hypothesis-workflow-live/v1",
        "api": api,
        "tokenFile": str(token_file),
        "traceDirectory": str(trace_directory),
        "expected": r.EXPECTED,
        "concurrency": r.CONCURRENCY,
        "sourcePins": r.source_pins(),
        "implementationSha256": implementation,
        "modelSelection": models,
        "skills": skills,
        "release": release,
        "budgets": {
            "memberMs": 4500000,
            "wallMs": 14400000,
            "maxObservedTotalTokens": 30000000,
            "memberTokenReservation": 3032768,
        },
        "normalizer": {
            "id": "contractor-output@5",
            "implementationSha256": "sha256:85e0d1b05eefd86a4e2e405d7e96c22ff257cdf7fbb3535113d47313417c4308",
        },
    }
    sdk_root = Path(playground_evals.__file__).resolve().parents[2]
    sdk_files = sorted(
        p
        for folder in [sdk_root / "src/playground_evals", sdk_root / "schemas"]
        for p in folder.rglob("*")
        if p.is_file() and p.suffix in [".py", ".json"] and "__pycache__" not in p.parts
    )
    if len(sdk_files) > 1000 or sum(p.stat().st_size for p in sdk_files) > 16 << 20:
        raise ValueError("SDK closure bound")
    manifest["sdkFiles"] = {str(p): r.digest(p.read_bytes()) for p in sdk_files}
    with ManagedClient(api, token) as managed:
        project = managed.create_evaluation_project(
            name="Hypothesis harness pilot 20261129",
            description="Fresh two-case instruction/Skill bundle pilot; agent judgment, not vulnerability verification",
            idempotency_key="v500027-project-v1",
        )
        pid = project["projectId"]
        for case_id in r.CASES:
            path = folder / ("input-" + case_id + ".json")
            if path.exists():
                ref = r.decode(path.read_bytes())
            else:
                ref = managed.put_exact_project_artifact(
                    pid,
                    namespace="hypothesis-workflow",
                    name=case_id,
                    media_type="text/plain",
                    data=r.bundle(case_id),
                )
                live.save(path, ref)
            native_cases[case_id] = {
                "id": case_id,
                "task": task,
                "inputs": {
                    "material": {
                        "scope": "project",
                        "scopeId": pid,
                        **ref,
                        "sha256": r.digest(r.bundle(case_id)),
                        "mediaType": "text/plain",
                        "sizeBytes": len(r.bundle(case_id)),
                    }
                },
                "requires": ["input.artifact@1"],
                "outputs": {},
                "source": source,
            }
        dataset = managed.import_dataset(
            pid,
            {
                "datasetId": "hypothesis-workflow-r11",
                "name": "Hypothesis harness fresh cases",
                "source": source,
                "privateChecks": [],
                "cases": list(native_cases.values()),
            },
            key="v500027-dataset-v1",
        )
        live.save(folder / "dataset.json", dataset)
        bindings = {}
        for variant in r.VARIANTS:
            bindings[variant] = doc(
                "bindings/" + variant + ".json",
                {
                    "schema_version": "playground.binding/v1",
                    "id": variant,
                    "provider": "contractor@1",
                    "capabilities": [],
                    "connection": "existing-demo",
                    "settings": {
                        "mode": "audit",
                        "audit_profile": {
                            "name": "eval-hypothesis-workflow-" + variant,
                            "version": "1",
                        },
                        "runtime_labels": ["facts-ab-debug"],
                    },
                    "input_mapping": {
                        "material": {
                            "slot": "material",
                            "namespace": "inputs",
                            "media_type": "text/plain",
                        }
                    },
                    "output_mapping": {},
                    "normalizers": [],
                },
            )
        comparison = {
            "baseline": "control",
            "candidate": "candidate",
            "required_equal": ["source", "tasks", "scorers"],
            "allowed_differences": [
                "audit_profile",
                "instructions",
                "workflow",
                "skill_refs",
            ],
        }
        exp_ref = doc(
            "experiment.json",
            {
                "schema_version": "playground.experiment/v1",
                "id": "hypothesis-workflow-20261129-v1",
                "suites": [suite],
                "variants": [
                    {"id": name, "binding": bindings[name]} for name in r.VARIANTS
                ],
                "repetitions": 4,
                "order": {"kind": "seeded_shuffle", "seed": 500027},
                "budgets": {
                    "max_members": 16,
                    "max_in_flight": 8,
                    "wall_ms": 14400000,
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
            files,
            registrations=registrations,
            adapters={
                ("contractor@1", "existing-demo"): ContractorAdapter(
                    managed, "existing-demo"
                )
            },
            created_at=intent["createdAt"],
        )
        plan = frozen.plan.data
        if len(plan["members"]) != 16 or any(
            member["eligibility"] != "eligible" for member in plan["members"]
        ):
            live.save(folder / "rejected-preflight.json", plan)
            raise ValueError("portable member eligibility")
        destination = folder / "plan"
        if not destination.exists():
            write_bundle(frozen, destination)
        elif (destination / "plan.json").read_bytes() != frozen.plan.raw:
            raise ValueError("immutable plan drift")
        registration = {
            "schemaVersion": "contractor.eval-registration/v1",
            "sourcePlanSha256": frozen.plan.sha256,
            "manifest": public_projection(frozen.plan),
            "source": {**source, "revision": dataset["revision"]},
            "variants": [
                {
                    "id": name,
                    "kind": "audit",
                    "selector": "eval-hypothesis-workflow-" + name + "@1",
                    "runtimeLabels": ["facts-ab-debug"],
                    "inputMapping": {"material": "material"},
                    "outputMapping": {},
                }
                for name in r.VARIANTS
            ],
            "recipes": [
                {
                    "memberId": member["member_id"],
                    "case": native_cases[member["case_id"]],
                }
                for member in plan["members"]
            ],
            "checks": [
                {
                    "id": "hypothesis-quality",
                    "evaluator": "hypothesis-workflow@1",
                    "implementationSha256": implementation,
                    "required": True,
                }
            ],
            "comparison": {
                "baseline": "control",
                "candidate": "candidate",
                "requiredEqual": ["source", "tasks"],
                "allowedDifferences": comparison["allowed_differences"],
                "gates": {"minCandidateEndToEndPass": 1, "maxQualityDrop": 0},
            },
            "budgets": {
                "maxMembers": 16,
                "maxInFlight": 8,
                "wallMs": 14400000,
                "maxObservedTotalTokens": None,
            },
        }
        create = {
            "name": "Hypothesis harness R11 control versus candidate",
            "controlMode": "external",
            "registration": registration,
        }
        live.save(folder / "create.json", create)
        receipt = live.h.keyed_post(
            client,
            "/v1/projects/" + pid + "/eval-experiments",
            create,
            key="v500027-register-v1",
        )
        live.save(folder / "registration.json", receipt)
        current = client.request(
            "GET", "/v1/eval-experiments/" + receipt["experimentId"]
        )
        manifest.update(
            projectId=pid,
            dataset=dataset,
            experiment={
                "id": receipt["experimentId"],
                "planSha256": current["planSha256"],
                "setupSha256": r.digest(r.encoded(current["setup"])),
                "portablePlanSha256": frozen.plan.sha256,
            },
            memberOrder=plan["execution_order"],
        )
    manifest["resources"] = [
        {"path": path, "sha256": r.digest(r.encoded(value))}
        for path, value in sorted(resources.items())
    ]
    live.save(folder / "resource-documents.json", resources)
    live.save(folder / "manifest-preflight.json", manifest)
    live.verify_remote(client, manifest)
    live.save(folder / "manifest.json", manifest)
    print(
        "Fresh ordinary Workflow follow-up;16 native members and8 verified pairs; zero submissions"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["api", "token-file", "folder", "trace-directory", "release-file"]:
        parser.add_argument(
            "--" + name, required=True, type=str if name == "api" else Path
        )
    args = parser.parse_args()
    os.umask(0o077)
    args.folder.mkdir(parents=True, exist_ok=True)
    prepare(
        args.api, args.token_file, args.folder, args.trace_directory, args.release_file
    )


if __name__ == "__main__":
    main()
