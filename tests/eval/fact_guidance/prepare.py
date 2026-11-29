"""Freeze eight identical-configuration delivery probes in ordinary Managed Evals."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from playground_evals.managed import ManagedClient

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
CASES = ["named-memory", "artifact-record", "empty-notes", "processing-only"]


def digest(raw):
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def pins():
    return {
        name: digest((ROOT / "cases" / (name + ".json")).read_bytes()) for name in CASES
    }


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def prepare(api, token_file, folder):
    if (folder / "manifest.json").exists():
        raise RuntimeError("Inspect retained immutable preparation before repeat")
    token = token_file.read_text().strip()
    with ManagedClient(api, token) as client:
        project = client.create_evaluation_project(
            name="Fact source guidance delivery 20261129",
            description="Four fresh scenarios, two identical configuration replicate arms; no causal A/B claim",
            idempotency_key="v500028-project-v1",
        )
        pid = project["projectId"]
        cases = []
        for name in CASES:
            raw = (ROOT / "cases" / (name + ".json")).read_bytes()
            ref = client.put_exact_project_artifact(
                pid,
                namespace="fact-guidance",
                name=name,
                media_type="application/json",
                data=raw,
            )
            cases.append(
                {
                    "id": name,
                    "task": {
                        "kind": "memory-extraction",
                        "objective": "Select useful reported target observations from the exact supplied material, using memory_name only for a named note or sources for an exact already-read artifact. Zero useful observations is valid.",
                        "parameters": {},
                    },
                    "inputs": {
                        "memories": {
                            "scope": "project",
                            "scopeId": pid,
                            **ref,
                            "sha256": digest(raw),
                            "mediaType": "application/json",
                            "sizeBytes": len(raw),
                        }
                    },
                    "requires": [],
                    "outputs": {},
                }
            )
        body = {
            "datasetId": "fact-source-guidance-20261129",
            "name": "Fact source guidance fresh probes",
            "cases": cases,
            "privateChecks": [
                {
                    "id": "source-guidance",
                    "revision": "v1",
                    "rubric": "Review actual source receipts and useful attributed observations. A named note uses its exact memory slice; a record without note names uses its selected artifact. Empty and processing-only material need no target fact. Source attachment is not independent verification.",
                    "expected": {
                        "protocol": "Delivery probe; two identical configuration arms, not a treatment comparison."
                    },
                }
            ],
        }
        dataset = client.import_dataset(pid, body, key="v500028-dataset-v1")
        draft = {
            "dataset": {"id": body["datasetId"], "revision": dataset["revision"]},
            "caseIds": CASES,
            "variants": [
                {
                    "id": arm,
                    "kind": "audit",
                    "selector": "fact-source-guidance-probe@1",
                    "runtimeLabels": ["facts-ab-debug"],
                }
                for arm in ["replicate-a", "replicate-b"]
            ],
            "repetitions": 1,
            "order": {"kind": "alternating"},
            "checks": [
                {
                    "id": "source-guidance",
                    "evaluator": "human-review@1",
                    "rubricRevision": "v1",
                    "required": True,
                }
            ],
            "comparison": {
                "baseline": "replicate-a",
                "candidate": "replicate-b",
                "gates": {"minCandidateEndToEndPass": 1, "maxQualityDrop": 0},
                "requiredEqual": [
                    "source",
                    "tasks",
                    "scorers",
                    "models",
                    "tools",
                    "sampling",
                    "execution",
                    "audit-interaction",
                ],
                "allowedDifferences": [],
            },
            "budgets": {
                "maxMembers": 8,
                "maxInFlight": 8,
                "wallMs": 7200000,
                "maxObservedTotalTokens": 32000000,
            },
        }
        # Creation and Prepare freeze ordinary server-controlled execution; no
        # Start command is sent here and no model member is dispatched.
        created, _ = client.create_native(
            pid,
            {
                "name": "Fact source guidance identical-configuration replicates",
                "controlMode": "server",
                "draft": draft,
            },
            key="v500028-create-v1",
        )
        save(folder / "create.json", {"controlMode": "server", "draft": draft})
        manifest = {
            "task": "V500-028",
            "projectId": pid,
            "experiment": created,
            "sourcePins": pins(),
            "expected": 8,
            "concurrency": 8,
            "cases": cases,
            "dataset": dataset,
            "nativeHumanReview": "left unscored; agent observations are separate, never submitted as human review",
            "interpretation": "two identical configuration arms implement two samples per scenario; no treatment effect or general recall claim",
        }
        save(folder / "manifest.json", manifest)
        print("Prepared8 delivery probes; no Start command or model dispatch")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--api", required=True)
    p.add_argument("--token-file", type=Path, required=True)
    p.add_argument("--folder", type=Path, required=True)
    a = p.parse_args()
    os.umask(0o077)
    prepare(a.api, a.token_file, a.folder)
