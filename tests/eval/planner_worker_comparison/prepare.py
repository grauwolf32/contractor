"""Write a local authoring package; never resolve credentials, publish or dispatch."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from fixtures import (
    ROOT,
    case_bytes,
    cases,
    development_case,
    digest,
    encoded,
    matrix,
    verify_lock,
)


def authoring(output, formats):
    lock = verify_lock()
    protocol = json.loads((ROOT / "protocol.json").read_bytes())
    if output.exists():
        raise ValueError(
            "Use a new directory; preparation never replaces an existing package"
        )
    output.mkdir(parents=True)
    resources = {}

    def document(path, value):
        frozen = formats.freeze_record(value)
        resources[path] = frozen.raw
        return {"resource": path, "sha256": frozen.sha256}

    case_refs, private = [], {}
    for identity, fixture in cases().items():
        path = "inputs/" + identity + ".json"
        raw = case_bytes(fixture["case"])
        resources[path] = raw
        private[identity] = fixture["truth"]
        case_refs.append(
            document(
                "cases/" + identity + ".json",
                {
                    "schema_version": "playground.case/v2",
                    "id": identity,
                    "task": {
                        "kind": "context-analysis",
                        "objective": "Complete the full source-declared analysis and publish its required JSON report.",
                        "parameters": {},
                    },
                    "inputs": {
                        "source": {
                            "resource": path,
                            "sha256": digest(raw),
                            "size_bytes": len(raw),
                            "media_type": "application/json",
                        }
                    },
                    "requires": ["output.report@1"],
                    "outputs": {
                        "report": {
                            "required": True,
                            "media_types": ["application/json"],
                        }
                    },
                    "evaluation": {"ground_truth": {}, "assertions": {}},
                    "provenance": {"sources": []},
                },
            )
        )
    scorer_pin = digest(encoded(lock))
    suite = document(
        "suite.json",
        {
            "schema_version": "playground.suite/v2",
            "id": "planner-worker",
            "cases": case_refs,
            "scoring": {
                "decision": "all_required_pass",
                "checks": [
                    {
                        "id": "artifact-quality",
                        "scorer": protocol["scorerId"],
                        "implementation_sha256": scorer_pin,
                        "parameters": {},
                        "ground_truth_role": None,
                        "required": True,
                    }
                ],
            },
            "provenance": {"sources": []},
        },
    )
    variants = []
    for arm in protocol["arms"]:
        binding = document(
            "bindings/" + arm + ".json",
            {
                "schema_version": "playground.binding/v1",
                "id": arm,
                "provider": "contractor@1",
                "connection": "existing-demo",
                "capabilities": ["output.report@1"],
                "settings": {
                    "mode": "workflow",
                    "workflow": "planner-worker-eval-"
                    + arm
                    + "@"
                    + protocol["studyConfigVersion"],
                    "runtime_labels": [protocol["debugRuntimeLabel"]],
                },
                "input_mapping": {
                    "source": {
                        "slot": "source",
                        "namespace": "inputs",
                        "media_type": "application/json",
                    }
                },
                "output_mapping": {"report": {"kind": "run_output", "name": "result"}},
                "normalizers": [],
            },
        )
        variants.append({"id": arm, "binding": binding})
    experiment = document(
        "experiment.json",
        {
            "schema_version": "playground.experiment/v1",
            "id": protocol["id"],
            "suites": [suite],
            "variants": variants,
            "repetitions": 5,
            "order": {"kind": "seeded_shuffle", "seed": protocol["seed"]},
            "budgets": {
                "max_members": 40,
                "max_in_flight": protocol["concurrency"],
                "wall_ms": protocol["wallMs"],
                "max_observed_total_tokens": None,
            },
            "comparison": {
                "baseline": protocol["arms"][0],
                "candidate": protocol["arms"][1],
                "required_equal": ["source", "tasks", "scorers"],
                "allowed_differences": ["workflow", "instructions", "skill_refs"],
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
                    "max_total_tokens_ratio": 1.0,
                }
            },
        },
    )
    for name, raw in resources.items():
        path = output / "public" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    expected = matrix(protocol)
    for member in expected:
        member["portableMemberId"] = formats.member_id(
            protocol["id"],
            "planner-worker",
            member["caseId"],
            member["sample"],
            member["variantId"],
        )
    (output / "private").mkdir()
    (output / "private/expectations.json").write_bytes(encoded(private))
    dev = development_case()
    (output / "development").mkdir()
    (output / "development/source.json").write_bytes(case_bytes(dev["case"]))
    (output / "private/development-expectation.json").write_bytes(encoded(dev["truth"]))
    manifest = {
        "schemaVersion": "planner-worker-preparation/v2",
        "expected": len(expected),
        "sourceLockSha256": digest(encoded(lock)),
        "scorerSha256": scorer_pin,
        "experimentResource": experiment,
        "members": expected,
        "resourceDigests": {
            name: digest(raw) for name, raw in sorted(resources.items())
        },
        "modelCalls": 0,
        "publishedIdentities": 0,
        "nativeExperimentRegistered": False,
        "eligibility": "not_yet_observed",
        "executablePlan": False,
        "privateFilesAreNotProviderResources": True,
        "next": "After prior study completion and development proof, resolve actual pins with the existing Playground planner and register new external Managed Eval",
    }
    (output / "prepared.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument(
        "--playground-src",
        type=Path,
        default=Path.home() / "src/security-playground/evals/src",
    )
    args = parser.parse_args()
    verify_lock()
    if args.verify:
        print("Preparation closure verified;40expected;zero API or model calls")
        return
    if args.output is None:
        parser.error("Supply --output or --verify")
    sys.path.insert(0, str(args.playground_src))
    from playground_evals import formats

    manifest = authoring(args.output, formats)
    print(
        json.dumps(
            {
                "expected": manifest["expected"],
                "executablePlan": False,
                "nativeExperimentRegistered": False,
                "modelCalls": 0,
            }
        )
    )


if __name__ == "__main__":
    main()
