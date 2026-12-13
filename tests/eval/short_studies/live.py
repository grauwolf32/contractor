"Thin study caller over existing bounded native source-review owners."

from __future__ import annotations

import argparse
import json
import os
import sys
from decimal import Decimal
from pathlib import Path

import fixtures as r
import scoring

sys.path.insert(0, str(r.ROOT.parent / "graph_annotation_consumption"))
import study_live as shared
import study_prepare

h, save = shared.h, shared.save


def verify(client, manifest):
    study = manifest["shortStudy"]
    return shared.verify(
        client,
        manifest,
        implementation_digest=r.implementation_digest,
        expected=r.COUNTS[study],
        schema_version="short-evidence-study/v1",
        quality_file=Path(scoring.__file__),
    )


def check_current(client, manifest):
    if (Path(manifest["traceDirectory"]) / "collector-gap").exists():
        raise ValueError("trace collector gap; stop new paid admission")
    shared.check_current(client, manifest)
    known = Decimal(0)
    root = Path(manifest["campaignRoot"])
    for path in root.glob("study-*/members/*.json"):
        cost = json.loads(path.read_text())["cost"]
        if cost["pending"] or cost["coverage"] != "complete":
            raise ValueError("known campaign cost incomplete; stop new admission")
        known += Decimal(cost["amount"])
    if known >= Decimal("8"):
        raise ValueError("campaign known model cost ceiling reached")


def prepare(args):
    study = args.study
    args.study = "i1"
    args.producers = Path(".")
    domain = study == 5
    selectors = (
        {"control": "validation-pilot-none@1", "candidate": "validation-pilot-repair@1"}
        if domain
        else {"control": "eval-i1-graph@2", "candidate": "eval-i1-graph@2"}
    )
    study_prepare.prepare(
        args,
        materialize=lambda *_: r.cases(study),
        implementation_digest=r.implementation_digest,
        selectors_override=selectors,
        expected=r.COUNTS[study],
        repetitions_override=2 if domain else 1,
        seed_override=527000 + study,
        project_name="Short evidence study " + str(study),
        scorer_name="short-evidence-study-" + str(study) + "@1",
        allowed_differences=["workflow", "instructions", "skill_refs"] if domain else [],
        rubric=r.RUBRIC,
        verify_manifest=lambda client, manifest: shared.verify(
            client,
            manifest,
            implementation_digest=r.implementation_digest,
            expected=r.COUNTS[study],
            schema_version="short-evidence-study/v1",
            quality_file=Path(scoring.__file__),
        ),
        schema_version="short-evidence-study/v1",
        quality_file=Path(scoring.__file__),
        parameter_mapping={"objective": "objective"} if domain else None,
    )
    path = args.folder / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest.update(shortStudy=study, campaignRoot=str(args.folder.parent))
    save(path, manifest)


def collect_domain(client, member, row, manifest, folder):
    from contractor_runtime.toolsets.openapi.tools import _parse_document, _validate_document

    sys.path.insert(0, str(r.ROOT.parent / "context_compaction"))
    import validation_pilot as validation

    rid = row["execution"]["ref"]["id"]
    run = client.request("GET", "/v1/runs/" + rid)
    if not run["deletable"]:
        return None
    cost = client.request("GET", "/v1/runs/" + rid + "/llm-cost")
    if cost["pending"]:
        return None
    case = manifest["cases"][member["caseId"]]
    for role, expected in case["inputs"].items():
        if (
            shared.read_artifact(client, rid, run["inputs"][role])
            != Path(expected["path"]).read_bytes()
        ):
            raise ValueError("actual source/report input drift")
    truths = json.loads((folder / "private-truth.json").read_text())
    truth = truths[member["caseId"]]
    evidence, raw, checks = (
        [],
        None,
        {"syntax": False, "domain": False, "inventory": False, "provenance": False},
    )
    for name, ref in run["outputs"].items():
        payload = shared.read_artifact(client, rid, ref)
        save_path = folder / "artifacts" / member["memberId"] / (name + ".txt")
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_bytes(payload)
        evidence.append(
            {
                "id": name,
                "artifact": {
                    "scope": "run",
                    "scopeId": rid,
                    **ref,
                    "sha256": r.digest(payload),
                    "mediaType": "application/yaml" if name == "openapi" else "text/markdown",
                    "sizeBytes": len(payload),
                },
            }
        )
        if name == "openapi":
            raw = payload
    if raw is not None:
        try:
            doc = _parse_document(raw)
            checks["syntax"] = True
            _validate_document(doc, require_provenance=True)
            checks["domain"] = h.valid_openapi(doc)
            actual = {
                (method, path)
                for path, item in doc["paths"].items()
                for method in item
                if method in validation.HTTP_METHODS
            }
            checks["inventory"] = actual == {tuple(v) for v in truth["operations"]}
            checks["provenance"] = all(
                set(v["x-path-files"]) <= set(truth["sourcePaths"]) for v in doc["paths"].values()
            )
        except ValueError:
            pass
    gap, spans = None, []
    try:
        spans = validation.trace_spans(
            Path(manifest["traceDirectory"]),
            rid,
            {a["stageExecutionId"] for a in run["attempts"]},
            max_bytes=128 * 1024 * 1024,
        )
    except ValueError as error:
        # An observability gap must not discard an already-paid domain outcome.
        gap = str(error)
    debug = {
        "status": "observed" if spans else "unavailable",
        "uniqueSpans": len(spans),
        "gap": gap,
        "completeSDKCapture": False,
    }
    observed_validation = validation.validation_records(spans)
    publication = run["state"] == "succeeded" and raw is not None
    source = client.request("GET", "/v1/eval-experiments/" + member["experimentId"])["setup"][
        "source"
    ]
    result = {
        "schemaVersion": "contractor.eval-result-input/v1",
        "planSha256": member["planSha256"],
        "memberId": member["memberId"],
        "source": source,
        "execution": row["execution"],
        "usage": row["usage"],
        "outputs": {},
        "evidence": evidence,
        "collection": {
            "status": "complete" if publication else "unavailable",
            "gaps": [] if publication else ["required_successful_openapi_missing"],
        },
        "previousResultSha256": None,
    }
    save(folder / "result-intents" / (member["memberId"] + ".json"), result)
    receipt = h.keyed_post(
        client,
        shared.member_path(member) + "/results",
        result,
        key=manifest["campaign"] + "-result-" + member["memberId"],
    )
    return {
        "member": member,
        "nativeRow": row,
        "run": run,
        "publication": publication,
        "checks": checks,
        "cost": cost,
        "debug": debug,
        "validation": observed_validation,
        "evidence": evidence,
        "result": result,
        "resultReceipt": receipt,
        "sourceVerified": True,
    }


def run(client, manifest, folder):
    with (
        h.openapi_validator()
        if manifest["shortStudy"] == 5
        else __import__("contextlib").nullcontext()
    ):
        shared.owner.run(
            client,
            manifest,
            folder,
            verify_members=verify,
            collect_record=collect_domain if manifest["shortStudy"] == 5 else shared.collect,
            check_environment=check_current,
        )


def publish(client, manifest, folder):
    truths = json.loads((folder / "private-truth.json").read_text())
    labels = json.loads((folder / "reviews-frozen.json").read_text())
    for member in verify(client, manifest):
        mid = member["memberId"]
        record = json.loads((folder / "members" / (mid + ".json")).read_text())
        path = folder / "reviews" / (mid + ".json")
        if r.digest(path.read_bytes()) != labels["reviews"][mid]:
            raise ValueError("frozen attributed review drift")
        review = json.loads(path.read_text())
        report_path = folder / "artifacts" / mid / "report.md"
        report = report_path.read_bytes() if report_path.exists() else None
        result = (
            {
                "status": "pass"
                if record["publication"] and all(record["checks"].values())
                else "fail",
                **record["checks"],
            }
            if manifest["shortStudy"] == 5
            else scoring.assess(record, review, truths[member["caseId"]], report)
        )
        pin = client.request("GET", "/v1/eval-experiments/" + member["experimentId"])["setup"][
            "checks"
        ][0]
        if pin["implementationSha256"] != r.implementation_digest():
            raise ValueError("assessment pin drift")
        assessment = {
            "schemaVersion": "contractor.eval-assessment-input/v1",
            "resultSha256": record["resultReceipt"]["recordSha256"],
            "source": {
                "kind": "external",
                "producerId": "short-study-attributed-review",
                "recordSha256": r.digest(r.encoded(review)),
            },
            "checks": [
                {
                    "id": pin["id"],
                    "evaluator": pin["evaluator"],
                    "implementationSha256": pin["implementationSha256"],
                    "status": result["status"],
                    "reason": (
                        "Attributed agent source judgment; presentation separate; same auth"
                        "or/reviewer, partial outcome/cost masking, not independent human o"
                        "r exploit verification"
                    ),
                    "evidenceRefs": [x["id"] for x in record["evidence"]],
                }
            ],
            "previousAssessmentSha256": None,
        }
        receipt = h.keyed_post(
            client,
            shared.member_path(member) + "/assessments",
            assessment,
            key=manifest["campaign"] + "-assess-" + mid,
        )
        h.select_records(
            client, member, record["resultReceipt"]["recordSha256"], receipt["recordSha256"]
        )
        save(
            folder / "selections" / (mid + ".json"),
            {"summary": result, "assessment": receipt, "result": record["resultReceipt"]},
        )
    h.finalize_experiment(
        client,
        {"id": manifest["experiment"]["id"], "planSha256": manifest["experiment"]["planSHA256"]},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["prepare", "run", "publish"], required=True)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--study", type=int, choices=[1, 2, 3, 4, 5])
    p.add_argument("--api", default="http://127.0.0.1:8080")
    p.add_argument("--campaign")
    p.add_argument("--debug-label", default="planner-worker-stress-debug")
    for key in ["folder", "token-file", "playground", "demo", "trace-directory"]:
        p.add_argument("--" + key, type=Path)
    args = p.parse_args()
    os.umask(0o077)
    if args.phase == "prepare":
        prepare(args)
    else:
        manifest = json.loads(args.manifest.read_text())
        client = h.Client(manifest["api"], Path(manifest["tokenFile"]).read_text().strip())
        {"run": run, "publish": publish}[args.phase](client, manifest, args.manifest.parent)
