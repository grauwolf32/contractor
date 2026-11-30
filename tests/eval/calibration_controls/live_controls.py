"A/A caller using the shared bounded native dispatch and publication owners."

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import corpus
import scoring
import study_live as shared
from study_live import check_current, h, member_path, owner, read_artifact, save


def verify(client, manifest):
    rows = shared.verify(
        client,
        manifest,
        implementation_digest=corpus.implementation_digest,
        expected=96,
        receipts_file="patch-receipts.json",
        receipts_key="patchReceiptsSHA256",
        schema_version="source-calibration-live/v1",
        quality_file=Path(scoring.__file__),
    )
    setup = client.request("GET", "/v1/eval-experiments/" + manifest["experiment"]["id"])["setup"]
    a, b = setup["variants"]
    if {k: v for k, v in a.items() if k != "id"} != {k: v for k, v in b.items() if k != "id"}:
        raise ValueError("A/A variants not identical")
    if a["selector"] != "eval-i1-graph@2" or setup["comparison"]["allowedDifferences"] != []:
        raise ValueError("unmodified Workflow/no intended contrast required")
    return rows


def collect(client, member, row, manifest, folder):
    run = client.request("GET", "/v1/runs/" + row["execution"]["ref"]["id"])
    if not run["deletable"]:
        return None
    save(folder / "raw-runs" / (member["memberId"] + ".json"), run)
    case = manifest["cases"][member["caseId"]]
    if (
        len(run["attempts"]) > 1
        or run["parameters"] != case["parameters"]
        or set(run["inputs"]) != {"source"}
    ):
        raise ValueError("actual invocation mapping/attempt drift")
    source = read_artifact(client, run["runId"], run["inputs"]["source"])
    if source != Path(case["inputs"]["source"]["path"]).read_bytes():
        raise ValueError("actual admitted source drift")
    evidence = []
    parsed = None
    error = None
    ref = run["outputs"].get("report")
    if ref:
        raw = read_artifact(client, run["runId"], ref)
        path = folder / "artifacts" / member["memberId"] / "report.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        evidence = [
            {
                "id": "report",
                "artifact": {
                    "scope": "run",
                    "scopeId": run["runId"],
                    **ref,
                    "sha256": corpus.digest(raw),
                    "mediaType": "text/markdown",
                    "sizeBytes": len(raw),
                },
            }
        ]
        try:
            parsed = scoring.parse_report(raw, source)
        except (ValueError, UnicodeError) as exc:
            error = type(exc).__name__ + ": " + str(exc)
    publication = run["state"] == "succeeded" and ref is not None
    cost = client.request("GET", "/v1/runs/" + run["runId"] + "/llm-cost")
    if cost["pending"]:
        return None
    try:
        spans = owner.traces.trace_spans(
            Path(manifest["traceDirectory"]),
            run["runId"],
            {a["stageExecutionId"] for a in run["attempts"]},
        )
        debug = {
            "status": "observed",
            "uniqueSpans": len(spans),
            "workerToolSpans": sum(x["name"] == "contractor.worker.tool" for x in spans),
            "completeSDKCapture": False,
        }
    except ValueError:
        debug = {
            "status": "unavailable",
            "uniqueSpans": None,
            "workerToolSpans": None,
            "completeSDKCapture": False,
        }
    setup = client.request("GET", "/v1/eval-experiments/" + member["experimentId"])["setup"]
    result = {
        "schemaVersion": "contractor.eval-result-input/v1",
        "planSha256": member["planSha256"],
        "memberId": member["memberId"],
        "source": setup["source"],
        "execution": row["execution"],
        "usage": row["usage"],
        "outputs": {},
        "evidence": evidence,
        "collection": {
            "status": "complete" if publication else "unavailable",
            "gaps": [] if publication else ["required_successful_report_missing"],
        },
        "previousResultSha256": None,
    }
    intent = folder / "result-intents" / (member["memberId"] + ".json")
    if intent.exists() and json.loads(intent.read_text()) != result:
        raise ValueError("result intent drift")
    save(intent, result)
    receipt = h.keyed_post(
        client,
        member_path(member) + "/results",
        result,
        key="v512-result-" + member["memberId"],
    )
    return {
        "member": member,
        "nativeRow": row,
        "run": run,
        "publication": publication,
        "parsed": parsed,
        "formatError": error,
        "cost": cost,
        "debug": debug,
        "evidence": evidence,
        "result": result,
        "resultReceipt": receipt,
    }


def run(client, manifest, folder):
    owner.run(
        client,
        manifest,
        folder,
        verify_members=verify,
        collect_record=collect,
        check_environment=check_current,
    )
    h.finalize_experiment(
        client,
        {
            "id": manifest["experiment"]["id"],
            "planSha256": manifest["experiment"]["planSHA256"],
        },
    )


def publish(client, manifest, folder):
    frozen = json.loads((folder / "reviews-frozen.json").read_text())
    truths = json.loads((folder / "private-truth.json").read_text())
    for member in verify(client, manifest):
        mid = member["memberId"]
        path = folder / "reviews" / (mid + ".json")
        raw = path.read_bytes()
        if corpus.digest(raw) != frozen["reviews"][mid]:
            raise ValueError("frozen review changed")
        record = json.loads((folder / "members" / (mid + ".json")).read_text())
        review = json.loads(raw)
        result = scoring.assess(record, review, truths[member["caseId"]])
        current = client.request("GET", "/v1/eval-experiments/" + member["experimentId"])
        pin = current["setup"]["checks"][0]
        if pin["implementationSha256"] != corpus.implementation_digest():
            raise ValueError("external evaluator pin drift")
        assessment = {
            "schemaVersion": "contractor.eval-assessment-input/v1",
            "resultSha256": record["resultReceipt"]["recordSha256"],
            "source": {
                "kind": "external",
                "producerId": "targeted-source-agent-review",
                "recordSha256": corpus.digest(corpus.encoded(review)),
            },
            "checks": [
                {
                    "id": pin["id"],
                    "evaluator": pin["evaluator"],
                    "implementationSha256": pin["implementationSha256"],
                    "status": "incomplete"
                    if result["status"] == "unavailable"
                    else result["status"],
                    "reason": (
                        "Target-specific source adjudication;presentation separate;partial ma"
                        "sking;same curator,not independent human or exploit validation"
                    ),
                    "evidenceRefs": [e["id"] for e in record["evidence"]],
                }
            ],
            "previousAssessmentSha256": None,
        }
        intent = folder / "assessment-intents" / (mid + ".json")
        if intent.exists() and json.loads(intent.read_text()) != assessment:
            raise ValueError("assessment intent drift")
        save(intent, assessment)
        receipt = h.keyed_post(
            client,
            member_path(member) + "/assessments",
            assessment,
            key="v512-assess-" + mid,
        )
        h.select_records(
            client,
            member,
            record["resultReceipt"]["recordSha256"],
            receipt["recordSha256"],
        )
        save(
            folder / "selections" / (mid + ".json"),
            {
                "summary": result,
                "assessment": receipt,
                "result": record["resultReceipt"],
            },
        )
    h.finalize_experiment(
        client,
        {
            "id": manifest["experiment"]["id"],
            "planSha256": manifest["experiment"]["planSHA256"],
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--phase", choices=["verify", "run", "publish"], default="verify")
    args = parser.parse_args()
    os.umask(0o077)
    m = json.loads(args.manifest.read_text())
    c = h.Client(m["api"], Path(m["tokenFile"]).read_text().strip())
    folder = args.manifest.parent
    if args.phase == "run":
        run(c, m, folder)
    elif args.phase == "publish":
        publish(c, m, folder)
    else:
        print("Verified", len(verify(c, m)), "native members;zero new submissions")
