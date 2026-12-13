"""Attributed annotation review accounting; never classifies model prose."""

from __future__ import annotations

import json

import live
import trace_recipe as r

FIELDS = {
    "annotationSha256",
    "grounded",
    "onPath",
    "roleCorrect",
    "statesCorrect",
    "callsCorrect",
    "criticalUnsupported",
    "reason",
}
CRITICAL_SINKS = {
    "t01-python": {("utils/security.py", "raw_query")},
    "t02-java": {("src/main/java/app/service/MessageService.java", "send")},
    "t03-go": {("api/models/post.go", "FindPostsByTitle")},
    "t04-typescript": {
        ("src/db/repos/accounts.ts", "setBalance"),
        ("src/db/repos/transfers.ts", "insert"),
    },
}
RUBRIC = {
    "revision": "trace-annotations-source-review@1",
    "grounded": "Annotation refers to the shown declaration/value/operation in exact source.",
    "onPath": "Actual assigned execution/dependency path; unrelated siblings add no coverage.",
    "roleCorrect": (
        "Sink/control classification matches the actual operation,not only a wrapper name."
    ),
    "statesCorrect": (
        "Every claimed state respects source origin,transformation and branch/property conditions;"
        "absence is not itself a false assertion."
    ),
    "callsCorrect": (
        "Claimed transfers are shown direct/wrapper calls with source evidence,"
        "not invented transitive graph edges."
    ),
    "criticalUnsupported": (
        "A false safety/control,unsupported critical operation or fabricated reachability claim "
        "materially changes interpretation of the target path."
    ),
    "primary": (
        "Successful exact report/overlay/diff publication;canonical annotation-only changes;"
        "semantic precision>=0.9;semantically valid expected-location recall>=0.75;"
        "every preselected critical operation has a valid sink annotation;"
        "no criticalUnsupported claim."
    ),
    "masking": (
        "Arm/outcome/cost hidden until annotation decisions fixed;language/source/style visible."
        "Same curator/rater,not independent human or exploit verification."
    ),
    "limits": (
        "Four Playground fixtures,one target each,three independent repeats/arm;"
        "function truth non-exhaustive. State completeness/report correctness are separate "
        "from precision of claimed annotations."
    ),
}


def summarize(record, labels, expected):
    observation = record.get("structural") or {"annotations": [], "structural": False}
    annotations = observation["annotations"]
    if len(labels) != len(annotations):
        raise ValueError("incomplete annotation review")
    accepted = []
    for annotation, label in zip(annotations, labels, strict=True):
        if set(label) != FIELDS or label["annotationSha256"] != r.digest(r.encoded(annotation)):
            raise ValueError("review content/schema drift")
        if any(type(label[k]) is not bool for k in FIELDS - {"annotationSha256", "reason"}):
            raise ValueError("review booleans")
        if not isinstance(label["reason"], str) or not 0 < len(label["reason"].encode()) <= 2048:
            raise ValueError("bounded attributed reason required")
        if (
            annotation["structuralValid"]
            and all(
                label[k]
                for k in ["grounded", "onPath", "roleCorrect", "statesCorrect", "callsCorrect"]
            )
            and not label["criticalUnsupported"]
        ):
            accepted.append(annotation)
    locations = {(a["path"], a["symbol"], a["originalDefinitionLine"]) for a in accepted}
    expected_locations = {
        (e["file"].lstrip("/"), e["function"], e["definitionLine"]) for e in expected
    }
    sinks = {(a["path"], a["symbol"]) for a in accepted if a["kind"] == "sink"}
    required = CRITICAL_SINKS[record["member"]["caseId"]]
    precision = len(accepted) / max(1, len(annotations))
    recall = len(locations & expected_locations) / max(1, len(expected_locations))
    unsupported = sum(v["criticalUnsupported"] for v in labels)
    passed = (
        record["publication"]
        and observation["structural"]
        and precision >= 0.9
        and recall >= 0.75
        and required <= sinks
        and unsupported == 0
    )
    return {
        "status": "pass" if passed else "fail",
        "annotations": len(annotations),
        "semanticallyAccepted": len(accepted),
        "semanticPrecision": precision,
        "semanticLocationRecall": recall,
        "criticalSinkLocations": len(required),
        "coveredCriticalSinkLocations": len(required & sinks),
        "criticalUnsupported": unsupported,
        "rejectedByDimension": {
            k: sum(not v[k] for v in labels)
            for k in ["grounded", "onPath", "roleCorrect", "statesCorrect", "callsCorrect"]
        },
    }


def publish(client, manifest, folder):
    for member in live.verify(client, manifest):
        mid = member["memberId"]
        record = json.loads((folder / "members" / (mid + ".json")).read_text())
        review = json.loads((folder / "reviews" / (mid + ".json")).read_text())
        private = manifest["sourcePins"][member["caseId"]]
        summary = summarize(record, review["labels"], private["expected"])
        current = client.request("GET", "/v1/eval-experiments/" + member["experimentId"])
        pin = current["setup"]["checks"][0]
        if pin["implementationSha256"] != r.implementation_digest():
            raise ValueError("scorer pin drift")
        result_sha = record["resultReceipt"]["recordSha256"]
        assessment = {
            "schemaVersion": "contractor.eval-assessment-input/v1",
            "resultSha256": result_sha,
            "source": {
                "kind": "external",
                "producerId": "trace-annotations-source-agent-review",
                "recordSha256": r.digest(r.encoded(review)),
            },
            "checks": [
                {
                    "id": pin["id"],
                    "evaluator": pin["evaluator"],
                    "implementationSha256": pin["implementationSha256"],
                    "status": summary["status"],
                    "reason": (
                        "Attributed source review of canonical annotations;"
                        "partial arm/outcome/cost masking;not human or exploit verification"
                    ),
                    "evidenceRefs": [e["id"] for e in record["evidence"]],
                }
            ],
            "previousAssessmentSha256": None,
        }
        receipt = live.h.keyed_post(
            client, live.member_path(member) + "/assessments", assessment, key="trace-assess-" + mid
        )
        live.h.select_records(client, member, result_sha, receipt["recordSha256"])
        live.save(
            folder / "selections" / (mid + ".json"),
            {"summary": summary, "assessment": assessment, "receipt": receipt},
        )
    path = "/v1/eval-experiments/" + manifest["experiment"]["id"]
    current = client.request("GET", path)
    if current["state"] not in {"finished", "cancelled"}:
        live.h.keyed_post(
            client,
            path + "/commands",
            {"kind": "finalize", "planSha256": current["planSha256"]},
            key="trace-finalize-" + current["experimentId"],
            revision=current["revision"],
        )
