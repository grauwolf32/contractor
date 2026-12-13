"""Use the existing bounded native dispatch owner with study-specific evidence."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from urllib.parse import urlencode

import study_recipe as r
import study_scoring as scoring

owner = r.load_trace_driver()
h = owner.h
save = owner.save
member_path = owner.member_path
read_artifact = owner.read_artifact


def check_current(client, manifest):
    owner.check_current(client, manifest)
    if (
        client.request("GET", "/v1/operations/runtime-labels/" + manifest["debugLabel"])
        != manifest["debugLabelSelection"]
    ):
        raise ValueError("selected debug profile drift")
    if str((Path(manifest["demo"]) / "current").resolve()) != manifest["serverRelease"]:
        raise ValueError("demo release changed")
    if str((Path(manifest["demo"]) / "runtime-current").resolve()) != manifest["runtimeRelease"]:
        raise ValueError("Runtime release changed")
    for p, sha in manifest["sdkFiles"].items():
        if r.digest(Path(p).read_bytes()) != sha:
            raise ValueError("SDK source drift")


def verify(
    client,
    manifest,
    *,
    implementation_digest=None,
    expected=24,
    receipts_file="producer-library.json",
    receipts_key="producerLibrarySHA256",
    schema_version="source-graph-annotations-live/v2",
    quality_file=Path(scoring.__file__),
):
    if manifest["schemaVersion"] != schema_version:
        raise ValueError("explicit current campaign schema required;historical plans are read-only")
    if manifest["qualitySHA256"] != r.digest(quality_file.read_bytes()):
        raise ValueError("frozen quality logic drift")
    if manifest["implementationSHA256"] != (implementation_digest or r.implementation_digest)():
        raise ValueError("frozen implementation drift")
    if manifest["expected"] != expected or manifest["concurrency"] != 8:
        raise ValueError("fixed protocol denominator/admission")
    folder = Path(next(iter(manifest["cases"].values()))["programArchive"]).parent.parent
    for name, key in [
        ("private-truth.json", "truthSHA256"),
        (receipts_file, receipts_key),
    ]:
        if r.digest(r.encoded(json.loads((folder / name).read_text()))) != manifest[key]:
            raise ValueError("private evaluation material drift")
    for case in manifest["cases"].values():
        if r.digest(Path(case["programArchive"]).read_bytes()) != case["programSHA256"]:
            raise ValueError("private program source drift")
        for value in case["inputs"].values():
            if r.digest(Path(value["path"]).read_bytes()) != value["sha256"]:
                raise ValueError("frozen visible input drift")
    check_current(client, manifest)
    for pin in manifest["resources"]:
        if r.digest(r.encoded(client.request("GET", pin["path"]))) != pin["sha256"]:
            raise ValueError("immutable config drift")
    e = manifest["experiment"]
    path = "/v1/eval-experiments/" + e["id"]
    current = client.request("GET", path)
    if (
        current["planSha256"] != e["planSHA256"]
        or r.digest(r.encoded(current["setup"])) != e["setupSHA256"]
    ):
        raise ValueError("native plan/setup drift")
    if any(
        v["parameters"] != {"objective": "$task.objective"} for v in current["setup"]["variants"]
    ):
        raise ValueError("native task override")
    pairs = client.pages(path + "/pairs")
    if len(pairs) != expected // 2 or any("pins-unverified" in p["exclusions"] for p in pairs):
        raise ValueError("native source/task pins incomplete")
    members = {x["member"]["memberId"]: x["member"] for x in client.pages(path + "/members")}
    if (
        len(members) != expected
        or set(members) != set(manifest["memberOrder"])
        or any(x["eligibility"] != "eligible" for x in members.values())
    ):
        raise ValueError("native frozen membership drift")
    return [
        {**members[mid], "experimentId": e["id"], "planSha256": e["planSHA256"]}
        for mid in manifest["memberOrder"]
    ]


def capture_debug(client, manifest, run):
    """Keep native delivery counters separate from observed, attributed spans."""
    diagnostics, calls = [], []
    tool_reports_complete = True
    for attempt in run["attempts"]:
        prefix = "/v1/runs/" + run["runId"] + "/attempts/" + attempt["stageExecutionId"]
        page = client.request("GET", prefix + "/runtime-diagnostics?limit=10")
        if page["page"]["hasMore"] or len(page["items"]) > 10:
            raise ValueError("single-Worker runtime diagnostic bound")
        diagnostics.append({"stageExecutionId": attempt["stageExecutionId"], **page})
        cursor = None
        for _ in range(3):
            query = {"participant": "worker", "logicalAgent": "analyst", "limit": 100}
            if cursor:
                query["cursor"] = cursor
            tools = client.request("GET", prefix + "/tool-calls?" + urlencode(query))
            tool_reports_complete = (
                tool_reports_complete
                and tools["status"] == "available"
                and tools.get("complete") is True
                and all(not c["toolTruncated"] for c in tools["items"])
            )
            calls.extend(c for c in tools["items"] if c["tool"] != "telemetry.export")
            if len(calls) > 128:
                raise ValueError("frozen Worker tool-call bound")
            if not tools["page"]["hasMore"]:
                break
            following = tools["page"]["nextCursor"]
            if not following or following == cursor:
                raise ValueError("nonadvancing Worker tool diagnostic cursor")
            cursor = following
        else:
            raise ValueError("Worker tool diagnostic page bound")
    workers = [d for p in diagnostics for d in p["items"] if d["logicalAgent"] == "analyst"]
    adapters = [a for d in workers for a in d["adapters"] if a["ref"] == "otlp-http@1"]
    native_complete = (
        bool(workers)
        and all(p["status"] == "available" for p in diagnostics)
        and all(d["status"] == "available" and d.get("complete") is True for d in workers)
    )
    drops = (
        sum(int(n) for a in adapters for n in a["droppedSpans"].values())
        if len(adapters) == len(workers) and adapters and all("droppedSpans" in a for a in adapters)
        else None
    )
    flush = (
        bool(adapters)
        and len(adapters) == len(workers)
        and all(
            a.get("flushAttempted") is True and a.get("flushSucceeded") is True for a in adapters
        )
    )
    gap, spans = None, []
    try:
        spans = owner.traces.trace_spans(
            Path(manifest["traceDirectory"]),
            run["runId"],
            {a["stageExecutionId"] for a in run["attempts"]},
            max_bytes=128 * 1024 * 1024,
        )
    except ValueError as error:
        gap = str(error)
    observed = Counter(
        owner.traces.attributes(s.get("attributes", [])).get("tool.name")
        for s in spans
        if s["name"] == "contractor.worker.tool"
    )
    recorded = Counter(c["tool"] for c in calls)
    matched = bool(observed) and tool_reports_complete and observed == recorded
    return (
        {
            "status": "observed" if spans else "unavailable",
            "uniqueSpans": len(spans) if spans else None,
            "gap": gap,
            "nativeWorkerReportsComplete": native_complete,
            "nativeFlushSucceeded": flush,
            "nativeDroppedSpans": drops,
            "observedWorkerTools": sum(observed.values()),
            "nativeWorkerTools": len(calls) if tool_reports_complete else None,
            "toolSpanCountsMatch": matched,
            "deliveryVerified": gap is None
            and native_complete
            and flush
            and drops == 0
            and matched,
            "completeSDKCapture": False,
        },
        diagnostics,
        calls,
    )


def collect(client, member, row, manifest, folder, *, report_parser=None):
    run = client.request("GET", "/v1/runs/" + row["execution"]["ref"]["id"])
    if not run["deletable"]:
        return None
    case = manifest["cases"][member["caseId"]]
    save(folder / "raw-runs" / (member["memberId"] + ".json"), run)
    if (
        len(run["attempts"]) > 1
        or run["parameters"] != case["parameters"]
        or set(run["inputs"]) != set(case["inputs"])
    ):
        raise ValueError("actual task/attempt/input mapping drift")
    payloads = {}
    for name, value in case["inputs"].items():
        raw = read_artifact(client, run["runId"], run["inputs"][name])
        expected = Path(value["path"]).read_bytes()
        if raw != expected:
            raise ValueError("actual admitted input differs from frozen source")
        payloads[name] = raw
    evidence = []
    report = None
    parsed = None
    format_error = None
    ref = run["outputs"].get("report")
    if ref:
        report = read_artifact(client, run["runId"], ref)
        destination = folder / "artifacts" / member["memberId"] / "report.md"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(report)
        evidence = [
            {
                "id": "report",
                "artifact": {
                    "scope": "run",
                    "scopeId": run["runId"],
                    **ref,
                    "sha256": r.digest(report),
                    "mediaType": "text/markdown",
                    "sizeBytes": len(report),
                },
            }
        ]
        try:
            parsed = (report_parser or scoring.parse_report)(
                report, manifest["study"], Path(case["programArchive"]).read_bytes()
            )
        except (ValueError, UnicodeError) as error:
            format_error = type(error).__name__ + ": " + str(error)
    publication = run["state"] == "succeeded" and report is not None
    cost = client.request("GET", "/v1/runs/" + run["runId"] + "/llm-cost")
    if cost["pending"]:
        return None
    debug, diagnostics, tool_calls = capture_debug(client, manifest, run)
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
        key=manifest["campaign"] + "-result-" + member["memberId"],
    )
    return {
        "member": member,
        "nativeRow": row,
        "run": run,
        "publication": publication,
        "parsed": parsed,
        "formatError": format_error,
        "cost": cost,
        "debug": debug,
        "runtimeDiagnostics": diagnostics,
        "workerToolCalls": tool_calls,
        "sourceVerified": True,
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


def publish(
    client, manifest, folder, *, verify_members=None, summarize=None, implementation_digest=None
):
    frozen = folder / "reviews-frozen.json"
    if not frozen.exists():
        raise ValueError("freeze attributed reviews before assessments")
    index = json.loads(frozen.read_text())
    for member in (verify_members or verify)(client, manifest):
        mid = member["memberId"]
        path = folder / "reviews" / (mid + ".json")
        raw = path.read_bytes()
        if r.digest(raw) != index["reviews"][mid]:
            raise ValueError("frozen review drift")
        review = json.loads(raw)
        record = json.loads((folder / "members" / (mid + ".json")).read_text())
        truth = json.loads((folder / "private-truth.json").read_text())[member["caseId"]]
        summary = (summarize or scoring.summarize)(record, review, truth, manifest["study"])
        current = client.request("GET", "/v1/eval-experiments/" + member["experimentId"])
        pin = current["setup"]["checks"][0]
        if pin["implementationSha256"] != (implementation_digest or r.implementation_digest)():
            raise ValueError("external evaluator pin drift")
        assessment = {
            "schemaVersion": "contractor.eval-assessment-input/v1",
            "resultSha256": record["resultReceipt"]["recordSha256"],
            "source": {
                "kind": "external",
                "producerId": "source-domain-agent-review",
                "recordSha256": r.digest(r.encoded(review)),
            },
            "checks": [
                {
                    "id": pin["id"],
                    "evaluator": pin["evaluator"],
                    "implementationSha256": pin["implementationSha256"],
                    "status": summary["status"],
                    "reason": (
                        "Attributed source adjudication;partial arm/outcome/cost mask"
                        "ing;not human or exploit verification"
                    ),
                    "evidenceRefs": [x["id"] for x in record["evidence"]],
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
            key=manifest["campaign"] + "-assess-" + mid,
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
                "assessment": receipt,
                "summary": summary,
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
    client = h.Client(m["api"], Path(m["tokenFile"]).read_text().strip())
    folder = args.manifest.parent
    if args.phase == "run":
        run(client, m, folder)
    elif args.phase == "publish":
        publish(client, m, folder)
    else:
        print("Verified", len(verify(client, m)), "native members;no submission")
