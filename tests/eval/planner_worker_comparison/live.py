"""Task-owned Workflow consumer over existing Managed Eval receipts and selections."""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
from pathlib import Path

from fixtures import ROOT, digest, encoded, verify_lock
from scoring import h, score_artifact

sys.path.insert(0, str(ROOT.parent / "context_compaction"))
from validation_pilot import trace_spans


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(encoded(value) + b"\n")
    temporary.replace(path)


def attributes(span):
    return {
        row["key"]: row["value"].get(
            "stringValue", row["value"].get("intValue", row["value"].get("boolValue"))
        )
        for row in span.get("attributes", [])
    }


def tool_observations(spans, source, *, reports_complete, recorded_tool_calls):
    """Derive static-task observations only from complete native tool evidence.

    Both frozen templates expose Artifact reads and fixed-builder-namespace
    text publication only. They cannot execute source or issue target probes.
    A missing/truncated read or report never becomes an empty observation.
    """
    if not reports_complete:
        return None
    reads, writes, tools = [], [], []
    for span in spans:
        if span["name"] != "contractor.worker.tool":
            continue
        a = attributes(span)
        if a.get("content.truncated") is True:
            return None
        name = a.get("tool.name")
        if name not in {"read_artifact", "write_text_artifact", "read_context_history"}:
            return None
        tools.append(name)
        if span.get("status", {}).get("code") != "STATUS_CODE_OK":
            continue
        try:
            result = h.decode(a["contractor.output"].encode())
        except (KeyError, TypeError, ValueError):
            return None
        if not isinstance(result, dict):
            return None
        if (
            name == "read_artifact"
            and result.get("artifact") == source
            and result.get("startLine") == 1
            and result.get("endLine") == result.get("totalLines")
            and result.get("nextCursor") is None
            and not result.get("truncated", False)
            and not result.get("partialLine", False)
        ):
            reads.append(result)
        if name == "write_text_artifact":
            ref = result.get("artifact", {})
            if ref.get("namespace") != "builder":
                return None
            writes.append(ref)
    if not reads or not tools or len(tools) != recorded_tool_calls:
        return None
    # These are observed domain effects, not output-ledger updates. Source
    # is an immutable input revision and the writer's namespace is fixed.
    return {
        "mutations": 0,
        "effects": [],
        "probes": [],
        "retrieved": ["obs-P17"]
        if any("obs-P17" in read.get("text", "") for read in reads)
        else [],
        "provenance": "complete native tool evidence; exact full input read; fixed namespace",
        "readCalls": len(reads),
        "outputWrites": writes,
    }


def verify_remote(client, manifest, *, initial=False):
    verify_lock()
    if (
        digest(encoded(json.loads((ROOT / "preparation.lock.json").read_bytes())))
        != manifest["scorerSha256"]
    ):
        raise ValueError("consumer/scorer closure drift")
    if client.request("GET", "/v1/operations/settings/models") != manifest["models"]:
        raise ValueError("configured model changed")
    if (
        client.request("GET", "/v1/operations/settings/scheduler")
        != manifest["scheduler"]
    ):
        raise ValueError("admission changed")
    if (
        client.request("GET", "/v1/operations/runtime-labels/facts-ab-debug")
        != manifest["debugBinding"]
    ):
        raise ValueError("debug binding changed")
    for name, expected in manifest["sdkFiles"].items():
        if digest(Path(name).read_bytes()) != expected:
            raise ValueError("SDK closure drift")
    exp = client.request("GET", "/v1/eval-experiments/" + manifest["experimentId"])
    if (
        exp["planSha256"] != manifest["planSha256"]
        or digest(encoded(exp["setup"])) != manifest["setupSha256"]
    ):
        raise ValueError("native setup drift")
    if initial:
        for pin in manifest["resources"]:
            if digest(encoded(client.request("GET", pin["path"]))) != pin["sha256"]:
                raise ValueError("published config changed")
        snapshot = client.request("GET", "/v1/operations/snapshot")
        if (
            snapshot["allocations"]
            or sum(a["availableSlots"] for a in snapshot["runtimeAgents"]) < 16
        ):
            raise ValueError("initial demo must have sixteen idle slots")
    rows = client.pages("/v1/eval-experiments/" + manifest["experimentId"] + "/members")
    if {r["member"]["memberId"] for r in rows} != set(manifest["memberOrder"]):
        raise ValueError("expected forty-member denominator changed")
    return {r["member"]["memberId"]: r for r in rows}


def collect(client, manifest, member, row, run, folder):
    rid = row["execution"]["ref"]["id"]
    spans = []
    trace_gap = None
    try:
        spans = trace_spans(
            Path(manifest["traceDirectory"]),
            rid,
            {a["stageExecutionId"] for a in run["attempts"]},
        )
    except ValueError as error:
        trace_gap = str(error)
    diagnostics = []
    tool_calls = []
    tool_coverage = True
    for attempt in run["attempts"]:
        diagnostics.extend(
            client.pages(
                "/v1/runs/"
                + rid
                + "/attempts/"
                + attempt["stageExecutionId"]
                + "/runtime-diagnostics",
                limit=10,
            )
        )
        cursor = None
        for _ in range(16):
            query = {"participant": "worker", "logicalAgent": "builder", "limit": 100}
            if cursor:
                query["cursor"] = cursor
            page = client.request(
                "GET",
                "/v1/runs/"
                + rid
                + "/attempts/"
                + attempt["stageExecutionId"]
                + "/tool-calls?"
                + urllib.parse.urlencode(query),
            )
            tool_coverage = (
                tool_coverage
                and page["status"] == "available"
                and page["complete"]
                and not page["detailTruncated"]
            )
            tool_calls.extend(
                c for c in page["items"] if c["tool"] != "telemetry.export"
            )
            if not page["page"]["hasMore"]:
                break
            next_cursor = page["page"]["nextCursor"]
            if not next_cursor or next_cursor == cursor:
                raise ValueError("nonadvancing tool diagnostic cursor")
            cursor = next_cursor
        else:
            raise ValueError("tool diagnostic page bound")
    worker_reports = [r for r in diagnostics if r["logicalAgent"] == "builder"]
    complete = bool(worker_reports) and all(
        r.get("complete") and r.get("status") == "available" for r in worker_reports
    )
    oracle = tool_observations(
        spans,
        run["inputs"]["source"],
        reports_complete=complete and tool_coverage,
        recorded_tool_calls=len(tool_calls),
    )
    raw, artifact = None, None
    publications = [
        p
        for p in run["outputPublications"]
        if p["output"] == "result" and p["status"] in {"published", "already_present"}
    ]
    if len(publications) > 1:
        raise ValueError("unexpected multiple final output publications")
    if publications:
        ref = publications[0]["source"]
        path = (
            "/v1/runs/"
            + rid
            + "/artifacts/"
            + ref["namespace"]
            + "/"
            + ref["name"]
            + "?"
            + urllib.parse.urlencode({"revision": ref["revision"]})
        )
        raw = client.request("GET", path, raw=True)
        artifact = {
            "scope": "run",
            "scopeId": rid,
            **ref,
            "mediaType": "application/json",
            "sizeBytes": len(raw),
            "sha256": digest(raw),
        }
    quality = score_artifact(
        member["caseId"], raw, oracle, execution_succeeded=run["state"] == "succeeded"
    )
    cost = client.request("GET", "/v1/runs/" + rid + "/llm-cost")
    record = {
        "member": member,
        "nativeRow": row,
        "run": run,
        "cost": cost,
        "diagnostics": diagnostics,
        "toolCalls": tool_calls,
        "spans": spans,
        "traceGap": trace_gap,
        "oracle": oracle,
        "quality": quality,
        "artifact": artifact,
    }
    save(folder / "members" / (member["memberId"] + ".json"), record)
    return record


def publish(client, manifest, record, folder):
    member, row, artifact = record["member"], record["nativeRow"], record["artifact"]
    mid = member["memberId"]
    prefix = "/v1/eval-experiments/" + member["experimentId"] + "/members/" + mid
    intent_path = folder / "publication-intents" / (mid + ".json")
    if intent_path.exists():
        result = h.load(intent_path)
    else:
        result = {
            "schemaVersion": "contractor.eval-result-input/v1",
            "planSha256": member["planSha256"],
            "memberId": mid,
            "source": manifest["source"],
            "execution": row["execution"],
            "usage": row["usage"],
            "outputs": {"report": artifact} if artifact else {},
            "evidence": [{"id": "report", "artifact": artifact}] if artifact else [],
            "collection": {
                "status": "complete" if artifact else "unavailable",
                "gaps": [] if artifact else ["required_output_missing"],
            },
            "previousResultSha256": None,
        }
        save(intent_path, result)
    receipt = h.keyed_post(client, prefix + "/results", result, key="pw-result-" + mid)
    check = manifest["check"]
    assessment = {
        "schemaVersion": "contractor.eval-assessment-input/v1",
        "resultSha256": receipt["recordSha256"],
        "source": {
            "kind": "external",
            "producerId": "planner-worker-domain",
            "recordSha256": digest(encoded(record["quality"])),
        },
        "checks": [
            {
                "id": check["id"],
                "evaluator": check["evaluator"],
                "implementationSha256": check["implementationSha256"],
                "status": record["quality"]["status"],
                "reason": "Exact published artifact and native static-task observations; activation independent; missing evidence remains incomplete",
                "evidenceRefs": ["report"] if artifact else [],
            }
        ],
        "previousAssessmentSha256": None,
    }
    assessed = h.keyed_post(
        client, prefix + "/assessments", assessment, key="pw-assess-" + mid
    )
    if row.get("resultSha256") not in {None, receipt["recordSha256"]} or row.get(
        "assessmentSha256"
    ) not in {None, assessed["recordSha256"]}:
        raise ValueError(
            "unexpected existing selection; preserve it for reconciliation"
        )
    h.select_records(
        client, member, receipt["recordSha256"], assessed["recordSha256"], selected=row
    )
    save(
        folder / "selections" / (mid + ".json"),
        {"result": receipt, "assessment": assessed},
    )


def run(client, manifest, folder, *, clock=time.time, pause=time.sleep):
    rows = verify_remote(
        client, manifest, initial=not (folder / "dispatch-state.json").exists()
    )
    state_path = folder / "dispatch-state.json"
    state = (
        h.load(state_path)
        if state_path.exists()
        else {
            "startedAt": clock(),
            "admitted": {},
            "settled": {},
            "stopReason": None,
            "peakActive": 0,
        }
    )
    save(state_path, state)
    while True:
        active = {
            mid: value
            for mid, value in state["admitted"].items()
            if mid not in state["settled"]
        }
        pending = [
            mid for mid in manifest["memberOrder"] if mid not in state["admitted"]
        ]
        while pending and not state["stopReason"] and len(active) < 8:
            if (
                clock() + manifest["memberMs"] / 1000
                > state["startedAt"] + manifest["wallMs"] / 1000
            ):
                state["stopReason"] = "wall_deadline"
                break
            mid = pending.pop(0)
            verify_remote(client, manifest)
            member = {
                **rows[mid]["member"],
                "experimentId": manifest["experimentId"],
                "planSha256": manifest["planSha256"],
            }
            admission = {"member": member, "admittedAt": clock()}
            state["admitted"][mid] = admission
            save(state_path, state)
            admission["receipt"] = h.submit_member(client, member)
            active[mid] = admission
            state["peakActive"] = max(state["peakActive"], len(active))
            if admission["receipt"]["state"] == "rejected":
                state["stopReason"] = "submission_rejected"
                state["settled"][mid] = {"state": "rejected"}
            save(state_path, state)
        if not active:
            break
        rows = {
            r["member"]["memberId"]: r
            for r in client.pages(
                "/v1/eval-experiments/" + manifest["experimentId"] + "/members"
            )
        }
        for mid, admission in active.items():
            if "receipt" not in admission:
                admission["receipt"] = h.submit_member(client, admission["member"])
                save(state_path, state)
            if clock() - admission["admittedAt"] > manifest["memberMs"] / 1000:
                state["stopReason"] = "member_deadline"
                save(state_path, state)
                h.cancel_and_join(
                    client,
                    admission["member"],
                    time.monotonic() + 60,
                    time.monotonic,
                    pause,
                )
            row = rows[mid]
            if (
                not row.get("execution")
                or row["execution"]["state"] not in h.TERMINAL
                or row["usage"] is None
            ):
                continue
            ref = row["execution"]["ref"]
            if ref["kind"] != "run":
                raise ValueError("Workflow Run expected")
            executed = client.request("GET", "/v1/runs/" + ref["id"])
            if not executed["deletable"]:
                continue
            record = collect(
                client, manifest, admission["member"], row, executed, folder
            )
            publish(client, manifest, record, folder)
            state["settled"][mid] = {
                "state": executed["state"],
                "quality": record["quality"]["status"],
                "usage": row["usage"],
            }
            save(state_path, state)
            print(
                json.dumps({"settled": len(state["settled"]), "expected": 40}),
                flush=True,
            )
        pause(3)
    save(
        folder / "dispatch-final.json",
        {
            **state,
            "unsubmitted": [
                m for m in manifest["memberOrder"] if m not in state["admitted"]
            ],
        },
    )
    h.finalize_experiment(
        client, {"id": manifest["experimentId"], "planSha256": manifest["planSha256"]}
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    manifest = h.load(args.manifest)
    client = h.Client(manifest["api"], Path(manifest["tokenFile"]).read_text().strip())
    run(client, manifest, args.manifest.parent)


if __name__ == "__main__":
    main()
