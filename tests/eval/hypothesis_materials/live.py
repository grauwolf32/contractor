"""Bounded external consumer of ordinary Audit members; no model or target client.

Native submission receipts, cumulative usage, immutable result/assessment records
and comparison remain authoritative. Local files retain observations and agent
review, including failed attempts. Credentials are read only from a private file.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path
from urllib.parse import quote, urlencode

import recipe as r

sys.path.insert(0, str(r.ROOT.parent / "context_compaction"))
import harness as h
import validation_pilot as trace_owner
from contractor_runtime.contracts.audit_documents import decode_audit_document

TERMINAL = {"succeeded", "failed", "cancelled"}


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False).encode()
        + b"\n"
    )
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(raw)
    temporary.replace(path)


def read_artifact(client, run_id, ref):
    path = "/v1/runs/" + quote(run_id, safe="") + "/artifacts/"
    path += "/".join(quote(ref[k], safe="") for k in ["namespace", "name"])
    return client.request(
        "GET", path + "?" + urlencode({"revision": ref["revision"]}), raw=True
    )


def selected_input_checks(run, contents, expected):
    """Check actual frozen input bytes and trusted handles, not trace absence."""
    if set(run["inputs"]) != {"material", "context", "analysis"}:
        raise ValueError("unexpected readable input")
    if contents["material"] != expected:
        raise ValueError("selected material drift")
    context = decode_audit_document(
        contents["analysis"], schema="contractor.audit.proposal-context.v1"
    )
    task = decode_audit_document(
        contents["context"], schema="contractor.audit.context.v1"
    )
    materials = list(context["materials"].values())
    originals = list(context["input_sources"].values())
    if len(materials) != 1 or len(originals) != 1 or len(task["items"]) != 1:
        raise ValueError("unexpected material authority")
    material = materials[0]
    if (
        material["ref"] != run["inputs"]["material"]
        or material["digest"] != r.digest(expected)
        or material["scope_id"] != run["runId"]
        or originals[0]["digest"] != material["digest"]
        or task["items"][0]["evidence"] != materials
        or context.get("observations", [])
    ):
        raise ValueError("material handle/observation drift")
    return {
        "selectedInputSHA256": r.digest(expected),
        "readableSlots": sorted(run["inputs"]),
        "materialHandles": sorted(context["materials"]),
        "materialCount": 1,
        "priorObservations": 0,
        "verified": True,
    }


def proposal_projection(document):
    return {k: document[k] for k in ["statement", "scope", "grounds"]}


def publication_matches(proposed, accepted, run_id):
    if len(proposed) != len(accepted):
        return False
    expected = sorted(r.encoded(proposal_projection(p)) for p in proposed.values())
    actual = sorted(r.encoded(proposal_projection(p["document"])) for p in accepted)
    return expected == actual and all(
        p["document"]["origin"].get("run_id") == run_id for p in accepted
    )


def bounded_traces(directory, run):
    try:
        spans = trace_owner.trace_spans(
            Path(directory),
            run["runId"],
            {a["stageExecutionId"] for a in run["attempts"]},
        )
    except ValueError:
        return {"status": "unavailable", "gap": "bounded_trace_delivery_unavailable"}
    names = {}
    for span in spans:
        names[span["name"]] = names.get(span["name"], 0) + 1
    return {
        "status": "observed",
        "uniqueSpans": len(spans),
        "names": names,
        "rawRetained": True,
        "scope": "collector delivery, not complete SDK input capture",
    }


def observe_audit(client, aid):
    audit = client.request("GET", "/v1/audits/" + aid)
    tasks = client.pages("/v1/audits/" + aid + "/tasks")
    if len(tasks) > 1:
        raise ValueError("generation-only task cardinality")
    runs = []
    for task in tasks:
        attempts = client.pages(
            "/v1/audits/" + aid + "/tasks/" + task["document"]["task_id"] + "/attempts"
        )
        if len(attempts) > 1:
            raise ValueError("generation-only attempt cardinality")
        for attempt in attempts:
            if attempt.get("run_id"):
                runs.append(client.request("GET", "/v1/runs/" + attempt["run_id"]))
    return audit, tasks, runs


def collect_audit(client, aid, expected, trace_directory):
    audit, tasks, runs = observe_audit(client, aid)
    if (
        audit["state"] not in {"completed", "failed", "cancelled"}
        or audit["holdState"] != "released"
    ):
        return None
    if any(not run["deletable"] for run in runs):
        return None
    accepted = client.pages("/v1/audits/" + aid + "/hypotheses")
    if len(accepted) > 8:
        raise ValueError("hypothesis cardinality")
    record = {
        "auditId": aid,
        "auditState": audit["state"],
        "auditReleased": True,
        "accepted": accepted,
        "runs": [],
        "structural": False,
        "proposals": [],
        "evidence": [],
        "skillPins": audit["baseline"]["skills"],
    }
    for run in runs:
        rid = run["runId"]
        contents = {
            slot: read_artifact(client, rid, ref) for slot, ref in run["inputs"].items()
        }
        isolation = selected_input_checks(run, contents, expected)
        cost = client.request("GET", "/v1/runs/" + rid + "/llm-cost")
        item = {
            "run": run,
            "isolation": isolation,
            "cost": cost,
            "debug": bounded_traces(trace_directory, run),
        }
        ref = run["outputs"].get("proposals")
        if ref:
            raw = read_artifact(client, rid, ref)
            output = decode_audit_document(raw, schema="contractor.audit.proposals.v1")
            if len(output["hypotheses"]) > 8 or output["work"]:
                raise ValueError("generation-only output drift")
            item["proposalDocument"] = output
            record["proposals"] = [
                dict(name=name, **value)
                for name, value in sorted(output["hypotheses"].items())
            ]
            artifact = {
                "scope": "run",
                "scopeId": rid,
                **ref,
                "sha256": r.digest(raw),
                "mediaType": "application/json",
                "sizeBytes": len(raw),
            }
            record["evidence"].append({"id": "proposals", "artifact": artifact})
            record["structural"] = (
                run["state"] == "succeeded"
                and not audit["collectionPending"]
                and publication_matches(output["hypotheses"], accepted, rid)
            )
        record["runs"].append(item)
    record["taskStates"] = [t["state"] for t in tasks]
    return record


def verify_remote(client, manifest):
    if manifest["implementationSha256"] != r.implementation_digest():
        raise ValueError("consumer/scorer closure drift")
    if manifest["sourcePins"] != r.source_pins():
        raise ValueError("visible corpus drift")
    for path, digest in manifest["sdkFiles"].items():
        if r.digest(Path(path).read_bytes()) != digest:
            raise ValueError("Playground SDK/schema closure drift")
    if manifest["concurrency"] != 8 or manifest["expected"] != 60:
        raise ValueError("frozen admission/denominator drift")
    for pin in manifest["resources"]:
        if r.digest(r.encoded(client.request("GET", pin["path"]))) != pin["sha256"]:
            raise ValueError("published resource drift")
    if (
        client.request("GET", "/v1/operations/settings/models")
        != manifest["modelSelection"]
    ):
        raise ValueError("model selection drift")
    expected = []
    for exp in manifest["experiments"]:
        path = "/v1/eval-experiments/" + exp["id"]
        current = client.request("GET", path)
        if (
            current["planSha256"] != exp["planSha256"]
            or current["controlMode"] != "external"
            or r.digest(r.encoded(current["setup"])) != exp["setupSha256"]
        ):
            raise ValueError("native setup drift")
        pairs = client.pages(path + "/pairs")
        if len(pairs) != 5 or any("pins-unverified" in p["exclusions"] for p in pairs):
            raise ValueError("native paired pins unverified")
        rows = client.pages(path + "/members")
        members = {row["member"]["memberId"]: row["member"] for row in rows}
        if len(members) != 10 or set(members) != set(exp["memberOrder"]):
            raise ValueError("native member denominator drift")
        for mid in exp["memberOrder"]:
            row = members[mid]
            if (
                row["eligibility"] != "eligible"
                or row["variantId"] not in exp["variants"]
            ):
                raise ValueError("native execution binding drift")
            expected.append(
                {**row, "experimentId": exp["id"], "planSha256": exp["planSha256"]}
            )
    if len(expected) != 60 or len({m["memberId"] for m in expected}) != 60:
        raise ValueError("unique member denominator")
    order = manifest["globalMemberOrder"]
    by_id = {m["memberId"]: m for m in expected}
    if len(order) != 60 or set(order) != set(by_id):
        raise ValueError("frozen global order drift")
    return [by_id[mid] for mid in order]


def member_path(member):
    return (
        "/v1/eval-experiments/"
        + member["experimentId"]
        + "/members/"
        + member["memberId"]
    )


def publish_result(client, member, row, collected):
    current = client.request("GET", "/v1/eval-experiments/" + member["experimentId"])
    result = {
        "schemaVersion": "contractor.eval-result-input/v1",
        "planSha256": member["planSha256"],
        "memberId": member["memberId"],
        "source": current["setup"]["source"],
        "execution": row["execution"],
        "usage": row["usage"],
        "outputs": {},
        "evidence": collected["evidence"],
        "collection": {
            "status": "complete" if collected["structural"] else "unavailable",
            "gaps": []
            if collected["structural"]
            else ["successful_proposal_publication_missing"],
        },
        "previousResultSha256": None,
    }
    receipt = h.keyed_post(
        client,
        member_path(member) + "/results",
        result,
        key="hm-result-" + member["memberId"],
    )
    return {"input": result, "receipt": receipt}


def run(client, manifest, folder):
    expected = verify_remote(client, manifest)
    budget = manifest["budgets"]
    state_path = folder / "dispatch-state.json"
    if state_path.exists():
        state = r.decode(state_path.read_bytes())
    else:
        state = {
            "startedAt": datetime.datetime.now(datetime.UTC).isoformat(),
            "admitted": {},
            "settled": {},
            "stopReason": None,
            "peakActive": 0,
        }
        save(state_path, state)
    started = datetime.datetime.fromisoformat(state["startedAt"]).timestamp()
    while True:
        now = time.time()
        active = {
            mid: v
            for mid, v in state["admitted"].items()
            if mid not in state["settled"]
        }
        spent = sum(v["knownTokens"] for v in state["settled"].values())
        pending = [m for m in expected if m["memberId"] not in state["admitted"]]
        while (
            pending
            and not state["stopReason"]
            and len(active) < manifest["concurrency"]
        ):
            if now + budget["memberMs"] / 1000 > started + budget["wallMs"] / 1000:
                state["stopReason"] = "aggregate_deadline"
                break
            if (
                spent + (len(active) + 1) * budget["memberTokenReservation"]
                > budget["maxObservedTotalTokens"]
            ):
                if not active:
                    state["stopReason"] = "aggregate_token_reservation"
                break
            member = pending.pop(0)
            mid = member["memberId"]
            state["admitted"][mid] = {"member": member, "admittedAt": now}
            save(state_path, state)  # Retain intent before the keyed native write.
            receipt = h.submit_member(client, member)
            state["admitted"][mid]["receipt"] = receipt
            if receipt["state"] == "rejected":
                state["stopReason"] = "submission_rejected"
            active[mid] = state["admitted"][mid]
            state["peakActive"] = max(state["peakActive"], len(active))
            save(state_path, state)
        if not active:
            break
        snapshots = {
            eid: {
                row["member"]["memberId"]: row
                for row in client.pages("/v1/eval-experiments/" + eid + "/members")
            }
            for eid in {a["member"]["experimentId"] for a in active.values()}
        }
        for mid, admission in active.items():
            member = admission["member"]
            if "receipt" not in admission:
                admission["receipt"] = h.submit_member(client, member)
                save(state_path, state)
            row = snapshots[member["experimentId"]][mid]
            if now - admission["admittedAt"] > budget["memberMs"] / 1000:
                state["stopReason"] = "member_deadline"
                current = client.request(
                    "GET", "/v1/eval-experiments/" + member["experimentId"]
                )
                if current["state"] not in {"cancelled", "finished"}:
                    h.keyed_post(
                        client,
                        "/v1/eval-experiments/" + member["experimentId"] + "/commands",
                        {"kind": "cancel", "planSha256": member["planSha256"]},
                        key="hm-cancel-" + member["experimentId"],
                        revision=current["revision"],
                    )
                save(state_path, state)
                if "cancelRequestedAt" not in admission:
                    admission["cancelRequestedAt"] = now
                    save(state_path, state)
                elif now - admission["cancelRequestedAt"] > 60:
                    raise TimeoutError(
                        "owned cancellation settlement incomplete; durable executions retained"
                    )
            execution = row.get("execution")
            if (
                not execution
                or execution["state"] not in TERMINAL
                or row["usage"] is None
            ):
                continue
            if execution["ref"]["kind"] != "audit":
                raise ValueError("expected ordinary Audit execution")
            collected = collect_audit(
                client,
                execution["ref"]["id"],
                r.bundle(member["variantId"]),
                manifest["traceDirectory"],
            )
            if collected is None:
                continue
            if collected["skillPins"] != manifest["skillPins"]:
                raise ValueError("actual Audit Skill snapshot drift")
            collected.update(member=member, nativeRow=row)
            collected["resultPublication"] = publish_result(
                client, member, row, collected
            )
            save(folder / "members" / (mid + ".json"), collected)
            tokens = row["usage"]["totalTokens"]
            state["settled"][mid] = {
                "knownTokens": tokens["value"] or 0,
                "completeness": tokens["completeness"],
                "structural": collected["structural"],
            }
            if tokens["completeness"] != "complete":
                state["stopReason"] = "usage_incomplete"
            save(state_path, state)
            print(
                json.dumps(
                    {
                        "settled": len(state["settled"]),
                        "expected": 60,
                        "active": len(active) - 1,
                        "structural": collected["structural"],
                    }
                ),
                flush=True,
            )
        time.sleep(5)
    save(
        folder / "dispatch-final.json",
        {
            **state,
            "expected": 60,
            "unsubmitted": [
                m["memberId"]
                for m in expected
                if m["memberId"] not in state["admitted"]
            ],
        },
    )


def publish_reviews(client, manifest, folder):
    expected = verify_remote(client, manifest)
    for member in expected:
        mid = member["memberId"]
        record = r.decode((folder / "members" / (mid + ".json")).read_bytes())
        labels = r.decode((folder / "reviews" / (mid + ".json")).read_bytes())
        summary = r.review_summary(
            record["proposals"], labels["labels"], structural=record["structural"]
        )
        result_sha = record["resultPublication"]["receipt"]["recordSha256"]
        current = client.request(
            "GET", "/v1/eval-experiments/" + member["experimentId"]
        )
        pin = current["setup"]["checks"][0]
        if pin["implementationSha256"] != r.implementation_digest():
            raise ValueError("review implementation pin changed")
        assessment = {
            "schemaVersion": "contractor.eval-assessment-input/v1",
            "resultSha256": result_sha,
            "source": {
                "kind": "external",
                "producerId": "hypothesis-materials-agent-review",
                "recordSha256": r.digest(r.encoded(labels)),
            },
            "checks": [
                {
                    "id": pin["id"],
                    "evaluator": pin["evaluator"],
                    "implementationSha256": pin["implementationSha256"],
                    "status": summary["status"],
                    "reason": "Attributed Codex agent review of selected material and published hypotheses; partial masking, not human verification",
                    "evidenceRefs": [e["id"] for e in record["evidence"]],
                }
            ],
            "previousAssessmentSha256": None,
        }
        receipt = h.keyed_post(
            client,
            member_path(member) + "/assessments",
            assessment,
            key="hm-assess-" + mid,
        )
        h.select_records(client, member, result_sha, receipt["recordSha256"])
        save(
            folder / "selections" / (mid + ".json"),
            {"summary": summary, "assessment": assessment, "receipt": receipt},
        )
    for exp in manifest["experiments"]:
        path = "/v1/eval-experiments/" + exp["id"]
        current = client.request("GET", path)
        if current["state"] not in {"finished", "cancelled"}:
            h.keyed_post(
                client,
                path + "/commands",
                {"kind": "finalize", "planSha256": exp["planSha256"]},
                key="hm-finalize-" + exp["id"],
                revision=current["revision"],
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--phase", choices=["run", "publish", "verify"], default="verify"
    )
    args = parser.parse_args()
    os.umask(0o077)
    manifest = r.decode(args.manifest.read_bytes())
    client = h.Client(manifest["api"], Path(manifest["tokenFile"]).read_text().strip())
    folder = args.manifest.parent
    if args.phase == "run":
        run(client, manifest, folder)
    elif args.phase == "publish":
        publish_reviews(client, manifest, folder)
    else:
        expected = verify_remote(client, manifest)
        for member in expected:
            mid = member["memberId"]
            record = r.decode((folder / "members" / (mid + ".json")).read_bytes())
            labels = r.decode((folder / "reviews" / (mid + ".json")).read_bytes())
            r.review_summary(
                record["proposals"], labels["labels"], structural=record["structural"]
            )
            if not (folder / "selections" / (mid + ".json")).is_file():
                raise ValueError("selected assessment receipt missing")
        print("All60 frozen members retained and attributed reviews pinned")


if __name__ == "__main__":
    main()
