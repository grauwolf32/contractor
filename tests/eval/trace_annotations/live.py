"""Bounded public native-Eval consumer for exact source annotation exports."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from urllib.parse import quote, urlencode

import scorer
import trace_recipe as r

sys.path.insert(0, str(r.ROOT.parent / "context_compaction"))
import harness as h
import validation_pilot as traces


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def check_current(client, manifest):
    if client.request("GET", "/v1/operations/settings/models") != manifest["modelSelection"]:
        raise ValueError("configured model drift")
    for name, pin in manifest["skills"].items():
        meta = client.request("GET", "/v1/artifacts/skills/" + name + "/metadata")
        if meta["artifact"] != pin["ref"]:
            raise ValueError("current Skill selection drift")
    snapshot = client.request("GET", "/v1/operations/snapshot")
    if {v["instanceId"] for v in snapshot["runtimeAgents"]} != set(manifest["runtimeIds"]):
        raise ValueError("shared demo Runtime incarnation changed")


def verify(client, manifest):
    if manifest["implementationSHA256"] != r.implementation_digest():
        raise ValueError("frozen implementation drift")
    if manifest["sourcePins"] != r.source_pins(Path(manifest["playground"])):
        raise ValueError("source or private expectation drift")
    if manifest["expected"] != 24 or manifest["concurrency"] != 8:
        raise ValueError("matrix or admission drift")
    for path, sha in manifest["sdkFiles"].items():
        if r.digest(Path(path).read_bytes()) != sha:
            raise ValueError("SDK implementation drift")
    check_current(client, manifest)
    for pin in manifest["resources"]:
        if r.digest(r.encoded(client.request("GET", pin["path"]))) != pin["sha256"]:
            raise ValueError("published config drift")
    exp = manifest["experiment"]
    prefix = "/v1/eval-experiments/" + exp["id"]
    current = client.request("GET", prefix)
    if (
        current["planSha256"] != exp["planSHA256"]
        or r.digest(r.encoded(current["setup"])) != exp["setupSHA256"]
    ):
        raise ValueError("native plan/setup drift")
    if any(v["parameters"] != r.native_parameters() for v in current["setup"]["variants"]):
        raise ValueError("native variants override intended case target/context")
    pairs = client.pages(prefix + "/pairs")
    if len(pairs) != 12 or any("pins-unverified" in p["exclusions"] for p in pairs):
        raise ValueError("native pair pins incomplete")
    rows = client.pages(prefix + "/members")
    members = {row["member"]["memberId"]: row["member"] for row in rows}
    if len(members) != 24 or set(members) != set(manifest["memberOrder"]):
        raise ValueError("native denominator drift")
    if any(m["eligibility"] != "eligible" for m in members.values()):
        raise ValueError("ineligible member")
    return [
        {**members[mid], "experimentId": exp["id"], "planSha256": exp["planSHA256"]}
        for mid in manifest["memberOrder"]
    ]


def member_path(member):
    return "/v1/eval-experiments/" + member["experimentId"] + "/members/" + member["memberId"]


def read_artifact(client, run_id, ref):
    path = "/v1/runs/" + quote(run_id, safe="") + "/artifacts/"
    path += "/".join(quote(ref[k], safe="") for k in ["namespace", "name"])
    return client.request("GET", path + "?" + urlencode({"revision": ref["revision"]}), raw=True)


def collect(client, member, row, manifest, folder):
    run = client.request("GET", "/v1/runs/" + row["execution"]["ref"]["id"])
    if not run["deletable"]:
        return None
    if len(run["attempts"]) != 1:
        raise ValueError("controlled one-attempt configuration drift")
    case_id = member["caseId"]
    archive = (folder / manifest["cases"][case_id]["archive"]).read_bytes()
    parameters = manifest["cases"][case_id]["parameters"]
    private = manifest["sourcePins"][case_id]
    if r.digest(archive) != private["sourceSHA256"]:
        raise ValueError("frozen source archive drift")
    if run["parameters"] != parameters or set(run["inputs"]) != {"source"}:
        raise ValueError("actual task/input selection drift")
    if read_artifact(client, run["runId"], run["inputs"]["source"]) != archive:
        raise ValueError("actual source bytes drift")
    payloads, evidence = {}, []
    media = {
        "taint_report": "text/markdown",
        "workspace_state": "application/vnd.contractor.workspace-overlay+json",
        "workspace_diff": "text/x-diff",
    }
    for name, kind in media.items():
        ref = run["outputs"].get(name)
        if ref is None:
            continue
        raw = read_artifact(client, run["runId"], ref)
        destination = folder / "artifacts" / member["memberId"] / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(raw)
        payloads[name] = raw
        artifact = {
            "scope": "run",
            "scopeId": run["runId"],
            **ref,
            "sha256": r.digest(raw),
            "mediaType": kind,
            "sizeBytes": len(raw),
        }
        evidence.append({"id": name, "artifact": artifact})
    publication = run["state"] == "succeeded" and set(payloads) == set(media)
    structural = None
    if set(payloads) == set(media):
        try:
            structural = scorer.score_exports(
                archive,
                payloads["workspace_state"],
                payloads["workspace_diff"],
                parameters["target"],
                private["expected"],
            )
        except ValueError:
            structural = {
                "structural": False,
                "errors": [{"code": "invalid_annotation_exports"}],
                "annotations": [],
                "locationRecall": 0,
                "semanticStatus": "unscored",
            }
    cost = client.request("GET", "/v1/runs/" + run["runId"] + "/llm-cost")
    if cost["pending"]:
        return None
    try:
        spans = traces.trace_spans(
            Path(manifest["traceDirectory"]),
            run["runId"],
            {a["stageExecutionId"] for a in run["attempts"]},
        )
        debug = {"status": "observed", "uniqueSpans": len(spans), "completeSDKCapture": False}
    except ValueError:
        debug = {"status": "unavailable", "uniqueSpans": None, "completeSDKCapture": False}
    current = client.request("GET", "/v1/eval-experiments/" + member["experimentId"])
    result = {
        "schemaVersion": "contractor.eval-result-input/v1",
        "planSha256": member["planSha256"],
        "memberId": member["memberId"],
        "source": current["setup"]["source"],
        "execution": row["execution"],
        "usage": row["usage"],
        # Native cases declare no output roles; exact Workflow exports are evidence.
        "outputs": {},
        "evidence": evidence,
        "collection": {
            "status": "complete" if publication else "unavailable",
            "gaps": [] if publication else ["required_successful_exports_missing"],
        },
        "previousResultSha256": None,
    }
    receipt = h.keyed_post(
        client, member_path(member) + "/results", result, key="trace-result-" + member["memberId"]
    )
    return {
        "member": member,
        "nativeRow": row,
        "run": run,
        "publication": publication,
        "structural": structural,
        "cost": cost,
        "debug": debug,
        "sourceVerified": True,
        "evidence": evidence,
        "result": result,
        "resultReceipt": receipt,
    }


def run(
    client,
    manifest,
    folder,
    *,
    clock=time.time,
    pause=time.sleep,
    verify_members=None,
    collect_record=None,
    check_environment=None,
):
    members = (verify_members or verify)(client, manifest)
    collector = collect_record or collect
    check_stand = check_environment or check_current
    state_path = folder / "dispatch-state.json"
    state = (
        json.loads(state_path.read_text())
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
    budget = manifest["budgets"]
    while True:
        active = {
            mid: item for mid, item in state["admitted"].items() if mid not in state["settled"]
        }
        pending = [m for m in members if m["memberId"] not in state["admitted"]]
        spent = sum(v["knownTokens"] for v in state["settled"].values())
        while pending and not state["stopReason"] and len(active) < manifest["concurrency"]:
            if clock() + budget["memberMs"] / 1000 > state["startedAt"] + budget["wallMs"] / 1000:
                state["stopReason"] = "aggregate_deadline"
                break
            if spent + (len(active) + 1) * budget["reservation"] > budget["maxKnownTokens"]:
                if not active:
                    state["stopReason"] = "aggregate_token_reservation"
                break
            try:
                check_stand(client, manifest)
            except ValueError:
                state["stopReason"] = "stand_selection_drift"
                save(state_path, state)
                break
            member = pending.pop(0)
            admission = {"member": member, "admittedAt": clock()}
            mid = member["memberId"]
            state["admitted"][mid] = admission
            save(state_path, state)
            admission["receipt"] = h.submit_member(client, member)
            active[mid] = admission
            state["peakActive"] = max(state["peakActive"], len(active))
            if admission["receipt"]["state"] == "rejected":
                state["stopReason"] = "submission_rejected"
            save(state_path, state)
        if not active:
            break
        rows = {
            v["member"]["memberId"]: v
            for v in client.pages(
                "/v1/eval-experiments/" + manifest["experiment"]["id"] + "/members"
            )
        }
        for mid, admission in active.items():
            member = admission["member"]
            if "receipt" not in admission:
                check_stand(client, manifest)
                admission["receipt"] = h.submit_member(client, member)
                save(state_path, state)
            if clock() - admission["admittedAt"] > budget["memberMs"] / 1000:
                state["stopReason"] = "member_deadline"
                prefix = "/v1/eval-experiments/" + member["experimentId"]
                current = client.request("GET", prefix)
                if current["state"] not in {"finished", "cancelled"}:
                    h.keyed_post(
                        client,
                        prefix + "/commands",
                        {"kind": "cancel", "planSha256": member["planSha256"]},
                        key="trace-cancel-" + member["experimentId"],
                        revision=current["revision"],
                    )
                if "cancelAt" not in admission:
                    admission["cancelAt"] = clock()
                elif clock() - admission["cancelAt"] > 60:
                    raise TimeoutError("cancellation settlement incomplete; native work retained")
                save(state_path, state)
            row = rows[mid]
            if (
                row["execution"]["state"] not in {"succeeded", "failed", "cancelled"}
                or row["usage"] is None
            ):
                continue
            record = collector(client, member, row, manifest, folder)
            if record is None:
                continue
            save(folder / "members" / (mid + ".json"), record)
            usage = row["usage"]["totalTokens"]
            state["settled"][mid] = {
                "knownTokens": usage["value"] or 0,
                "completeness": usage["completeness"],
            }
            if usage["completeness"] != "complete":
                state["stopReason"] = "usage_incomplete"
            save(state_path, state)
            print(
                json.dumps({"settled": len(state["settled"]), "expected": manifest["expected"]}),
                flush=True,
            )
        pause(5)
    save(
        folder / "dispatch-final.json",
        {
            **state,
            "expected": manifest["expected"],
            "unsubmitted": [
                m["memberId"] for m in members if m["memberId"] not in state["admitted"]
            ],
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--phase", choices=["verify", "run", "publish"], default="verify")
    args = parser.parse_args()
    os.umask(0o077)
    manifest = json.loads(args.manifest.read_text())
    client = h.Client(manifest["api"], Path(manifest["tokenFile"]).read_text().strip())
    if args.phase == "run":
        run(client, manifest, args.manifest.parent)
    elif args.phase == "publish":
        import review

        review.publish(client, manifest, args.manifest.parent)
    else:
        verify(client, manifest)
        print("All24 members/12pairs and exact source/config/model/Skill/SDK pins verified")


if __name__ == "__main__":
    main()
