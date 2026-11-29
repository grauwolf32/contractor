"""Bounded native Audit consumer; no target, provider client or alternate store."""

from __future__ import annotations

import argparse
import datetime
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import harness_recipe as r

sys.path.insert(0, str(r.ROOT.parent / "hypothesis_materials"))
_owner_spec = importlib.util.spec_from_file_location(
    "hypothesis_materials_live_owner", r.ROOT.parent / "hypothesis_materials/live.py"
)
materials_live = importlib.util.module_from_spec(_owner_spec)
_owner_spec.loader.exec_module(materials_live)

h = materials_live.h
save = materials_live.save


def verify_current_selections(client, manifest):
    if (
        client.request("GET", "/v1/operations/settings/models")
        != manifest["modelSelection"]
    ):
        raise ValueError("configured model drift")
    for name, pin in manifest["skills"].items():
        metadata = client.request("GET", "/v1/artifacts/skills/" + name + "/metadata")
        if metadata["artifact"] != pin["ref"]:
            raise ValueError("current Skill selection drift")


def verify_remote(client, manifest):
    if manifest["implementationSha256"] != r.implementation_digest():
        raise ValueError("pilot consumer/scorer drift")
    if manifest["sourcePins"] != r.source_pins():
        raise ValueError("pilot corpus drift")
    if manifest["expected"] != r.EXPECTED or manifest["concurrency"] != r.CONCURRENCY:
        raise ValueError("pilot denominator/concurrency drift")
    for name, sha in manifest["sdkFiles"].items():
        if r.digest(Path(name).read_bytes()) != sha:
            raise ValueError("SDK closure drift")
    verify_current_selections(client, manifest)
    for pin in manifest["resources"]:
        if r.digest(r.encoded(client.request("GET", pin["path"]))) != pin["sha256"]:
            raise ValueError("published resource drift")
    for name, pin in manifest["skills"].items():
        raw = client.request(
            "GET",
            "/v1/artifacts/skills/" + name + "?revision=" + pin["ref"]["revision"],
            raw=True,
        )
        if r.digest(raw) != pin["digest"]:
            raise ValueError("exact Skill package drift")
    exp = manifest["experiment"]
    path = "/v1/eval-experiments/" + exp["id"]
    current = client.request("GET", path)
    if (
        current["planSha256"] != exp["planSha256"]
        or r.digest(r.encoded(current["setup"])) != exp["setupSha256"]
    ):
        raise ValueError("native setup drift")
    pairs = client.pages(path + "/pairs")
    if len(pairs) != 8 or any("pins-unverified" in p["exclusions"] for p in pairs):
        raise ValueError("native paired pin coverage")
    rows = client.pages(path + "/members")
    members = {row["member"]["memberId"]: row["member"] for row in rows}
    if len(members) != r.EXPECTED or set(members) != set(manifest["memberOrder"]):
        raise ValueError("native member denominator")
    if any(
        v["eligibility"] != "eligible"
        or v["variantId"] not in r.VARIANTS
        or v["caseId"] not in r.CASES
        for v in members.values()
    ):
        raise ValueError("unexpected member binding")
    return [
        {**members[mid], "experimentId": exp["id"], "planSha256": exp["planSha256"]}
        for mid in manifest["memberOrder"]
    ]


def verify_skill_pin(record, manifest, variant):
    expected = manifest["skills"][
        "stride" if variant == "control" else "stride-grounded"
    ]
    pins = record["skillPins"]
    if len(pins) != 1 or pins[0] != expected["snapshot"]:
        raise ValueError("actual Audit Skill snapshot drift")


def run(client, manifest, folder, *, clock=time.time, pause=time.sleep):
    members = verify_remote(client, manifest)
    state_path = folder / "dispatch-state.json"
    state = (
        r.decode(state_path.read_bytes())
        if state_path.exists()
        else {
            "startedAt": datetime.datetime.fromtimestamp(
                clock(), datetime.UTC
            ).isoformat(),
            "admitted": {},
            "settled": {},
            "peakActive": 0,
            "stopReason": None,
        }
    )
    save(state_path, state)
    started = datetime.datetime.fromisoformat(state["startedAt"]).timestamp()
    budget = manifest["budgets"]
    while True:
        active = {
            mid: v
            for mid, v in state["admitted"].items()
            if mid not in state["settled"]
        }
        pending = [
            member for member in members if member["memberId"] not in state["admitted"]
        ]
        spent = sum(v["knownTokens"] for v in state["settled"].values())
        while pending and not state["stopReason"] and len(active) < r.CONCURRENCY:
            if clock() + budget["memberMs"] / 1000 > started + budget["wallMs"] / 1000:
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
            admission = {"member": member, "admittedAt": clock()}
            state["admitted"][mid] = admission
            save(state_path, state)
            verify_current_selections(client, manifest)
            admission["receipt"] = h.submit_member(client, member)
            if admission["receipt"]["state"] == "rejected":
                state["stopReason"] = "submission_rejected"
            active[mid] = admission
            state["peakActive"] = max(state["peakActive"], len(active))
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
                verify_current_selections(client, manifest)
                admission["receipt"] = h.submit_member(client, member)
                save(state_path, state)
            if clock() - admission["admittedAt"] > budget["memberMs"] / 1000:
                state["stopReason"] = "member_deadline"
                path = "/v1/eval-experiments/" + member["experimentId"]
                current = client.request("GET", path)
                if current["state"] not in {"cancelled", "finished"}:
                    h.keyed_post(
                        client,
                        path + "/commands",
                        {"kind": "cancel", "planSha256": member["planSha256"]},
                        key="hh-cancel-" + member["experimentId"],
                        revision=current["revision"],
                    )
                if "cancelRequestedAt" not in admission:
                    admission["cancelRequestedAt"] = clock()
                    save(state_path, state)
                elif clock() - admission["cancelRequestedAt"] > 60:
                    raise TimeoutError(
                        "owned cancellation settlement incomplete; native executions retained"
                    )
            row = rows[mid]
            execution = row.get("execution")
            if (
                not execution
                or execution["state"] not in materials_live.TERMINAL
                or row["usage"] is None
            ):
                continue
            if execution["ref"]["kind"] != "audit":
                raise ValueError("ordinary Audit expected")
            record = materials_live.collect_audit(
                client,
                execution["ref"]["id"],
                r.bundle(member["caseId"]),
                manifest["traceDirectory"],
            )
            if record is None:
                continue
            verify_skill_pin(record, manifest, member["variantId"])
            record.update(member=member, nativeRow=row)
            record["resultPublication"] = materials_live.publish_result(
                client, member, row, record
            )
            save(folder / "members" / (mid + ".json"), record)
            usage = row["usage"]["totalTokens"]
            state["settled"][mid] = {
                "knownTokens": usage["value"] or 0,
                "completeness": usage["completeness"],
                "structural": record["structural"],
            }
            if usage["completeness"] != "complete":
                state["stopReason"] = "usage_incomplete"
            save(state_path, state)
            print(
                json.dumps(
                    {
                        "settled": len(state["settled"]),
                        "expected": r.EXPECTED,
                        "active": len(active) - 1,
                    }
                ),
                flush=True,
            )
        pause(5)
    save(
        folder / "dispatch-final.json",
        {
            **state,
            "expected": r.EXPECTED,
            "unsubmitted": [
                member["memberId"]
                for member in members
                if member["memberId"] not in state["admitted"]
            ],
        },
    )


def publish(client, manifest, folder):
    for member in verify_remote(client, manifest):
        mid = member["memberId"]
        record = r.decode((folder / "members" / (mid + ".json")).read_bytes())
        labels = r.decode((folder / "reviews" / (mid + ".json")).read_bytes())
        summary = r.review_summary(
            record["proposals"], labels["labels"], structural=record["structural"]
        )
        result_sha = record["resultPublication"]["receipt"]["recordSha256"]
        path = "/v1/eval-experiments/" + member["experimentId"]
        pin = client.request("GET", path)["setup"]["checks"][0]
        if pin["implementationSha256"] != r.implementation_digest():
            raise ValueError("assessment implementation drift")
        assessment = {
            "schemaVersion": "contractor.eval-assessment-input/v1",
            "resultSha256": result_sha,
            "source": {
                "kind": "external",
                "producerId": "hypothesis-harness-agent-review",
                "recordSha256": r.digest(r.encoded(labels)),
            },
            "checks": [
                {
                    "id": pin["id"],
                    "evaluator": pin["evaluator"],
                    "implementationSha256": pin["implementationSha256"],
                    "status": summary["status"],
                    "reason": "Attributed Codex review; partial arm/outcome/cost masking, modality/style visible; not human or exploit verification",
                    "evidenceRefs": [e["id"] for e in record["evidence"]],
                }
            ],
            "previousAssessmentSha256": None,
        }
        receipt = h.keyed_post(
            client,
            materials_live.member_path(member) + "/assessments",
            assessment,
            key="hh-assess-" + mid,
        )
        h.select_records(client, member, result_sha, receipt["recordSha256"])
        save(
            folder / "selections" / (mid + ".json"),
            {"summary": summary, "assessment": assessment, "receipt": receipt},
        )
    path = "/v1/eval-experiments/" + manifest["experiment"]["id"]
    current = client.request("GET", path)
    if current["state"] not in {"finished", "cancelled"}:
        h.keyed_post(
            client,
            path + "/commands",
            {"kind": "finalize", "planSha256": current["planSha256"]},
            key="hh-finalize-" + current["experimentId"],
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
        publish(client, manifest, folder)
    else:
        verify_remote(client, manifest)
        print("All16 frozen bindings and source/model/config/Skill/SDK pins verified")


if __name__ == "__main__":
    main()
