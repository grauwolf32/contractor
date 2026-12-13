"""Thin callbacks over the existing authoring, dispatch and native receipt owners."""

from __future__ import annotations

import argparse
import json
import os
import sys
from decimal import Decimal
from pathlib import Path

import report_contract
import review_recipe as r
import review_scoring

sys.path.insert(0, str(r.ROOT.parent / "graph_annotation_consumption"))
import study_live as shared
import study_prepare

h, save = shared.h, shared.save
SCHEMA = "source-review-followups/v1"


def verify(client, manifest):
    return shared.verify(
        client,
        manifest,
        implementation_digest=r.implementation_digest,
        expected=r.EXPECTED,
        schema_version=SCHEMA,
        quality_file=Path(review_scoring.__file__),
    )


def check_current(client, manifest):
    shared.check_current(client, manifest)
    if (Path(manifest["traceDirectory"]) / "collector-gap").exists():
        raise ValueError("trace collector gap; stop new admission")
    records = list((Path(manifest["campaignRoot"]) / "members").glob("*.json"))
    if len(records) > r.EXPECTED:
        raise ValueError("member evidence bound")
    known = Decimal(0)
    for path in records:
        record = json.loads(path.read_text())
        cost = record["cost"]
        if cost["pending"] or cost["coverage"] != "complete":
            raise ValueError("model cost incomplete; stop new admission")
        if record.get("skillFork", {}).get("status") == "mismatch":
            raise ValueError("actual Skill fork differs; preserve outcome and stop new admission")
        known += Decimal(cost["amount"])
    if known >= Decimal("4"):
        raise ValueError("known model cost ceiling reached")


def prepare(args):
    client = h.Client(args.api, args.token_file.read_text().strip())
    name = "source-review-evidence"
    ref = client.request("GET", "/v1/artifacts/skills/" + name + "/metadata")["artifact"]
    payload = client.request(
        "GET", "/v1/artifacts/skills/" + name + "?revision=" + ref["revision"], raw=True
    )
    pin = {"ref": ref, "digest": r.digest(payload), "size": len(payload)}

    def verify_prepared(c, manifest):
        manifest.update(skills={name: pin}, campaignRoot=str(args.folder))
        return verify(c, manifest)

    args.study, args.producers = "i1", Path(".")
    study_prepare.prepare(
        args,
        materialize=r.cases,
        implementation_digest=r.implementation_digest,
        selectors_override={"control": "eval-i1-graph@3", "candidate": args.candidate},
        expected=r.EXPECTED,
        repetitions_override=2,
        seed_override=529006,
        project_name="Source review follow-ups 20261201",
        scorer_name="source-review-followups@1",
        allowed_differences=["workflow", "instructions", "skill_refs"],
        rubric=r.RUBRIC,
        verify_manifest=verify_prepared,
        schema_version=SCHEMA,
        quality_file=Path(review_scoring.__file__),
    )


def collect(client, member, row, manifest, folder):
    record = shared.collect(
        client, member, row, manifest, folder, report_parser=report_contract.parse_report
    )
    if record is None or member["variantId"] == "control":
        return record
    name = "source-review-evidence"
    try:
        base = "/v1/runs/" + record["run"]["runId"] + "/artifacts/skills/" + name
        ref = client.request("GET", base + "/metadata")["artifact"]
        payload = shared.read_artifact(client, record["run"]["runId"], ref)
        status = (
            "observed" if r.digest(payload) == manifest["skills"][name]["digest"] else "mismatch"
        )
        record["skillFork"] = {"status": status, "artifact": ref, "sha256": r.digest(payload)}
    except h.Rejected:
        # A failed initialization may never create the fork. Retain the paid
        # execution outcome; missing provenance is not a successful activation.
        record["skillFork"] = {"status": "unavailable"}
    return record


def run(client, manifest, folder):
    shared.owner.run(
        client,
        manifest,
        folder,
        verify_members=verify,
        collect_record=collect,
        check_environment=check_current,
    )


def publish(client, manifest, folder):
    def assess(record, review, truth, study):
        path = folder / "artifacts" / record["member"]["memberId"] / "report.md"
        summary = review_scoring.summarize(
            {**record, "reportBytes": path.read_bytes() if path.exists() else None},
            review,
            truth,
            study,
        )
        fork = record.get("skillFork")
        if record["member"]["variantId"] == "candidate" and (
            not fork or fork["status"] != "observed"
        ):
            summary["status"] = "incomplete"
        return summary

    shared.publish(
        client,
        manifest,
        folder,
        verify_members=verify,
        summarize=assess,
        implementation_digest=r.implementation_digest,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["prepare", "verify", "run", "publish"], required=True)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--api", default="http://127.0.0.1:8080")
    p.add_argument("--campaign", default="review-followups-20261201")
    p.add_argument(
        "--candidate", choices=["eval-i1-graph@4", "eval-i1-graph@5"], default="eval-i1-graph@4"
    )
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
        if args.phase == "verify":
            print("Verified", len(verify(client, manifest)), "native members; no dispatch")
        else:
            (run if args.phase == "run" else publish)(client, manifest, args.manifest.parent)
