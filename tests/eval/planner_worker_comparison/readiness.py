"""Bounded GET-only gate: report readiness, never publish, submit or control services."""

from __future__ import annotations

import argparse
import json
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MAX_BYTES = 1 << 20


def evaluate(
    prior,
    experiments,
    runs,
    snapshot,
    queue,
    *,
    model_pin_verified=False,
    debug_delivery_verified=False,
    admission=None,
):
    reasons = []
    expected_ids = {e["id"] for e in prior["experiments"]}
    if set(experiments) != expected_ids:
        reasons.append("prior_inventory_incomplete")
    for expected in prior["experiments"]:
        current = experiments.get(expected["id"])
        if current is None:
            continue
        if (
            current["planSha256"] != expected["planSha256"]
            or current["state"] != "finished"
            or current["freshness"] != "current"
        ):
            reasons.append("prior_not_finalized_current_or_pin_drift")
        counts = list(current["summary"]["counts"].values())
        for name in ["expected", "submitted", "terminal", "scored"]:
            if sum(c[name] for c in counts) != expected["expected"]:
                reasons.append("prior_denominator_unsettled")
    if len(runs) != prior["expected"] or any(not r.get("deletable") for r in runs):
        reasons.append("prior_runs_not_all_released")
    agents = snapshot["runtimeAgents"]
    if snapshot["allocations"] or any(
        a["busySlots"] or a["pendingReleaseAllocationIds"] for a in agents
    ):
        reasons.append("demo_busy")
    if any(a["state"] != "idle" for a in agents) or not agents:
        reasons.append("runtime_not_ready")
    if sum(a.get("allocationSlots", 0) for a in agents) < 16:
        reasons.append("runtime_capacity_unverified")
    if queue["paused"]:
        reasons.append("queue_maintenance_owned_elsewhere")
    required_concurrency = json.loads((ROOT / "protocol.json").read_bytes())["concurrency"]
    if admission is None or admission < required_concurrency:
        reasons.append("model_admission_unverified")
    if not model_pin_verified:
        reasons.append("configured_model_closure_unverified")
    if not debug_delivery_verified:
        reasons.append("new_campaign_debug_delivery_unverified")
    return {
        "schemaVersion": "planner-worker-readiness/v1",
        "ready": not reasons,
        "reasons": sorted(set(reasons)),
        "mutationsIssued": 0,
        "priorExpected": prior["expected"],
        "priorRunsObserved": len(runs),
        "next": "Development and actual freeze only after all gates pass",
    }


class Reader:
    def __init__(self, base, token):
        if base.rstrip("/") != "http://127.0.0.1:8080":
            raise ValueError("Use the existing demo endpoint")
        self.base, self.token = base.rstrip("/"), token

    def get(self, path):
        request = urllib.request.Request(
            self.base + path,
            method="GET",
            headers={"Authorization": "Bearer " + self.token},
        )
        with urllib.request.urlopen(request, timeout=15) as response:
            raw = response.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError("Readiness response exceeds byte bound")
        return json.loads(raw)

    def pages(self, path):
        rows, cursor, seen = [], None, set()
        for _ in range(4):
            query = {"limit": 100}
            if cursor:
                query["cursor"] = cursor
            page = self.get(path + "?" + urllib.parse.urlencode(query))
            rows.extend(page["items"])
            if len(rows) > 100:
                raise ValueError("Prerequisite member bound exceeded")
            metadata = page["page"]
            cursor = metadata.get("nextCursor")
            if not cursor:
                if metadata["hasMore"]:
                    raise ValueError("Readiness page omitted continuation")
                return rows
            if cursor in seen:
                raise ValueError("Readiness cursor repeated")
            seen.add(cursor)
        raise ValueError("Readiness page bound exceeded")

    def execution_runs(self, ref):
        if ref["kind"] == "run":
            return [self.get("/v1/runs/" + ref["id"])]
        if ref["kind"] != "audit":
            raise ValueError("Unexpected prerequisite execution kind")
        prefix = "/v1/audits/" + ref["id"]
        audit = self.get(prefix)
        if audit["holdState"] != "released":
            raise ValueError("Prerequisite Audit not released")
        tasks = self.pages(prefix + "/tasks")
        if len(tasks) != 1:
            raise ValueError("Prerequisite generation-only task count changed")
        attempts = self.pages(
            prefix + "/tasks/" + tasks[0]["document"]["task_id"] + "/attempts"
        )
        if len(attempts) != 1 or not attempts[0].get("run_id"):
            raise ValueError("Prerequisite generation-only attempt count changed")
        return [self.get("/v1/runs/" + attempts[0]["run_id"])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://127.0.0.1:8080")
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reader = Reader(args.api, args.token_file.read_text().strip())
    prior = json.loads((ROOT / "prior-studies.json").read_bytes())
    experiments, runs = {}, []
    for expected in prior["experiments"]:
        prefix = "/v1/eval-experiments/" + expected["id"]
        experiments[expected["id"]] = reader.get(prefix)
        current = experiments[expected["id"]]
        if current["state"] != "finished" or current["freshness"] != "current":
            continue
        for member in reader.pages(prefix + "/members"):
            ref = (member.get("execution") or {}).get("ref")
            if ref:
                runs.extend(reader.execution_runs(ref))
    report = evaluate(
        prior,
        experiments,
        runs,
        reader.get("/v1/operations/snapshot"),
        reader.get("/v1/queue/control"),
    )
    # This first GET-only gate cannot establish later development trace delivery,
    # configured role closure or admission from an operator assertion. Those
    # remain explicit blockers, never boolean command-line override switches.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    print(
        json.dumps(
            {
                "ready": report["ready"],
                "reasons": report["reasons"],
                "mutationsIssued": 0,
            }
        )
    )
    raise SystemExit(0 if report["ready"] else 2)


if __name__ == "__main__":
    main()
