"""Check retained infrastructure attribution and the separate live qualification.

This verifies observations, not the unobserved historical network root cause.
It performs no dispatch, retry, service mutation or semantic model scoring.
"""

import argparse
import collections
import json
from datetime import datetime
from pathlib import Path


def read(path):
    raw = path.read_bytes()
    if len(raw) > 8 << 20:
        raise RuntimeError("Evidence document exceeds bound")
    return json.loads(raw)


def need(condition, message):
    if not condition:
        raise RuntimeError(message)


def verify(root):
    evidence = read(root / "infrastructure-evidence.json")
    failures = evidence["failedRuns"]
    need(len(failures) == 5, "All five original failures must remain")
    need(
        collections.Counter(v["termination"]["code"] for v in failures)
        == {"worker_unavailable": 3, "allocation_preparation_failed": 2},
        "Original native failure outcomes changed",
    )
    allocations = evidence["allocations"]
    need(
        {a["run_id"] for a in allocations} == {f["runId"] for f in failures}
        and len(allocations) == 5,
        "Allocation provenance must cover every failed Run",
    )
    need(
        {a["runtime_agent_instance_id"] for a in allocations}
        == {"runtime-456e65bc-7ded-4ea9-9c79-12c5409ec33a"},
        "Historical failures did not share the recorded cloudru2 process",
    )
    journal = evidence["cloudJournals"]["cloudru2"]
    expired = [r for r in journal if r.get("errorCode") == "control_lease_expired"]
    need(len(expired) == 3, "Three exact lease-expiry journal records required")
    need(
        {r["runId"] for r in expired}
        == {r["runId"] for r in failures if r["termination"]["code"] == "worker_unavailable"},
        "Lease-expiry correlation mismatch",
    )
    need(any("heartbeat failed (TimeoutError)" in r["message"] for r in journal), "No transport evidence")
    need(evidence["serverEvents"], "No retained Server-side observations")
    need(evidence["underlyingHistoricalNetworkCauseProven"] is False, "Do not invent a root cause")
    transport = read(root / "transport-isolation.json")
    need(
        transport["state"] == "ready"
        and transport["modelsUnchanged"]
        and not transport["leasePolicyChanged"],
        "Transport update changed model or lease authority",
    )
    samples = read(root / "lease-preflight.json")["samples"]
    duration = (
        datetime.fromisoformat(samples[-1]["observedAt"])
        - datetime.fromisoformat(samples[0]["observedAt"])
    ).total_seconds()
    need(len(samples) >= 7 and duration >= 60, "Preflight must span a full confirmed lease")
    need(
        all(a["remainingSeconds"] > 0 and a["heartbeatAgeSeconds"] < 60 for s in samples for a in s["agents"]),
        "A preflight observation lost confirmed authority",
    )
    summary = read(root / "smoke-summary.json")
    qualified = read(root / "smoke-qualified.json")
    traces = read(root / "smoke-trace-analysis.json")
    runs = read(root / "smoke-finished/runs.json")
    need(summary["state"] == "completed" and summary["runOutcomes"] == {"succeeded": 4}, "Smoke failed")
    need(len(runs) == 4 and all(r["deletable"] for r in runs.values()), "Smoke release incomplete")
    need(traces["countsComplete"] and len(traces["records"]) == 4, "Smoke traces incomplete")
    need(
        qualified["state"] == "passed" and qualified["budgetDelivered"] and qualified["modelSelectionUnchanged"],
        "Qualification missing or model changed",
    )
    need(
        all(r["requiredPlacementLabels"] == ["cloud/cloudru2"] for r in runs.values()),
        "Smoke did not exercise the interrupted path",
    )
    result = {
        "status": "passed",
        "originalFailedRuns": 5,
        "sameHistoricalRuntimeProcess": True,
        "exactLeaseExpiryCorrelations": 3,
        "preflightSeconds": duration,
        "releasedSmokeRuns": 4,
        "receivedTraceCoverageComplete": True,
        "unchangedModel": True,
        "historicalUnderlyingNetworkCauseProven": False,
        "scope": "Recorded attribution and bounded qualification; no general reliability claim.",
    }
    (root / "infrastructure-verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("evidence_root", type=Path)
    verify(parser.parse_args().evidence_root)
