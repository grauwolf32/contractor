"""Verify all original R2 outcomes, trusted budgets and explicit source review.

This verifies retained evidence and accounting. It does not dispatch, retry,
change model settings or convert agent adjudication into native human scores.
"""

import argparse
import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / "docs/research/narrow-audit-budget-repeat-20261211"


def read(path):
    raw = path.read_bytes()
    if len(raw) > 16 << 20:
        raise RuntimeError("Evidence document bound")
    return json.loads(raw)


def need(condition, message):
    if not condition:
        raise RuntimeError(message)


def verify(root):
    protocol = read(OUTPUT / "protocol.json")
    native, summary = read(OUTPUT / "native-evidence.json"), read(OUTPUT / "summary.json")
    review = read(OUTPUT / "agent-review.json")
    experiment, members = read(root / "finished/experiment.json"), read(root / "finished/members.json")
    need(len(native["members"]) == len(members) == 8, "All eight original members required")
    need({m["memberId"] for m in native["members"]} == {m["member"]["memberId"] for m in members}, "Member identity set differs")
    need(collections.Counter(m["variant"] for m in native["members"]) == {"control": 4, "candidate": 4}, "Arm denominators")
    need({m["caseId"] for m in native["members"]} == {c["id"] for c in protocol["cases"]}, "Original case set")
    need(experiment["experimentId"] == protocol["experimentId"] == native["experimentId"], "Experiment identity")
    need(experiment["state"] == "finished" and experiment["freshness"] == "current", "Native experiment not settled")
    need(experiment["planSha256"] == protocol["planSha256"], "Original frozen native plan changed")
    need(protocol["concurrency"] == 4 and protocol["members"] == 8, "Do not rewrite historical protocol")
    need(read(root / "models-after.json") == protocol["modelSettings"], "Configured model changed")
    need(native["modelPoliciesVerified"] and native["budgetRequired"], "Effective model/budget verification missing")
    steering = read(OUTPUT / "execution-steering.json")
    need(steering["schedulerBefore"]["maxConcurrentRuns"] == 12 and steering["schedulerAfter"]["maxConcurrentRuns"] == 1, "Actual mid-series admission not preserved")
    need(not steering["currentR2Cancelled"] and not steering["nativePlanChanged"], "Unexpected replacement/cancellation")
    need(read(root / "scheduler-after.json")["maxConcurrentRuns"] == 1, "Future local Qwen admission must remain serial")
    accepted, runs_count, tokens = 0, 0, collections.Counter()
    budgets = 0
    for member in native["members"]:
        need(member["auditState"] in ("completed", "failed", "cancelled") and member["holdState"] == "released", "Audit not released")
        folder = root / "finished" / member["memberId"]
        runs, tasks = read(folder / "runs.json"), read(folder / "tasks.json")
        need(len(runs) <= 12 and len(tasks) <= 12, "Original Audit work budget changed")
        need(all(r["deletable"] and r["state"] in ("succeeded", "failed", "cancelled") for r in runs.values()), "Run release incomplete")
        need(all(len(t["collectedAttempts"]) <= 1 for t in tasks), "Attempt ceiling changed")
        runs_count += len(runs)
        child_tokens = sum(s.get("metrics", {}).get("totalTokens", 0) for r in runs.values() for s in r["attempts"])
        need(child_tokens == member["tokens"]["value"], "Child/native token accounting differs")
        tokens[member["variant"]] += child_tokens
        for generation in member["generations"]:
            run = runs.get(generation["runId"])
            if run is None:
                continue
            budgets += 1
            budget = run["collectedInputs"]["analysis"]["remaining_budget"]
            need(budget == generation["remainingBudget"], "Frozen context budget changed")
            proposal = run.get("collectedProposals")
            if proposal is not None:
                need(len(proposal["work"]) <= budget["tasks"] and len(proposal["hypotheses"]) <= min(budget["hypotheses"], budget["hypothesis_revisions"]), "Saved oversized package")
                need(run["collectedProposalSource"]["bytes"] <= 1 << 20, "Saved proposal bytes exceed contract")
        accepted += sum(any(item["author"] == "model" for item in c["items"]) for c in member["checks"])
    need(len(review["judgments"]) == accepted, "Explicit review must cover all accepted model checks")
    for arm in ("control", "candidate"):
        aggregate = summary["arms"][arm]
        need(aggregate["knownTokens"] == tokens[arm], "Do not add parent usage to child totals")
        if aggregate["completeTokenMembers"] != 4:
            need(aggregate["usefulPerMillionTokens"] is None, "No yield estimate with partial accounting")
    need(experiment["summary"]["conclusion"] == "inconclusive" and summary["nativeHumanReview"] == "unscored", "Native verdict/scoring changed")
    traces = read(root / "trace-analysis.json")["records"]
    need(len(traces) == runs_count and len({t["runId"] for t in traces}) == runs_count, "Trace inventory denominator differs")
    result = {
        "status": "passed", "originalMembers": 8, "releasedAudits": 8,
        "releasedChildRuns": runs_count, "acceptedModelChecks": accepted, "agentReviewed": accepted,
        "budgetSnapshotRuns": budgets, "savedPackagesFitFrozenRecordCapacity": True,
        "configuredAndEffectiveModelsVerified": True, "nativeHumanReview": "unscored",
        "nativeConclusion": "inconclusive", "traceCompleteRuns": sum(t["countsComplete"] for t in traces),
        "actualAdmissionMixed": True, "futureModelAdmission": 1,
        "scope": "Integrity/accounting verification; no clean concurrency comparison or default promotion.",
    }
    (OUTPUT / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("evidence_root", type=Path)
    verify(parser.parse_args().evidence_root)
