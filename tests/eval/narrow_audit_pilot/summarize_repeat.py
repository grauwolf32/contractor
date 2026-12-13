"""Summarize every R2 member; source judgments are supplied explicitly.

Whole-member token yield is computed only with complete accounting. A saved
hypothesis without a check and a scoped supported control are distinct from a
verified vulnerability. Mixed actual admission is retained as a limitation.
"""

import argparse
import collections
import decimal
import json
from pathlib import Path

from analyze import load, write


def reference(check):
    hypothesis = check["hypothesis"]
    return (hypothesis["id"], hypothesis["revision"]) if hypothesis else (None, None)


def summarize(output):
    native, review = load(output / "native-evidence.json"), load(output / "agent-review.json")
    rows, terminations, gaps = [], collections.Counter(), collections.Counter()
    for member in native["members"]:
        judgments = [j for j in review["judgments"] if j["memberId"] == member["memberId"]]
        accepted = [c for c in member["checks"] if any(i["author"] == "model" for i in c["items"])]
        for check in accepted:
            need = [i for i in check["items"] if i["author"] == "model"]
            if len(need) != 1:
                raise RuntimeError("Expected one exact accepted model judgment per check")
            origin = need[0]["origin"]
            expected_hypothesis = dict(zip(("id", "revision"), reference(check))) if check["hypothesis"] else None
            if (
                origin["audit_id"] != member["auditId"]
                or origin["task_id"] != check["taskId"]
                or origin["run_id"] != check["runId"]
                or origin.get("hypothesis") != expected_hypothesis
            ):
                raise RuntimeError("Accepted result linkage mismatch")
        expected = {(c["taskId"], *reference(c)) for c in accepted}
        actual = {(j["taskId"], j["hypothesisId"], j["hypothesisRevision"]) for j in judgments}
        if expected != actual or len(judgments) != len(expected):
            raise RuntimeError("Review must cover every accepted model judgment exactly once")
        for termination in member["terminations"]:
            terminations[termination["termination"]["code"]] += 1
        for record in member["checks"] + member["generations"]:
            if record["gap"]:
                gaps[record["gap"]] += 1
        groups = {j["group"] for j in judgments if j["correct"] and j["useful"]}
        targets = {"attachment-read", "participant-delegation"} if member["caseId"].startswith("case-vault") else {"initial-state", "self-approval"}
        complete = member["tokens"]["completeness"] == "complete" and member["usageUnavailablePhases"] == member["diagnosticGaps"] == 0
        rows.append({
            "memberId": member["memberId"], "variant": member["variant"], "caseId": member["caseId"],
            "auditState": member["auditState"], "holdState": member["holdState"],
            "runs": member["runs"], "runOutcomes": member["runOutcomes"],
            "assignedChecks": len(member["checks"]), "acceptedModelChecks": len(accepted),
            "strictCorrect": sum(j["correct"] for j in judgments), "usefulUniqueFamilies": len(groups),
            "knownTargetCovered": len(groups & targets), "knownTargetDenominator": 2,
            "knownTokens": member["tokens"]["value"], "tokenCompleteness": member["tokens"]["completeness"],
            "accountingComplete": complete, "usageUnavailablePhases": member["usageUnavailablePhases"],
            "diagnosticGaps": member["diagnosticGaps"], "costEstimate": member["cost"].get("amount"),
            "costCoverage": member["cost"]["coverage"], "traceComplete": member["traceComplete"],
            "allRunsSucceeded": member["runs"] > 0 and member["runOutcomes"].get("succeeded", 0) == member["runs"],
            "noTaskGaps": all(not c["gap"] for c in member["checks"] + member["generations"]),
            "policySelected": sum(c["policySelected"] for c in member["checks"]),
            "policyRead": sum(c["policyRead"] for c in member["checks"]),
            "hypothesesWithoutAssignedChecks": member["hypothesesWithoutAssignedChecks"],
            "acceptedExplicitEmpty": sum(g["acceptedExplicitEmpty"] for g in member["generations"]),
            "acceptedHypothesesOnly": sum(g["acceptedHypothesesOnly"] for g in member["generations"]),
            "budgetSnapshotRuns": member["budgetSnapshotRuns"],
        })
    arms = {}
    sums = ["runs", "assignedChecks", "acceptedModelChecks", "strictCorrect", "usefulUniqueFamilies", "knownTargetCovered", "knownTargetDenominator", "knownTokens", "usageUnavailablePhases", "diagnosticGaps", "policySelected", "policyRead", "hypothesesWithoutAssignedChecks", "acceptedExplicitEmpty", "acceptedHypothesesOnly", "budgetSnapshotRuns"]
    for arm in ("control", "candidate"):
        members = [m for m in rows if m["variant"] == arm]
        if len(members) != 4:
            raise RuntimeError("Every original member remains in the arm")
        aggregate = {key: sum(m[key] for m in members) for key in sums}
        complete = all(m["accountingComplete"] for m in members)
        amounts = [decimal.Decimal(m["costEstimate"]) for m in members if m["costEstimate"] is not None]
        aggregate.update({
            "members": 4, "completeTokenMembers": sum(m["accountingComplete"] for m in members),
            "completeTraceMembers": sum(m["traceComplete"] for m in members),
            "allRunsSucceededMembers": sum(m["allRunsSucceeded"] for m in members),
            "noTaskGapMembers": sum(m["noTaskGaps"] for m in members),
            "knownCostEstimate": str(sum(amounts, decimal.Decimal(0))), "pricedMembers": len(amounts),
            "costCoverage": "complete" if len(amounts) == 4 and all(m["costCoverage"] == "complete" for m in members) else "partial",
            "usefulPerMillionTokens": aggregate["usefulUniqueFamilies"] * 1_000_000 / aggregate["knownTokens"] if complete and aggregate["knownTokens"] else None,
        })
        arms[arm] = aggregate
    result = {
        "status": "collected and agent-reviewed", "members": rows, "arms": arms,
        "terminationCounts": dict(terminations), "taskGapCounts": dict(gaps),
        "nativeHumanReview": "unscored", "primaryInference": "descriptive pilot; no universal/default promotion",
        "actualAdmission": "Original Eval maxInFlight4; global model admission12→1 during R2 at user direction. Already admitted work was allowed to finish; no replacement series.",
        "limitations": ["Known authored fixtures and four pairs.", "Common budget/transport repairs apply to both profiles.", "Mixed actual admission prevents a clean concurrency or latency contrast.", "Native build, upstream weights and tool docstrings are not attested."],
    }
    write(output / "summary.json", result)
    print(json.dumps({"arms": arms, "terminations": dict(terminations), "taskGaps": dict(gaps)}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    summarize(parser.parse_args().output)
