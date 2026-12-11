"""Add trusted budget accounting to the complete, unchanged-model R2 exports.

Semantic judgments still require explicit source review. No members or failed
calls are excluded, and a hypothesis-only package is not an empty stop.
"""

import argparse
import json
from pathlib import Path

from analyze import analyze, load, write


def analyze_repeat(root, output):
    analyze(root, output)
    native = load(output / "native-evidence.json")
    for member in native["members"]:
        runs = load(root / "finished" / member["memberId"] / "runs.json")
        tasks = load(root / "finished" / member["memberId"] / "tasks.json")
        hypotheses = load(root / "finished" / member["memberId"] / "hypotheses.json")
        assigned = {
            t["document"]["hypothesis"]["id"]
            for t in tasks
            if t["document"].get("hypothesis")
        }
        member["hypothesesWithoutAssignedChecks"] = sum(
            h["document"]["id"] not in assigned for h in hypotheses
        )
        for generation in member["generations"]:
            generation["acceptedExplicitEmpty"] = False
            generation["acceptedHypothesesOnly"] = False
            run = runs.get(generation["runId"])
            if run is None:
                generation["remainingBudget"] = None
                generation["savedPackage"] = None
                continue
            context = run["collectedInputs"]["analysis"]
            budget = context["remaining_budget"]
            if set(budget) != {
                "tasks", "hypotheses", "hypothesis_revisions", "hypothesis_bytes", "submitted_runs"
            } or any(type(value) is not int or value < 0 for value in budget.values()):
                raise RuntimeError("Invalid required R2 budget snapshot")
            generation["remainingBudget"] = budget
            proposal = run.get("collectedProposals")
            generation["savedPackage"] = None
            if proposal is not None:
                hypotheses_count, work_count = len(proposal["hypotheses"]), len(proposal["work"])
                if work_count > budget["tasks"] or hypotheses_count > min(
                    budget["hypotheses"], budget["hypothesis_revisions"]
                ):
                    raise RuntimeError("Saved package exceeds its trusted frozen capacity")
                accepted = (
                    generation["runState"] == "succeeded"
                    and not generation["gap"]
                    and isinstance(generation["proposal"], dict)
                    and generation["proposal"].get("schema") == "contractor.audit.proposals.v1"
                )
                generation["savedPackage"] = {
                    "hypotheses": hypotheses_count,
                    "work": work_count,
                    "source": run["collectedProposalSource"],
                    "fitsFrozenRecordCapacity": True,
                    "acceptanceObserved": accepted,
                }
                generation["acceptedExplicitEmpty"] = accepted and hypotheses_count == work_count == 0
                generation["acceptedHypothesesOnly"] = accepted and hypotheses_count > 0 and work_count == 0
        member["budgetSnapshotRuns"] = sum(g["remainingBudget"] is not None for g in member["generations"])
    native["budgetRequired"] = True
    native["comparisonScope"] = "Both arms receive common budget/transport repairs; profiles4 versus5."
    write(output / "native-evidence.json", native)
    print(json.dumps({"budgetSnapshotRuns": sum(m["budgetSnapshotRuns"] for m in native["members"])}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("evidence_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    analyze_repeat(args.evidence_root, args.output)
