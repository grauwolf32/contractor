"""Offline sensitivity to proposal order on one pinned real GLM submission."""

import json
from itertools import permutations
from pathlib import Path

from field import breaks, inputs
from field_case import FIX, OLD, trusted_subject
from policy import Fact, Question, State, decide
from strategies import STRATEGIES, Turn, select_action


def run_order(names, checks, strategy, measure):
    """Expose one new result per turn. Keep the forecasts fixed."""
    facts = ()
    trace = []
    while checks:
        rank = decide(State(names, facts, checks, 0, False)).rank
        turn = Turn(names, facts, checks, rank, (), 1)
        action, reason = select_action(strategy, turn, None)
        if action == "stop":
            break
        question = next(q for q in checks if action == "observe " + q.name)
        value = measure(question.name)
        trace.append((question.name, value, reason))
        facts += (Fact(question.origin, value, question.predictions),)
        checks = tuple(q for q in checks if q.name != question.name)
    return trace


def compare(doc, old, fixed):
    names = tuple(doc["hypotheses"])
    checks = tuple(
        Question(q["id"], q["id"], tuple(q["predictions"])) for q in doc["checks"]
    )
    if len(names) != 3 or len(checks) != 3 or doc["observations"]:
        raise ValueError("expected three fresh checks and three hypotheses")

    def measure(code):
        return breaks(old(*inputs(code)))

    trials = {}
    for strategy in STRATEGIES[1:]:
        trials[strategy] = [
            run_order(names, order, strategy, measure) for order in permutations(checks)
        ]
    # The fixed revision only enters scoring after every trace has completed.
    counts = {q.name: [measure(q.name), breaks(fixed(*inputs(q.name)))] for q in checks}
    changed = {key for key, (a, b) in counts.items() if a != b}
    result = {}
    for strategy, traces in trials.items():
        first = [
            next((i for i, step in enumerate(trace, 1) if step[0] in changed), None)
            for trace in traces
        ]
        result[strategy] = {
            "originalOrder": traces[0],
            "firstDifferenceByPermutation": first,
        }
    return {"countsOldFixed": counts, "policies": result}


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[2] / "api/testdata/research-selection.json"
    cases = json.loads(path.read_text())
    proposal = next(c["input"] for c in cases if c["name"] == "glm_forecasts")
    print(
        json.dumps(
            compare(proposal, trusted_subject(OLD), trusted_subject(FIX)), indent=2
        )
    )
