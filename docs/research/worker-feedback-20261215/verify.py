"""Recompute the paired scores from the archived, redacted observations."""

import hashlib
import itertools
import json
import statistics
from decimal import Decimal
from pathlib import Path


def check(condition, where):
    if not condition:
        raise ValueError(f"Inconsistent evidence in {where}")


def verify_run(run, oracle, model):
    trace = run["trace"]
    rid = run["run"]
    check(trace["run"] == rid and trace["models"] == run["models"] == [model], rid)
    check(trace["stages"] == trace["reported"], rid)
    check(
        sum(trace["stages"].values())
        == run["usage"]["modelCalls"]
        == trace["workerCalls"],
        rid,
    )
    check(trace["modelRead"] == trace["reviewerRead"] == [run["observed"]], rid)
    check(
        run["handoff"] and run["slots"] == ["proposals", "observation", "observation"],
        rid,
    )
    delivered = run["state"] == "succeeded" and bool(run.get("reviewDigest"))
    check(delivered == run["delivery"] == (run["assessment"] == "pass"), rid)
    expected = {k: v for k, v in oracle.items() if k != "split"}
    cited = set(run.get("citations", []))
    correct = (
        delivered
        and run["decision"] == "sufficient"
        and bool(run["candidate"])
        and oracle["split"] in cited
        and cited.issubset(run["observed"])
        and run["predictions"] == expected
        and all(k in expected and expected[k] is v for k, v in run["observed"].items())
    )
    check(run["quality"] == correct, rid)
    price = run["price"]
    check(
        price["coverage"] == "complete" and price["calls"] == price["pricedCalls"], rid
    )


def main():
    data = json.loads(Path(__file__).with_name("evidence.json").read_bytes())
    plan = data["plan"]
    for case in data["inputs"].values():
        for item in case.values():
            raw = json.dumps(
                item["document"], ensure_ascii=False, separators=(",", ":")
            ).encode()
            check("sha256:" + hashlib.sha256(raw).hexdigest() == item["sha256"], "case")
    all_runs = []
    for policy, experiment in data["experiments"].items():
        runs = experiment["runs"]
        all_runs.extend(runs)
        expected = set(itertools.product(plan["cases"], (1, 2), "ab"))
        check({(r["case"], r["sample"], r["arm"]) for r in runs} == expected, policy)
        check(len(runs) == 8 and len({r["pair"] for r in runs}) == 4, policy)
        different = [
            p["dimension"]
            for p in experiment["readiness"]["pins"]
            if p["status"] == "different"
        ]
        check(different == ["execution"], policy)
        for run in runs:
            verify_run(run, plan[run["case"]], data["model"])
        tokens = sum(r["usage"]["totalTokens"] for r in runs)
        check(tokens == experiment["observedTokens"], policy)
        for variant in experiment["setup"]["variants"]:
            arm = variant["id"]
            group = [r for r in runs if r["arm"] == arm]
            check(all(r["workflow"] == variant["selector"] for r in group), arm)
            board = experiment["total"][arm]
            delivered = sum(r["delivery"] for r in group)
            check(
                delivered
                == board["passed"]
                == experiment["summary"]["counts"][arm]["endToEndPassed"],
                arm,
            )
            check(
                statistics.median_low(r["ms"] for r in group) == board["medianMs"], arm
            )
            check(
                sum(Decimal(r["price"]["amount"]) for r in group)
                == Decimal(board["amount"]),
                arm,
            )
            print(
                policy,
                arm,
                delivered,
                sum(r["quality"] for r in group),
                board["medianMs"],
                board["amount"],
            )
    check(len({r["run"] for r in all_runs}) == 16, "membership")
    for arm in "ab":
        group = [r for r in all_runs if r["arm"] == arm]
        print(
            arm,
            "tokens",
            sum(r["usage"]["totalTokens"] for r in group),
            "USD",
            sum(Decimal(r["price"]["amount"]) for r in group),
            "reminders",
            sum(len(r["trace"]["reminders"]) for r in group),
        )


if __name__ == "__main__":
    main()
