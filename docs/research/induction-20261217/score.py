"""Reconstruct every shared state, blind selection and held-out result."""

import json
from decimal import Decimal
from statistics import mean

from check import SIDE, read_answer, require
from worlds import GRID, ROOT, digest, initial, make, pack, transition


def valid(run, state):
    if run is None:
        return None
    require(digest(pack(state)) == run["inputHash"], "projection")
    return run.get("delivered") if run["native"] == "succeeded" else None


def measure(w, state, submission):
    following, report = transition(w, state, submission)
    report["pointsOfDifference"] = sum(len(set(f)) > 1 for f in report["forecasts"])
    n = len(state.get("pool", []))
    for label, length in [("old", n), ("all", len(following["pool"]))]:
        report[label + "Wrong"] = sum(
            bool(length) and z not in pred[:length]
            for pred, (_, _, z) in zip(report["forecasts"], report["observed"])
        )
    report["exceptions"] = sum([x, y] in w["mask"] for x, y, _ in report["observed"])
    return following, report


def tabulate(w, idx):
    key = w["id"]
    seed = idx[key, "S", "S"]
    state = initial(w)
    start = valid(seed, state)
    first, old, report = {}, [], {}
    if start:
        first, report = measure(w, state, start["submission"])
        old = first["pool"]
        require(
            idx[key, "A", "Q"]["inputRevision"] == idx[key, "B", "Q"]["inputRevision"],
            "identical source revision",
        )
    hidden = set(GRID) - {
        (x, y) for x, y, _ in first.get("observations", state["observations"])
    }
    paths = []
    for arm in "AB":
        q = idx.get((key, arm, "Q"))
        r = idx.get((key, arm, "R"))
        require(bool(q) == bool(start), "revision dispatch")
        offered = valid(q, first)
        require(bool(r) == bool(offered), "reader dispatch")
        moves = {}
        rules = old
        chosen = None
        decision = "MISSING"
        if offered:
            blind, moves = measure(w, first, offered["submission"])
            rules = blind["pool"]
            hidden.difference_update((x, y) for x, y, _ in moves["observed"])
            selected = valid(r, blind)
            if selected:
                decision = read_answer(blind, selected["text"])
                require(decision == selected["decision"], "selection")
                if decision != "OPEN":
                    chosen = next(x for x in rules if x["id"] == decision)
        slots = [x for x in (seed, q, r) if x]
        require(all(x["project"] == seed["project"] for x in slots), "same project")
        truth = w["truth"]
        init = any(rule["bits"] == truth for rule in old)
        present = any(rule["bits"] == truth for rule in rules)
        paths.append(
            {
                "id": key,
                "family": w["family"],
                "exception": bool(w["mask"]),
                "arm": arm,
                "seedValid": bool(start),
                "initialCount": len(old),
                "initialTruth": init,
                "first": report,
                "revised": bool(offered),
                "added": len(rules) - len(old),
                "second": moves,
                "recovered": present and not init,
                "present": present,
                "consistent": sum(not x["errors"] for x in rules),
                "decision": decision,
                "selected": bool(chosen),
                "contradiction": bool(chosen and chosen["errors"]),
                "selectedNew": bool(
                    chosen and all(chosen["bits"] != x["bits"] for x in old)
                ),
                "correct": bool(chosen and chosen["bits"] == truth),
                "lost": init and not bool(chosen and chosen["bits"] == truth),
                "spent": sum(x["spent"] for x in slots),
                "cost": str(sum(Decimal(x["costUSD"]) for x in slots)),
                "pool": rules,
                "choice": chosen,
            }
        )

    def matches(r):
        return (
            sum(r["bits"][x * SIDE + y] == w["truth"][x * SIDE + y] for x, y in hidden)
            if r
            else 0
        )

    for p in paths:
        require(212 <= len(hidden) <= 224, "shared unseen size")
        p["unseen"] = len(hidden)
        p["matched"] = matches(p.pop("choice"))
        p["bestBefore"] = max(map(matches, old), default=0)
        p["bestAfter"] = max(map(matches, p.pop("pool")), default=0)
    return paths


def summarize(rows):
    n = len(rows)

    def count(k):
        return sum(r[k] for r in rows)

    def average(k, subset):
        return mean(r[k] / r["unseen"] for r in subset) if subset else None

    choices = [r for r in rows if r["selected"]]
    success = count("correct")
    positives = len(choices)
    counts = {
        k: count(k)
        for k in (
            "initialCount",
            "initialTruth",
            "seedValid",
            "revised",
            "added",
            "recovered",
            "present",
            "selected",
            "selectedNew",
            "correct",
            "lost",
            "contradiction",
            "spent",
        )
    }
    return dict(
        counts,
        n=n,
        errors=positives - success,
        open=sum(r["decision"] == "OPEN" for r in rows),
        missing=sum(r["decision"] == "MISSING" for r in rows),
        wrongWithoutRefutation=sum(
            r["selected"] and not r["correct"] and not r["contradiction"] for r in rows
        ),
        exhausted=sum(r["revised"] and not r["consistent"] for r in rows),
        recoveredSelected=sum(r["recovered"] and r["correct"] for r in rows),
        recall=success / n if n else None,
        precision=success / positives if positives else None,
        both=5 * success > 4 * n and 100 * success > 93 * positives,
        unseenRecall=average("matched", rows),
        unseenPrecision=average("matched", choices),
        bestBefore=average("bestBefore", rows),
        bestAfter=average("bestAfter", rows),
        costs=str(sum(Decimal(r["cost"]) for r in rows)),
        **{
            t: {
                k: sum(bool(r[t].get(k)) for r in rows)
                for k in ("pointsOfDifference", "oldWrong", "allWrong", "exceptions")
            }
            for t in ("first", "second")
        },
    )


def compare(rows):
    a, b = ([r for r in rows if r["arm"] == arm] for arm in "AB")
    require([r["id"] for r in a] == [r["id"] for r in b], "pairs")
    delta = {}
    for k in ("correct", "recovered", "matched", "bestAfter"):
        delta[k] = {
            label: [x["id"] for x, y in zip(a, b) if op(x[k], y[k])]
            for label, op in [
                ("Bbetter", lambda x, y: x < y),
                ("Abetter", lambda x, y: x > y),
            ]
        }
    return {"A": summarize(a), "B": summarize(b), "pairs": delta}


def recount(cases, runs):
    idx = {(r["id"], r["arm"], r["phase"]): r for r in runs}
    require(len(idx) == len(runs) == len({r["run"] for r in runs}), "duplicates")
    paths = [p for w in cases for p in tabulate(w, idx)]
    require(
        len(cases) + sum(p["seedValid"] + p["revised"] for p in paths) == len(runs),
        "dispatch counts",
    )
    main = [p for p in paths if p["id"].startswith("u")]
    groups = {"pilot": [p for p in paths if p["id"].startswith("p")], "main": main}
    for k in ("initialTruth", "exception"):
        for b in (True, False):
            groups[k + str(b)] = [p for p in main if p["seedValid"] and p[k] == b]
    for f in sorted({p["family"] for p in main}):
        groups[f] = [p for p in main if p["family"] == f]
        groups["omit_" + f] = [p for p in main if p["family"] != f]
    return {"groups": {k: compare(v) for k, v in groups.items()}, "paths": paths}


if __name__ == "__main__":
    print(
        json.dumps(
            recount(make(), json.loads((ROOT / "runs.json").read_bytes())),
            ensure_ascii=False,
            indent=2,
        )
    )
