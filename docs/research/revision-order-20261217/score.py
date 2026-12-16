"""Reconstruct shared evidence and score decisions. Never import Worker submissions."""

import json
from decimal import Decimal
from itertools import combinations
from statistics import mean

from check import SIDE, read_answer, require
from worlds import GRID, ROOT, digest, initial, make, pack, transition


def read(name):
    return json.loads((ROOT / (name + ".json")).read_bytes())


def label(r):
    return r["id"] + r["arm"] + ("" if r["phase"] == "S" else r["phase"])


def sha(obj):
    return digest(
        json.dumps(
            obj,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    )


def alive(state):
    return [r for r in state["pool"] if not r["errors"]]


def payload(r, state, role):
    require(
        r["role"] == role and r["inputHash"] == digest(pack(state)), "state or role"
    )
    return r.get("delivered") if r["native"] == "succeeded" else None


def step(w, state, run, role, receipts):
    data = payload(run, state, role)
    if not data:
        return None, {}
    proposal = data["submission"]
    if role == "Q" and proposal["rules"]:
        return None, {}
    nxt, batch = transition(w, state, proposal, role)
    receipts[label(run)] = {
        "archive": run["archive"],
        "commitment": sha(proposal),
        "answers": sha(batch),
    }
    rules = state.get("pool", []) + proposal["rules"]
    plausible = [
        r
        for r in rules
        if all(int(r["bits"][x * SIDE + y]) == z for x, y, z in state["observations"])
    ]
    chosen = batch["observed"]
    require(all(int(w["truth"][SIDE * x + y]) == z for x, y, z in chosen), "observed")

    def splits(candidates):
        return sum(
            len({r["bits"][SIDE * x + y] for r in candidates}) > 1 for x, y, _ in chosen
        )

    def present(candidates):
        return any(r["bits"] == w["truth"] for r in candidates)

    return nxt, {
        **batch,
        "role": role,
        "added": len(proposal["rules"]),
        "prior": len(alive(state)) if "pool" in state else None,
        "before": len(plausible),
        "after": len(alive(nxt)),
        "allSplits": splits(rules),
        "viableSplits": splits(plausible),
        "found": present(proposal["rules"]),
        "present": present(rules),
        "exceptions": sum([x, y] in w["mask"] for x, y, _ in chosen),
    }


def one(w, index, receipts):
    k = w["id"]
    seed = index[k + "S"]
    state, sreport = step(w, initial(w), seed, "S", receipts)
    origin = alive(state) if state else []
    count = len(origin) if state else None
    if state:
        a, b = [index[k + arm + "1"] for arm in "AB"]
        require(a["inputRevision"] == b["inputRevision"], "unpaired input")
    baseline = origin[0] if count == 1 else None
    truth = w["truth"]
    rows = []
    hidden = set(GRID) - {(x, y) for x, y, _ in w["initial"]}
    if state:
        hidden.difference_update((x, y) for x, y, _ in state["observations"])
    for arm, order in [("A", "VQ"), ("B", "QV")]:
        slots = [seed]
        batches = []
        current = state
        for i, role in enumerate(order, 1):
            if current is None:
                break
            run = index[k + arm + str(i)]
            slots.append(run)
            current, out = step(w, current, run, role, receipts)
            if out:
                batches.append(out)
                hidden.difference_update((x, y) for x, y, _ in out["observed"])
        choice = "MISSING"
        selected = None
        if current:
            rr = index[k + arm + "R"]
            slots.append(rr)
            data = payload(rr, current, "R")
            if data:
                choice = read_answer(current, data["text"])
                require(choice == data["decision"], "selection")
                if choice != "OPEN":
                    selected = next(r for r in current["pool"] if r["id"] == choice)
        require(all(r["project"] == seed["project"] for r in slots), "project")
        before = bool(baseline and baseline["bits"] == truth)
        exact = bool(selected and selected["bits"] == truth)
        rows.append(
            {
                "id": k,
                "arm": arm,
                "family": w["family"],
                "exception": bool(w["mask"]),
                "seed": sreport,
                "compatible": count,
                "baseline": "exact"
                if before
                else "wrong"
                if baseline
                else "open"
                if state
                else "missing",
                "batches": batches,
                "added": sum(b["added"] for b in batches),
                "recovered": any(b["found"] for b in batches),
                "available": bool(
                    current and any(r["bits"] == truth for r in current["pool"])
                ),
                "finalCount": len(alive(current)) if current else None,
                "decision": choice,
                "correct": exact,
                "wrong": bool(selected and not exact),
                "contradiction": bool(selected and selected["errors"]),
                "restored": exact and not before,
                "lost": before and not exact,
                "fixed": exact and bool(baseline) and not before,
                "spoiled": before and bool(selected) and not exact,
                "spent": sum(r["spent"] for r in slots),
                "usd": str(sum(Decimal(r["costUSD"]) for r in slots)),
                "selected": selected,
                "baselineChoice": baseline,
                "runs": len(slots),
            }
        )
    for p in rows:
        p["unseen"] = len(hidden)
        for key, dest in [
            ("selected", "matched"),
            ("baselineChoice", "baselineMatched"),
        ]:
            v = p.pop(key)
            p[dest] = (
                sum(v["bits"][x * SIDE + y] == truth[x * SIDE + y] for x, y in hidden)
                if v
                else 0
            )
    return rows


def metrics(rows):
    n = len(rows)

    def total(k):
        return sum(r[k] for r in rows)

    t, w = total("correct"), total("wrong")
    published = [p for p in rows if p["correct"] or p["wrong"]]
    require(t + w == len(published), "choices")
    return {
        "n": n,
        "correct": t,
        "wrong": w,
        "open": sum(r["decision"] == "OPEN" for r in rows),
        "missing": sum(r["decision"] == "MISSING" for r in rows),
        "recall": t / n if n else None,
        "precision": t / (t + w) if t + w else None,
        "both": 5 * t > 4 * n and 100 * t > 93 * (t + w),
        "allInputs": mean(p["matched"] / p["unseen"] for p in rows) if n else None,
        "selectiveInputs": mean(p["matched"] / p["unseen"] for p in published)
        if published
        else None,
        "usd": str(sum(Decimal(r["usd"]) for r in rows)),
        "exhausted": sum(r["finalCount"] == 0 for r in rows),
        "splitViable": sum(any(b["viableSplits"] for b in r["batches"]) for r in rows),
        **{
            k: total(k)
            for k in (
                "added",
                "recovered",
                "available",
                "fixed",
                "lost",
                "spoiled",
                "restored",
                "contradiction",
                "spent",
            )
        },
    }


def compare(rows):
    a, b = ([r for r in rows if r["arm"] == arm] for arm in "AB")
    require([r["id"] for r in a] == [r["id"] for r in b], "pair")
    return {
        "A": metrics(a),
        "B": metrics(b),
        "D": metrics([x if x["compatible"] == 0 else y for x, y in zip(a, b)]),
        "earlyOnly": [
            x["id"] for x, y in zip(a, b) if x["correct"] and not y["correct"]
        ],
        "lateOnly": [
            y["id"] for x, y in zip(a, b) if y["correct"] and not x["correct"]
        ],
    }


def recount(cases, runs):
    index = {label(r): r for r in runs}
    require(len(index) == len(runs) == len({r["run"] for r in runs}), "duplicates")
    receipts = {}
    rows = [row for w in cases for row in one(w, index, receipts)]
    require(sum(p["runs"] for p in rows) - len(cases) == len(runs), "dispatch")
    main = [r for r in rows if r["id"].startswith("n")]
    groups = {
        "pilot": compare([p for p in rows if p["id"].startswith("p")]),
        "main": compare(main),
    }
    for n in ("none", "one", "many"):
        groups[n] = compare(
            [
                p
                for p in main
                if p["compatible"] is not None
                and (
                    "none"
                    if p["compatible"] == 0
                    else "one"
                    if p["compatible"] == 1
                    else "many"
                )
                == n
            ]
        )
    for f in {r["family"] for r in main}:
        groups["omit_" + f] = compare([r for r in main if r["family"] != f])
    for flag in (True, False):
        groups["exception" + str(flag)] = compare(
            [r for r in main if r["exception"] == flag]
        )
    a, b = main[::2], main[1::2]
    quota = sum(r["compatible"] == 0 for r in a)
    options = []
    for early in combinations(range(len(a)), quota):
        options.append(
            metrics([x if i in early else y for i, (x, y) in enumerate(zip(a, b))])
        )
    random = {
        k: mean(r[k] for r in options)
        for k in ("correct", "wrong", "open", "missing", "spent")
    }
    t, w = random["correct"], random["wrong"]
    random.update(
        {
            "early": quota,
            "assignments": len(options),
            "recall": t / len(a) if a else None,
            "precision": t / (t + w) if t + w else None,
            "atLeastAsManyCorrect": sum(
                r["correct"] >= groups["main"]["D"]["correct"] for r in options
            ),
        }
    )
    return {"groups": groups, "random": random, "paths": rows, "commitments": receipts}


if __name__ == "__main__":
    print(json.dumps(recount(make(), read("runs")), sort_keys=True, indent=2))
