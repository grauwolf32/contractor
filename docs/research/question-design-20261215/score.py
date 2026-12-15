"""Offline paired G40 replay from the native records. No model or demo access."""

import json
from collections import Counter
from decimal import Decimal
from pathlib import Path
from statistics import mean

from choices import ARMS, LIMIT, digest, quality, require
from panel import GRID, SEEDS, panel, reading, row, visible
from paths import observe, paths

ROOT = Path(__file__).parent
CONDS = ("closed", "open", "missing")


def metrics(records, limit=LIMIT):
    right = sum(r["correct"] for r in records)
    wrong = sum(r["wrong"] for r in records)
    positive = sum(r["truth"] is not None for r in records)
    return {
        "n": len(records),
        "positive": positive,
        "right": right,
        "wrong": wrong,
        "recall": 100 * right / positive if positive else None,
        "precision": 100 * right / (right + wrong) if right + wrong else None,
        "abstain": sum(r["status"] == "abstain" for r in records),
        "skip": sum(r["status"] not in ("abstain", "right", "wrong") for r in records),
        "tokens": sum(r["tokens"] for r in records),
        "aboveLimit": sum(r["tokens"] > limit for r in records),
        "singled": sum(r["singles"] for r in records),
        "pairs": sum(r["pairs"] for r in records),
        "best": sum(r["best"] for r in records),
        "identifiable": sum(r["uniqueTrue"] for r in records),
        "confirmed": sum(r["uniqueTrue"] and r["correct"] for r in records),
        "unsupported": sum(r["correct"] and not r["uniqueTrue"] for r in records),
        "measurements": sum(r["review"] is not None for r in records),
    }


def effects(rows, field):
    cases = sorted({r["case"] for r in rows})
    stats = {arm: mean(r[field] for r in rows if r["arm"] == arm) for arm in ARMS}
    a, b, c, d = [stats[arm] for arm in ARMS]
    return {
        "size": len(cases),
        "gen": ((c - a) + (d - b)) / 2,
        "pick": ((b - a) + (d - c)) / 2,
        "genMinusPick": c - b,
        "interaction": d - c - b + a,
    }


def evaluate(root=None):
    root = root or ROOT
    pin = json.loads((root / "lock.json").read_bytes())
    raw = json.loads((root / "evidence.json").read_bytes())
    cases = panel()
    require(pin["panel"] == cases, "case lock")
    logs = {x["key"]: x for x in raw["runs"]}
    require(
        len(logs) == len(raw["runs"]) == len({x["run"] for x in raw["runs"]}),
        "unique Run",
    )
    limit = pin["limit"]
    decisions = paths(cases, logs, limit)
    require(digest(decisions) == raw["decisionDigest"], "choices changed")
    jobs, links = observe(cases, decisions)
    require(links == raw["mapping"], "review path")
    data = []
    menu_rows = []
    for i, c in sorted(cases.items()):
        best_grid = max(quality(row(c, x)) for x in GRID if x not in SEEDS)
        for basis in ("F", "G"):
            m = decisions[i + "-" + basis + "C"]["menu"]
            optional = logs.get(i + "-" + basis.lower())
            if m:
                require(
                    optional
                    and digest(dict(visible(c), menu=m))
                    == "sha256:" + optional["inputHash"],
                    "menu",
                )
            values = [quality(q) for q in m] if m else [[0, 0]] * 4
            top = max(values)
            splits = [x[0] for x in values if x[1]]
            menu_rows.append(
                {
                    "case": i,
                    "family": c["family"],
                    "source": basis,
                    "grid": best_grid,
                    "top": top,
                    "uniform": mean(x[0] for x in values),
                    "randomSplit": mean(splits) if splits else 0,
                    "valid": bool(m),
                    "hasFull": top[0] == 4,
                    "answers": values,
                }
            )
        require(
            digest(visible(c)) == "sha256:" + logs[i + "-make"]["inputHash"],
            "make input",
        )
    for slot, k in links.items():
        i, arm, cond = slot.split("-")
        c = cases[i]
        d = decisions[i + "-" + arm]
        truth = None if cond == "missing" else c["truth"]
        calls = d["prefix"] + ([k] if k else [])
        spent = sum(logs[j]["tokens"] for j in calls)
        choice = None
        predictions = []
        status = d["skip"]
        q = d["question"]
        unique = False
        if k:
            item = logs[k]
            s = jobs[k][2]
            require(digest(s) == "sha256:" + item["inputHash"], "state")
            y = s["observations"][-1]["observed"]
            predictions = q["predictions"]
            unique = truth is not None and predictions.count(y) == 1
            if truth is not None:
                require(y == reading(c, q["input"]), "read")
            if spent > limit:
                status = "over-budget"
            elif item["native"] != "succeeded":
                status = "delivery"
            else:
                result = item["output"]
                require(result["state"]["digest"] == digest(s), "binding")
                choice = result["candidate"]
                status = (
                    ("right" if choice == truth else "wrong") if choice else "abstain"
                )
        scores = quality(q) if q else [0, 0]
        data.append(
            {
                "case": i,
                "arm": arm,
                "family": c["family"],
                "condition": cond,
                "truth": truth,
                "review": k,
                "nodes": calls,
                "tokens": spent,
                "choice": choice,
                "status": status,
                "correct": status == "right",
                "wrong": status == "wrong",
                "index": d["index"],
                "input": q["input"] if q else None,
                "uniqueTrue": unique,
                "singles": scores[0],
                "pairs": scores[1],
                "best": bool(q and scores == max(map(quality, d["menu"]))),
                "rate": 25 * scores[0],
                "recall": 100 * (status == "right"),
            }
        )
    require({k for r in data for k in r["nodes"]} == set(logs), "unaccounted run")
    closed = [r for r in data if r["condition"] == "closed"]
    families = sorted({r["family"] for r in closed})
    report = {"panels": {}, "effects": {}, "pairs": {}, "family": {}}
    for cond in (*CONDS, "stress"):
        rows = [
            r
            for r in data
            if (
                r["condition"] != "closed"
                if cond == "stress"
                else r["condition"] == cond
            )
        ]
        report["panels"][cond] = {
            arm: metrics([r for r in rows if r["arm"] == arm], limit) for arm in ARMS
        }
    for label in ["all"] + families:
        filtered = [r for r in closed if r["family"] != label]
        report["effects"][label] = {
            k: effects(filtered, k) for k in ["rate", "recall", "tokens"]
        }
        report["family"][label] = {
            a: metrics(
                [
                    r
                    for r in closed
                    if r["arm"] == a and (label == "all" or r["family"] == label)
                ],
                limit,
            )
            for a in ARMS
        }
    for a, b in (
        ("FC", "FL"),
        ("FC", "GC"),
        ("FL", "GL"),
        ("GC", "GL"),
        ("FL", "GC"),
        ("FC", "GL"),
    ):
        ab = [
            (x, y)
            for x in closed
            if x["arm"] == a
            for y in closed
            if y["case"] == x["case"] and y["arm"] == b
        ]
        report["pairs"][a + "-" + b] = {
            "different": sum(x["input"] != y["input"] for x, y in ab),
            "gains": sum(y["correct"] and not x["correct"] for x, y in ab),
            "losses": sum(x["correct"] and not y["correct"] for x, y in ab),
            "better": sum(y["rate"] > x["rate"] for x, y in ab),
            "worse": sum(y["rate"] < x["rate"] for x, y in ab),
        }
    report["execution"] = {}
    for role, src in [("pilot", raw["pilot"]), ("physical", raw["runs"])] + [
        (role, [x for x in raw["runs"] if x["role"] == role])
        for role in ("make", "pick", "review")
    ]:
        report["execution"][role] = {
            "n": len(src),
            "states": dict(Counter(x["native"] for x in src)),
            "calls": sum(x["calls"] for x in src),
            "tokens": sum(x["tokens"] for x in src),
            "dollars": str(sum(Decimal(str(x["usd"])) for x in src)),
            "aboveGrant": sum(x["overGrant"] for x in src),
            "rejected": sum(x["rejections"] for x in src),
        }
    return {"summary": report, "menus": menu_rows, "paths": data}


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2, sort_keys=True, ensure_ascii=False))
