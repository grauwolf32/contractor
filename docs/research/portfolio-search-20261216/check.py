"""Reconcile stand receipts, independently appraise proposals, compare all pairs."""

import json
import re
import sys
from collections import Counter
from decimal import Decimal
from hashlib import sha256
from statistics import mean, median

from cases import HERE, dump, panel, require, score_text

sys.path.insert(0, str(HERE.parent / "long-reading-20261216"))
from design import BUDGET, source
from score import assess, short


def read(name):
    return json.loads((HERE / name).read_bytes())


def verify(r, doc, pin, arm):
    require(
        r["workflow"] == f"research-g43-{arm.lower()}@1"
        and r["workerModels"] == r["tracedModels"] == [pin["model"]],
        "workflow or alias",
    )
    digest = sha256(source(doc).encode()).hexdigest()
    require(r["inputs"] == {"source": digest}, "wrong document")
    m = r["audit"]
    calls = m["model"]
    require(
        r["calls"]
        == len(calls)
        == len(r["spendMatches"])
        == sum(t["calls"] for t in r["stages"])
        and r["calls"] <= r["priced"] == r["attempts"]
        and r["priceBasis"] in {"reported", "mixed"}
        and sum(Decimal(t["usd"]) for t in r["spendMatches"]) == Decimal(r["cost"])
        and all(
            (v["input"], v["output"]) == (w["input"], w["output"])
            for v, w in zip(calls, r["spendMatches"], strict=True)
        )
        and r["currency"] == "USD"
        and r["coverage"] == "complete",
        "price",
    )
    require(
        sum(c["input"] + c["output"] for c in calls)
        == int(r["budget"]["spent"])
        == r["tokens"]
        <= r["budget"]["maxTotalTokens"]
        == BUDGET
        and not r["budget"]["overrun"],
        "budget",
    )
    require(r["traceFiles"] > 0 and m["bindings"][0] == r["inputRefs"], "source pin")
    if arm == "A" and r["native"] == "succeeded":
        require(
            any(u["complete"] and u["digest"] == digest for u in m["visibleReads"]),
            "first read",
        )
    if r["native"] == "succeeded":
        path = ["finish"] if arm == "A" else ["capture", "left", "right", "finish"]
        require(
            [t["stage"] for t in r["stages"]] == path
            and all(t["state"] == "succeeded" for t in r["stages"]),
            "path",
        )
        require(
            r["stages"][-1]["publication"]["sha256"]
            == sha256(r["output"].encode()).hexdigest(),
            "publication",
        )
        require(set(r["notes"]) == set(path[1:3]), "notes")
        for s in r["stages"][1:3]:
            require(
                s["publication"]["sha256"]
                == sha256(r["notes"][s["stage"]].encode()).hexdigest(),
                "branch",
            )
        if arm == "C":
            require(
                m["bindings"][-1]
                == {
                    f"branch_{j}": r["stages"][j]["publication"]["ref"] for j in (1, 2)
                },
                "join",
            )
            require(
                bool({"read_artifact", "read_input"} & set(r["stages"][0]["tools"])),
                "source read",
            )


def rate(text, scores, key):
    result = short((text or "").strip())
    tag = (result[1] or "OPEN").upper() if result else "invalid"
    real = scores.get(tag)
    points = real if real is not None else 0
    return {
        "code": tag,
        "points": points,
        "loss": key["best"] - points,
        "valid": real is not None,
        "optimal": tag == key["winner"],
        "rank": 1 + sum(s > points for s in scores.values())
        if real is not None
        else None,
    }


def mentions(text, scores, key):
    """Diagnostic only. A matching code need not be endorsed or scored correctly."""
    return [
        code
        for code, points in scores.items()
        if points == key["best"] - key["gap"]
        and re.search(r"(?<![A-Z])" + r"(?:, ?)?".join(code) + r"(?![A-Z])", text or "")
    ]


def evaluate(r, doc, key):
    scores = score_text(doc)
    out = rate(r["output"], scores, key)
    strict = assess(
        r["output"], {"target": key["winner"], "records": [], "pivot": None}
    )
    return {
        **out,
        "strict": strict["status"],
        "mentionsSecond": mentions(r["output"], scores, key),
        "branchMentionsSecond": {
            k: mentions(t, scores, key) for k, t in r["notes"].items()
        },
        "tp": strict["correct"],
        "fp": strict["wrong"],
        "notes": {k: rate(t, scores, key) for k, t in r["notes"].items()},
        "joinReadCalls": r["stages"][-1]["tools"].count("read_artifact"),
        "firstReadTool": next(
            (
                op
                for op in r["stages"][0]["tools"]
                if op in {"read_artifact", "read_input"}
            ),
            None,
        ),
    }


def summarize(runs, items):
    tp = sum(x["tp"] for x in items)
    fp = sum(x["fp"] for x in items)
    valid = [x for x in items if x["valid"]]
    cost = sum(Decimal(x["cost"]) for x in runs)
    return {
        "n": len(items),
        "tp": tp,
        "fp": fp,
        "invalid": sum(x["strict"] == "invalid" for x in items),
        "open": sum(x["strict"] == "OPEN" for x in items),
        "recall": tp / len(items),
        "precision": tp / (tp + fp) if tp + fp else None,
        "passes": 100 * tp > 80 * len(items) and 100 * tp > 93 * (tp + fp),
        "feasible": len(valid),
        "optimal": sum(x["optimal"] for x in items),
        "sumLoss": sum(x["loss"] for x in items),
        "meanLoss": mean(x["loss"] for x in items),
        "lossValid": mean(x["loss"] for x in valid) if valid else None,
        "native": dict(Counter(x["native"] for x in runs)),
        "secondsMedian": median(x["seconds"] for x in runs),
        "usd": str(cost),
        "usdPerStrictHit": str(round(cost / tp, 9)) if tp else None,
        **{
            k: sum(r[k] for r in runs)
            for k in ("tokens", "calls", "traceFiles", "priced")
        },
    }


def variation(items):
    return {
        "better": sum(v > 0 for v in items),
        "tie": items.count(0),
        "worse": sum(v < 0 for v in items),
        "net": sum(items),
    }


def replay(data):
    pin = data["pin"]
    require(
        pin["provider"] == "pearl-research/fp4"
        and pin["routeProbe"]["provider"] == "Pearl Research"
        and pin["concurrency"] == 8,
        "provider",
    )
    require(
        pin["model"]
        == "openrouter/deepseek/deepseek-v4.1-flash-1214@6a9082f7766ad9bd/worker-model",
        "alias",
    )
    docs, keys = panel()
    require(docs == read("materials.json") and keys == read("keys.json"), "inputs")
    rows = data["runs"]
    order = [f"b{i:02}-" + a for i in range(1, 13) for a in ("AC" if i % 2 else "CA")]
    require(
        data["orders"] == {"pilot": ["b00-A", "b00-C"], "panel": order}
        and set(rows) == set(order) | {"b00-A", "b00-C"},
        "schedule",
    )
    require(
        len({x["run"] for x in rows.values()}) == 26
        and len({x["project"] for x in rows.values()}) == 13,
        "assignments",
    )
    results = {}
    for z, r in rows.items():
        doc, arm = z.split("-")
        ref = rows[doc + "-A"]
        require(
            r["project"] == ref["project"]
            and r["projectInputs"] == ref["projectInputs"],
            "pair",
        )
        verify(r, docs[doc], pin, arm)
        results[z] = evaluate(r, docs[doc], keys[doc])

    def section(arm, ids):
        zs = [i + "-" + arm for i in ids]
        return summarize([rows[z] for z in zs], [results[z] for z in zs])

    main = sorted(set(docs) - {"b00"})
    paired = {}
    crit = []
    merged = []
    vsfirst = []
    for i in main:
        a, c = results[i + "-A"], results[i + "-C"]
        pair = {
            "pointsGained": c["points"] - a["points"],
            "strictGained": int(c["tp"]) - int(a["tp"]),
        }
        if set(c["notes"]) == {"left", "right"}:
            left = c["notes"]["left"]["points"]
            right = c["notes"]["right"]["points"]
            crit.append(right - left)
            merged.append(c["points"] - max(left, right))
            vsfirst.append(c["points"] - left)
            pair.update(
                criticMinusLeft=crit[-1],
                joinMinusBest=merged[-1],
                bestNotePoints=max(left, right),
            )
        paired[i] = pair
    totals = {arm: section(arm, main) for arm in "AC"}
    bysize = {
        str(n): {
            arm: section(arm, [i for i in main if len(keys[i]["spec"]["catalog"]) == n])
            for arm in "AC"
        }
        for n in [7, 9, 11]
    }
    deltas = [p["pointsGained"] for p in paired.values()]
    leaveone = {i: sum(deltas) - p["pointsGained"] for i, p in paired.items()}
    gains = variation([p["strictGained"] for p in paired.values()])
    return {
        "runs": results,
        "paired": paired,
        "all": totals,
        "size": bysize,
        "points": variation(deltas),
        "strict": gains,
        "sumGainOmitOne": leaveone,
        "candidate": min(leaveone.values()) > 0
        and sum(deltas) > 0
        and gains["net"] >= 0,
        "criticVsFirst": variation(crit),
        "joinVsBest": variation(merged),
        "joinVsFirst": variation(vsfirst),
        "pilotUsd": str(sum(Decimal(rows["b00-" + k]["cost"]) for k in "AC")),
    }


if __name__ == "__main__":
    print(dump(replay(read("results.json"))), end="")
