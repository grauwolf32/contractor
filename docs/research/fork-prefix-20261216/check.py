"""Reconcile per-call meters with Run accounting and replay the G45 paired analysis."""

import json
from collections import Counter
from decimal import Decimal
from math import ceil
from statistics import median

from protocol import ARMS, BUDGET, HERE, REVISIONS, load43, plan
from score import assess


def check(ok, label):
    if not ok:
        raise ValueError(label)


def read(name):
    return json.loads((HERE / (name + ".json")).read_bytes())


def verify(data):
    design = plan()
    check(design == read("plan") == data["formal"], "frozen design")
    pin = data["pin"]
    g43 = load43("results")["pin"]
    check(
        pin["runtime"] == REVISIONS
        and pin["model"] == g43["model"]
        and pin["concurrency"] == 8
        and pin["workflows"] == {k: g43["workflows"][k] for k in "IC"},
        "pins",
    )
    runs = data["runs"]
    keys = design["pilot"] + [z for batch in design["batches"] for z in batch]
    check(
        set(keys) == set(runs) and len({r["run"] for r in runs.values()}) == 34,
        "receipts",
    )
    check(len({r["project"] for r in runs.values()}) == 17, "project per pair")
    for doc in design["workflows"]:
        a, b = [runs[doc + "-" + k] for k in ARMS]
        for field in ("project", "projectInputs", "inputs", "workflow", "binding"):
            check(a[field] == b[field], f"{doc} {field}")
    for z, r in runs.items():
        doc, arm = z.split("-")
        base = (
            "local/v536-compactor/" if (doc.endswith("b") == (arm == "B")) else "local/"
        )
        check(r["serverPlacement"] == [base + "g45-" + arm.lower()], z + " placement")
        check(
            r["workflow"] == "research-g43-" + design["workflows"][doc].lower() + "@1",
            z + " workflow",
        )
        check(r["inputs"] == {"source": design["sha256"][doc]}, z + " input")
        ev = []
        check(r["traceFiles"] > 0, z + " missing trace")
        for stage in r["stages"]:
            items = stage["events"]
            check(
                stage["calls"] == len(items)
                and stage["inputTokens"] == sum(x["input"] for x in items)
                and stage["outputTokens"] == sum(x["output"] for x in items),
                z + " stage",
            )
            if items:
                timing = stage["firstTiming"]
                check(
                    timing["untilPlannerMs"] + timing["afterPlannerMs"]
                    == timing["waitMs"]
                    and timing["waitMs"] >= timing["untilPlannerMs"] >= 0
                    and abs(timing["elapsedMs"] - timing["waitMs"] - items[0]["ms"])
                    <= 3,
                    z + " clock",
                )
            ev.extend(items)
        check(
            all(
                (x["cached"] is None or 0 <= x["cached"] <= x["input"])
                and x["ms"] >= 0
                and (
                    (x["usd"] is None and x["priceSource"] is None)
                    or (
                        x["priceSource"] in {"provider", "gateway"}
                        and Decimal(x["usd"]) >= 0
                    )
                )
                for x in ev
            ),
            z + " attribution",
        )
        check(
            r["currency"] == "USD"
            and r["budget"]["maxTotalTokens"] == BUDGET
            and r["tokens"]
            == int(r["budget"]["spent"])
            == sum(x["input"] + x["output"] for x in ev)
            and len(ev) == r["calls"],
            z + " budget",
        )
        if all(x["usd"] is not None for x in ev):
            check(
                len(ev) == r["priced"]
                and sum(Decimal(x["usd"]) for x in ev) == Decimal(r["cost"]),
                z + " price",
            )
        if all(x["cached"] is not None for x in ev):
            c = r["cache"]
            check(
                len(ev) == int(c["calls"])
                and sum(x["input"] for x in ev) == int(c["inputTokens"])
                and sum(x["cached"] for x in ev) == int(c["cachedInputTokens"])
                and sum(x["cached"] > 0 for x in ev) == int(c["hits"]),
                z + " cache",
            )
        if r["native"] == "succeeded":
            check(
                [s["stage"] for s in r["stages"]]
                == ["capture", "left", "right", "finish"]
                and set(r["notes"]) == {"left", "right"}
                and r["output"],
                z + " published",
            )
    return [z[:-2] for z in keys if z.startswith("d") and z.endswith("-A")]


def call(run, role, position=0):
    # A missing first attempt cannot be replaced with a later attempt.
    stage = next((s for s in run["stages"] if s["stage"] == role), None)
    if stage and len(stage["events"]) > position:
        return stage["events"][position]
    return None


def pct(a, b):
    return round(100 * a / b, 4) if b else None


def ms(values):
    return (
        {"median": median(values), "p90": sorted(values)[ceil(0.9 * len(values)) - 1]}
        if values
        else None
    )


def aggregate(rows):
    observed = [e for e in rows if e]
    known = [e for e in observed if e["cached"] is not None]
    cached = sum(e["cached"] for e in known)
    inp = sum(e["input"] for e in known)
    paid = [e for e in observed if e["usd"] is not None]
    return {
        "n": len(rows),
        "observed": len(observed),
        "reported": len(known),
        "hits": sum(e["cached"] > 0 for e in known),
        "large": sum(e["cached"] * 4 >= e["input"] * 3 for e in known),
        "cached": cached,
        "input": inp,
        "share": pct(cached, inp),
        "output": sum(e["output"] for e in observed),
        "ms": ms([e["ms"] for e in observed]),
        "priced": len(paid),
        "usd": str(sum(Decimal(e["usd"]) for e in paid)) if paid else None,
    }


def paired(rows):
    pairs = [(a, b) for a, b in zip(rows["A"], rows["B"], strict=True) if a and b]
    diff = [b["ms"] - a["ms"] for a, b in pairs]
    prices = [
        Decimal(b["usd"]) - Decimal(a["usd"]) for a, b in pairs if a["usd"] and b["usd"]
    ]
    caches = [
        b["cached"] / b["input"] - a["cached"] / a["input"]
        for a, b in pairs
        if a["cached"] is not None and b["cached"] is not None
    ]
    return {
        "n": len(pairs),
        "medianDeltaMs": median(diff) if diff else None,
        "faster": sum(d < 0 for d in diff),
        "cheaper": sum(d < 0 for d in prices),
        "pricedPairs": len(prices),
        "cachePairs": len(caches),
        "betterShare": sum(d > 0 for d in caches),
        "medianDeltaPp": round(100 * median(caches), 4) if caches else None,
    }


def contrast(runs, docs, role, pos=0):
    rows = {k: [call(runs[doc + "-" + k], role, pos) for doc in docs] for k in ARMS}
    return {k: aggregate(x) for k, x in rows.items()} | {"paired": paired(rows)}


def decomposition(rows):
    # Exploratory identity checked on all calls, including both excluded pilots.
    # No list price, projected bills or imputation. Amounts in billionths of USD.
    if not all(e and e["usd"] and e["cached"] is not None for e in rows):
        return None
    terms = Counter()
    for e in rows:
        parts = {
            "inputBeforeReuse": e["input"] * 100,
            "reuse": -e["cached"] * 98,
            "output": e["output"] * 400,
        }
        check(sum(parts.values()) == Decimal(e["usd"]) * 10**9, "cost identity")
        terms.update(parts)
    return {k: str(Decimal(v) / 10**9) for k, v in terms.items()}


def totals(group, scores):
    ev = [e for r in group for s in r["stages"] for e in s["events"]]
    return {
        "native": dict(Counter(r["native"] for r in group)),
        "calls": len(ev),
        "tokens": sum(r["tokens"] for r in group),
        "secondsMedian": median(r["seconds"] for r in group),
        "priceSources": dict(Counter(e["priceSource"] for e in ev)),
        "usd": str(sum(Decimal(r["cost"]) for r in group)),
        "pricedCalls": sum(r["priced"] for r in group),
        "traceFiles": sum(r["traceFiles"] for r in group),
        "cacheTokens": sum(int(r["cache"]["cachedInputTokens"]) for r in group),
        "scores": {
            k: sum(s[k] for s in scores)
            for k in ("exact", "correct", "open", "wrong", "allRecords")
        },
        "status": dict(Counter(s["status"] for s in scores)),
        "breakdown": decomposition(ev),
    }


def summarize(runs, docs):
    labels = load43("keys")
    kinds = plan()["workflows"]
    analysis = {
        "first": {},
        "second": {},
        "full": {},
        "readers": {},
        "cases": {},
        "subgroups": {},
        "leaveOut": {},
    }
    for doc in docs:
        row = {"kind": kinds[doc]}
        for k in ARMS:
            r = runs[doc + "-" + k]
            row[k] = {role: call(r, role) for role in ("left", "right")}
            row[k].update(
                seconds=r["seconds"],
                usd=r["cost"],
                score=assess(r["output"], labels[doc]),
                withoutBlankLines=assess(
                    "\n".join(
                        line
                        for line in (r["output"] or "").splitlines()
                        if line.strip()
                    ),
                    labels[doc],
                ),
            )
        analysis["cases"][doc] = row
    for role in ("left", "right"):
        analysis["first"][role] = contrast(runs, docs, role)
        analysis["second"][role] = contrast(runs, docs, role, 1)
        for k in ARMS:
            times = [
                s["firstTiming"]
                for d in docs
                for s in runs[d + "-" + k]["stages"]
                if s["stage"] == role and s["events"]
            ]
            analysis["first"][role][k]["timing"] = {
                name: ms([t[name] for t in times])
                for name in ("waitMs", "elapsedMs", "untilPlannerMs", "afterPlannerMs")
            }
    for k in ARMS:
        group = [runs[doc + "-" + k] for doc in docs]
        scores = [analysis["cases"][doc][k]["score"] for doc in docs]
        analysis["full"][k] = totals(group, scores)
        answerable = sum(labels[d]["target"] is not None for d in docs)
        for key in ("score", "withoutBlankLines"):
            values = [analysis["cases"][d][k][key] for d in docs]
            correct = sum(v["correct"] for v in values)
            published = sum(v["status"] == "ANSWER" for v in values)
            analysis["full"][k][key] = {
                "correct": correct,
                "answerable": answerable,
                "published": published,
                "exact": sum(v["exact"] for v in values),
                "recall": pct(correct, answerable),
                "precision": pct(correct, published),
            }
        both = []
        for role in ("left", "right"):
            entries = [call(r, role) for r in group]
            both.extend(entries)
            analysis["first"][role][k]["breakdown"] = decomposition(entries)
        analysis["readers"][k] = aggregate(both) | {"breakdown": decomposition(both)}
    for label, dd in {
        "AB": [d for d in docs if d.endswith("a")],
        "BA": [d for d in docs if d.endswith("b")],
        "I": [d for d in docs if kinds[d] == "I"],
        "C": [d for d in docs if kinds[d] == "C"],
    }.items():
        analysis["subgroups"][label] = {
            role: contrast(runs, dd, role) for role in ("left", "right")
        }
    for j in range(1, 9):
        rest = [d for d in docs if not d.startswith(f"d{j}")]
        c = contrast(runs, rest, "right")
        analysis["leaveOut"][str(j)] = {
            "deltaSharePp": round(c["B"]["share"] - c["A"]["share"], 4),
            "deltaUsd": str(Decimal(c["B"]["usd"]) - Decimal(c["A"]["usd"])),
            "medianDeltaMs": c["paired"]["medianDeltaMs"],
            "fullDeltaUsd": str(
                sum(
                    Decimal(runs[d + "-B"]["cost"]) - Decimal(runs[d + "-A"]["cost"])
                    for d in rest
                )
            ),
        }
    return analysis


if __name__ == "__main__":
    data = read("results")
    docs = verify(data)
    for z in data["formal"]["pilot"]:
        decomposition([e for s in data["runs"][z]["stages"] for e in s["events"]])
    print(
        json.dumps(
            summarize(data["runs"], docs), ensure_ascii=False, indent=2, sort_keys=True
        )
    )
