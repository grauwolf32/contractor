"""Reconcile G47 against Run cost, model traces, transport clocks and G43 keys."""

import json
from collections import Counter
from decimal import Decimal
from hashlib import sha256
from math import ceil
from statistics import median

from protocol import ARMS, BUDGET, G43, GATEWAY, HERE, MODEL, cases, design, schedule

# protocol puts the frozen G43 helpers on the import path.
# isort: split
from design import source
from score import assess


def require(ok, label):
    if not ok:
        raise ValueError(label)


def read(path):
    return json.loads(path.read_bytes())


def price(value):
    return Decimal(str(value))


KEYS = read(G43 / "keys.json")
ONLY = {"P": ["pearl-research/fp4"], "R": ["relace/fp4"], "A": None}
PROVIDER = {"P": "Pearl Research", "R": "Relace"}
PANEL = cases()
STAGES = ["capture", "left", "right", "finish"]


def assigned():
    for batch in schedule():
        for lane, job in enumerate(batch):
            yield job["case"] + "-" + job["arm"], (lane, job["node"])


def verify_run(run, z, slot, location, pin):
    doc, arm = z.split("-")
    label = pin["slots"][str(slot)]
    src = source(PANEL[doc if doc.startswith("d") else "p0"])
    require(run["inputs"] == {"source": sha256(src.encode()).hexdigest()}, z + " input")
    require(
        run["lane"] == slot
        and run["workflow"] == GATEWAY + "@" + str(2 + slot)
        and label["workflow"]["ref"] == {"name": GATEWAY, "version": str(2 + slot)},
        z + " assignment",
    )
    place = "local/" + ("v536-compactor/" if location == 1 else "") + "g47-b"
    require(run["serverPlacement"] == [place], z + " runtime")
    require(
        run["budget"]["maxTotalTokens"] == BUDGET
        and not run["budget"]["overrun"]
        and int(run["budget"]["spent"]) == run["tokens"],
        z + " allowance",
    )
    require(
        all(
            t["gateway"]["gatewayId"] == label["gateway"]
            and t["model"] == pin["model"]
            and t["ref"]["policyId"] == "g42_branch_ds"
            for t in run["attemptPolicy"]
        ),
        z + " route",
    )
    require(
        len(run["stages"]) == len(run["attemptPolicy"]) and run["traceFiles"] > 0,
        z + " trace coverage",
    )
    if run["native"] == "succeeded":
        require(
            [s["stage"] for s in run["stages"]] == STAGES
            and set(run["notes"]) == {"left", "right"}
            and run["output"],
            z + " delivered",
        )
    events = []
    for s in run["stages"]:
        require(
            len(s["events"]) == s["calls"]
            and all(
                sum(e[side] for e in s["events"]) == s[side + "Tokens"]
                for side in ("input", "output")
            ),
            z + " stage",
        )
        events.extend(s["events"])
    require(
        sum(e["input"] + e["output"] for e in events) == run["tokens"]
        and len(events) == run["calls"],
        z + " usage",
    )
    t = run["transport"]
    for i, r in enumerate(t, 1):
        require(
            r["case"] == z
            and r["id"] == z + "-" + str(i)
            and r["only"] == ONLY[arm]
            and r["keyPresent"] == (arm == "A")
            and not r.get("wireMismatch"),
            z + " wire",
        )
        if "error" in r:
            continue
        require(
            r.get("provider")
            and (arm == "A" or r["provider"] == PROVIDER[arm])
            and r["consistent"],
            z + " provider",
        )
        require(
            r["begin"]
            <= r["sent"]
            <= r.get("first", r["end"])
            <= r.get("last", r["end"])
            <= r["end"],
            z + " clock",
        )
        require(
            0 < r["input"]
            and 0 <= r["output"] <= 32768
            and (r["cached"] is None or 0 <= r["cached"] <= r["input"])
            and (r["reasoning"] is None or 0 <= r["reasoning"] <= r["output"]),
            z + " tokens",
        )
    if all("error" not in r for r in t):
        require(len(events) == len(t), z + " call count")
        for r, e in zip(t, events, strict=True):
            require(
                all(r[k] == e[k] for k in ("input", "cached", "output")),
                z + " call counters",
            )
            require(
                e["priceSource"] == "provider" and price(r["usd"]) == price(e["usd"]),
                z + " call cost",
            )
        require(
            len(t) == run["priced"]
            and run["currency"] == "USD"
            and sum(price(r["usd"]) for r in t) == price(run["cost"]),
            z + " billed total",
        )
        if all(r.get("cached") is not None for r in t):
            require(
                sum(r["cached"] for r in t) == int(run["cache"]["cachedInputTokens"]),
                z + " cached",
            )


def verify(data):
    pin = data["pin"]
    require(pin["model"].split("@")[0] == MODEL and pin["concurrency"] == 6, "policy")
    require(
        read(HERE / "plan.json")
        == {"batches": schedule(), "cap": BUDGET, "workflow": design()},
        "plan",
    )
    require(
        len(data["cancelled"]) == 3
        and all(
            r["native"] == "cancelled" and not r["tokens"]
            for r in data["cancelled"].values()
        ),
        "technical attempts",
    )
    jobs = dict(assigned())
    runs = data["runs"]
    require(set(runs) == set(jobs) | {"p1-" + k for k in ARMS}, "denominator")
    require(
        len({r["run"] for r in runs.values()}) == 51
        and len({r["project"] for r in runs.values()}) == 17,
        "identities",
    )
    for j, k in enumerate(ARMS):
        verify_run(runs["p1-" + k], "p1-" + k, j, 1 + j % 2, pin)
    for z, (lane, node) in jobs.items():
        r = runs[z]
        verify_run(r, z, lane, node, pin)
        ref = runs[z[:-1] + "R"]
        require(
            r["project"] == ref["project"]
            and r["projectInputs"] == ref["projectInputs"],
            z + " revision",
        )
    return {z: runs[z] for z in jobs}


def ratio(a, b):
    return round(100 * a / b, 4) if b else None


def dist(vals):
    return (
        {
            "median": round(median(vals), 5),
            "p90": round(sorted(vals)[ceil(0.9 * len(vals)) - 1], 5),
        }
        if vals
        else None
    )


def speed(calls, minimum=512):
    eligible = [t for t in calls if t["output"] >= minimum]
    timed = [t for t in eligible if t.get("last", 0) > t.get("first", 0) > 0]
    duration = sum(t["last"] - t["first"] for t in timed)
    out = sum(t["output"] - 1 for t in timed)
    return {
        "eligible": len(eligible),
        "timed": len(timed),
        "tokens": out,
        "microseconds": duration,
        "tps": round(out * 1e6 / duration, 3) if duration else None,
    }


def score_doc(r, k, relaxed=False):
    text = r["output"] or ""
    if relaxed:
        text = "\n".join(line for line in text.splitlines() if line.strip())
    return assess(text, KEYS[k])


def quality(entries, relaxed):
    values = [score_doc(r, doc, relaxed) for doc, r in entries]
    known = sum(KEYS[k]["target"] is not None for k, _ in entries)
    correct = sum(s["correct"] for s in values)
    published = sum(s["status"] == "ANSWER" for s in values)
    return {
        "answerable": known,
        "correct": correct,
        "published": published,
        "correctWithAllRecords": sum(x["correct"] and x["allRecords"] for x in values),
        "exactWithAllRecords": sum(x["exact"] and x["allRecords"] for x in values),
        "exactWithPivot": sum(x["exact"] and x["pivot"] for x in values),
        "recall": ratio(correct, known),
        "precision": ratio(correct, published),
        "verdicts": dict(Counter(s["status"] for s in values)),
        **{
            k: sum(s[k] for s in values)
            for k in ("open", "wrong", "exact", "allRecords", "pivot")
        },
    }


def summarize(entries):
    rows = [r for _, r in entries]
    calls = [t for r in rows for t in r["transport"]]
    ok = [t for t in calls if "error" not in t]
    total = sum(price(r["cost"]) for r in rows)
    dur = sum(t["end"] - t["sent"] for t in ok)
    cached = [t for t in ok if t.get("cached") is not None]
    output = sum(t["output"] for t in ok)
    providers = [
        {t.get("provider") for t in r["transport"] if t.get("provider")} for r in rows
    ]
    strict = quality(entries, False)
    fully_cited = strict["exactWithAllRecords"]
    answers_cited = strict["correctWithAllRecords"]
    reasoning_by_run = [
        sum(t["reasoning"] for t in r["transport"])
        for r in rows
        if r["transport"]
        and all(t.get("reasoning") is not None for t in r["transport"])
    ]
    return {
        "runs": len(rows),
        "usdPerCorrectWithAllRecords": str(round(total / answers_cited, 10))
        if answers_cited
        else None,
        "usdPerExactWithAllRecords": str(round(total / fully_cited, 10))
        if fully_cited
        else None,
        "runTokens": dist([r["tokens"] for r in rows]),
        "runReasoningTokens": dist(reasoning_by_run),
        "runsWithReasoningCounts": len(reasoning_by_run),
        "native": dict(Counter(r["native"] for r in rows)),
        "traceFiles": sum(r["traceFiles"] for r in rows),
        "usd": str(total),
        "usdMean": str(round(total / len(rows), 10)),
        "usdMedian": str(median([price(r["cost"]) for r in rows])),
        "tokens": sum(r["tokens"] for r in rows),
        "input": sum(t["input"] for t in ok),
        "output": output,
        "reasoning": sum(t["reasoning"] or 0 for t in ok),
        "reasoningKnown": sum(t["reasoning"] is not None for t in ok),
        "cacheKnown": len(cached),
        "cacheRead": sum(t["cached"] for t in cached),
        "cacheShare": ratio(
            sum(t["cached"] for t in cached), sum(t["input"] for t in cached)
        ),
        "calls": sum(r["calls"] for r in rows),
        "priced": sum(r["priced"] for r in rows),
        "transport": len(calls),
        "errors": len(calls) - len(ok),
        "providers": dict(Counter(t["provider"] for t in ok)),
        "singleProvider": sum(len(x) == 1 for x in providers),
        "long": speed(ok),
        "over1024": speed(ok, 1024),
        "turnTps": round(output * 1e6 / dur, 3) if dur else None,
        "firstMs": dist(
            [(t["first"] - t["sent"]) / 1000 for t in ok if t.get("first")]
        ),
        "runSeconds": dist([r["seconds"] for r in rows]),
        "workerModelSeconds": dist(
            [
                sum(e["ms"] for s in r["stages"] for e in s["events"]) / 1000
                for r in rows
            ]
        ),
        "prePlannerSeconds": dist(
            [sum(s.get("toPlannerMs", 0) for s in r["stages"]) / 1000 for r in rows]
        ),
        "strict": strict,
        "withoutBlankLines": quality(entries, True),
    }


def providers(r):
    return {t["provider"] for t in r["transport"] if t.get("provider")}


def paired(pairs):
    a = [t[0] for t in pairs]
    b = [t[1] for t in pairs]
    if not pairs:
        return None
    da = sum(price(r["cost"]) for r in a)
    db = sum(price(r["cost"]) for r in b)
    time_changes = [y["seconds"] - x["seconds"] for x, y in pairs]
    return {
        "n": len(pairs),
        "deltaUsd": str(db - da),
        "deltaPercent": float(ratio(db - da, da)) if da else None,
        "cheaper": sum(price(y["cost"]) < price(x["cost"]) for x, y in pairs),
        "faster": sum(value < 0 for value in time_changes),
        "medianDeltaSeconds": round(median(time_changes), 4),
    }


def analyze(runs):
    docs = sorted({z[:-2] for z in runs})
    groups = {k: [(doc, runs[doc + "-" + k]) for doc in docs] for k in ARMS}
    scores = {k: summarize(g) for k, g in groups.items()}
    contrast = {}
    for a, b in (("R", "P"), ("R", "A"), ("A", "P")):
        triples = [(doc, runs[doc + "-" + a], runs[doc + "-" + b]) for doc in docs]
        deltas = [
            int(score_doc(y, d)["exact"]) - int(score_doc(x, d)["exact"])
            for d, x, y in triples
        ]
        contrast[b + "-vs-" + a] = {
            "overall": paired([(x, y) for _, x, y in triples]),
            "solvedGains": deltas.count(1),
            "solvedLosses": deltas.count(-1),
            "noProviderOverlap": paired(
                [(x, y) for _, x, y in triples if not providers(x) & providers(y)]
            ),
            "omitOneFamily": {
                str(i): paired(
                    [(x, y) for doc, x, y in triples if not doc.startswith(f"d{i}")]
                )
                for i in range(1, 9)
            },
        }
    detail = {}
    for z, r in runs.items():
        doc = z[:-2]
        ok = [x for x in r["transport"] if not x.get("error")]
        detail[z] = {
            "providers": [x["provider"] for x in ok],
            "seconds": r["seconds"],
            "usd": r["cost"],
            "tokens": r["tokens"],
            "output": sum(t["output"] for t in ok),
            "reasoning": sum(t["reasoning"] or 0 for t in ok),
            "speed": speed(ok)["tps"],
            "score": score_doc(r, doc),
            "withoutBlankLines": score_doc(r, doc, True),
        }
    return {"routes": scores, "paired": contrast, "byDocument": detail}


if __name__ == "__main__":
    print(
        json.dumps(
            analyze(verify(read(HERE / "results.json"))), indent=2, sort_keys=True
        )
    )
