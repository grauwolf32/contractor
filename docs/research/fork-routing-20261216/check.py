"""Verify retained requests and recompute G46 without using a model or network."""

import itertools
import json
from collections import Counter, defaultdict
from decimal import Decimal
from math import ceil
from pathlib import Path
from statistics import median

from design import LABELS, ROUTES, messages, schedule

HERE = Path(__file__).parent
NAMES = {"relace": "Relace", "pearl": "Pearl Research"}
DIM = ("route", "mode", "width", "key")
CASES = json.loads(
    (HERE.parent / "long-reading-20261216" / "materials.json").read_bytes()
)


def require(condition, label):
    if not condition:
        raise ValueError(label)


def validate(events, batches):
    expected = {(i, x["route"], x["key"]): x for i, b in enumerate(batches) for x in b}
    observed = defaultdict(list)
    for e in events:
        k = (e["block"], e["route"], e["key"])
        require(
            all(e[field] == value for field, value in expected[k].items()), "condition"
        )
        route = ROUTES[e["route"]]
        require(
            e["wireOnly"] == ([route] if route else None)
            and e["wireKey"] == e["key"]
            and not e.get("wireMismatch"),
            "wire",
        )
        require(e["end"] > e["sent"] >= e["start"], "clock")
        if "error" not in e:
            require(
                e.get("provider")
                and (e["route"] == "auto" or e["provider"] == NAMES[e["route"]]),
                "provider",
            )
            require(
                e["input"] > 0
                and 0 <= e["output"] <= 48
                and (e.get("cached") is None or 0 <= e["cached"] <= e["input"]),
                "usage",
            )
        observed[k].append(e)
    require(expected.keys() == observed.keys(), "groups")
    marks = set()
    groups = []
    for k, x in expected.items():
        calls = sorted(observed[k], key=lambda e: (e["sent"], e["index"]))
        require(
            sorted(r["index"] for r in calls) == list(range(1, x["width"] + 1)),
            "positions",
        )
        marker = calls[0]["marker"]
        require(marker not in marks and len(bytes.fromhex(marker)) == 16, "new volume")
        marks.add(marker)
        _, digest = messages(CASES[x["doc"]]["material"], marker, 0, x["width"])
        require(
            all(e["marker"] == marker and e["prefix"] == digest for e in calls),
            "prefix",
        )
        if x["mode"] == "serial":
            require(
                all(b["sent"] >= a["end"] for a, b in itertools.pairwise(calls)),
                "serial",
            )
        groups.append(
            {
                **x,
                "events": calls,
                "overlap": max(r["sent"] for r in calls) < min(r["end"] for r in calls),
                "us": max(r["end"] for r in calls) - calls[0]["sent"],
            }
        )
    edges = [(e[field], n) for e in events for field, n in (("sent", 1), ("end", -1))]
    peak = active = 0
    for _, n in sorted(edges):
        active += n
        peak = max(active, peak)
    require(active == 0 and peak <= 8, "concurrency")
    return groups, peak


def cost(e):
    return Decimal(str(e["usd"]))


def ms(us):
    return round(us / 1000, 4)


def ratio(count, total):
    return round(100 * count / total, 4) if total else None


def percentiles(values):
    return (
        {
            "median": ms(median(values)),
            "p90": ms(sorted(values)[ceil(len(values) * 0.9) - 1]),
        }
        if values
        else None
    )


def summarize(rows):
    ok = [e for e in rows if "error" not in e]
    known = [e for e in ok if e.get("cached") is not None]
    paid = [e for e in rows if e.get("usd") is not None]
    cached = sum(e["cached"] for e in known)
    inp = sum(e["input"] for e in known)
    return {
        "n": len(rows),
        "errors": len(rows) - len(ok),
        "cacheKnown": len(known),
        "correct": sum(e["answer"] == LABELS[e["index"] - 1] for e in ok),
        "hits": sum(e["cached"] > 0 for e in known),
        "large": sum(4 * e["cached"] >= 3 * e["input"] for e in known),
        "share": ratio(cached, inp),
        "cached": cached,
        "cacheDenominator": inp,
        "input": sum(e["input"] for e in ok),
        "output": sum(e["output"] for e in ok),
        "providers": dict(Counter(e.get("provider", "unknown") for e in rows)),
        "priced": len(paid),
        "usd": str(sum(cost(e) for e in paid)) if paid else None,
        "callMs": percentiles([e["end"] - e["sent"] for e in ok]),
    }


def describe(groups, detailed=False):
    allcalls = [r for g in groups for r in g["events"]]
    result = {
        "groups": len(groups),
        "overlap": sum(g["overlap"] for g in groups),
        "oneProvider": sum(
            len({r.get("provider") for r in g["events"]}) == 1
            and all(r.get("provider") for r in g["events"])
            for g in groups
        ),
        "groupMs": percentiles([g["us"] for g in groups]),
        "all": summarize(allcalls),
        "later": summarize([e for g in groups for e in g["events"][1:]]),
    }
    if detailed:
        result["byStart"] = [
            summarize([g["events"][j] for g in groups])
            for j in range(groups[0]["width"])
        ]
        result["byBranch"] = [
            summarize([e for e in allcalls if e["index"] == j + 1])
            for j in range(groups[0]["width"])
        ]
    return result


def group_by(groups, fields):
    cells = defaultdict(list)
    for g in groups:
        cells["/".join(str(g[f]) for f in fields)].append(g)
    return {k: describe(v, fields == DIM) for k, v in cells.items()}


def contrast(groups, field, x, y):
    # Match the document and every other condition. Never infer prices for gaps.
    pairs = defaultdict(dict)
    for g in groups:
        if g[field] in (x, y):
            pairs[tuple(g[k] for k in (*DIM, "doc") if k != field)][g[field]] = g
    deltas = defaultdict(list)
    for p in pairs.values():
        a, b = p[x], p[y]
        deltas["groupMs"].append(ms(b["us"] - a["us"]))
        if all(r.get("usd") is not None for r in a["events"] + b["events"]):
            deltas["usd"].append(
                float(
                    sum(cost(e) for e in b["events"])
                    - sum(cost(e) for e in a["events"])
                )
            )
        if all(r.get("cached") is not None for r in a["events"] + b["events"]):
            deltas["sharePp"].append(
                round(
                    summarize(b["events"])["share"] - summarize(a["events"])["share"], 4
                )
            )
    return {
        k: {
            "pairs": len(v),
            "lower": sum(x < 0 for x in v),
            "higher": sum(x > 0 for x in v),
            "medianDelta": round(median(v), 8),
        }
        for k, v in deltas.items()
    }


def analyze(groups, peak):
    paired = {}
    for route in ROUTES:
        part = [g for g in groups if g["route"] == route]
        paired[route + "/parallelMinusSerial"] = contrast(
            part, "mode", "serial", "parallel"
        )
        for mode in ("serial", "parallel"):
            subset = [g for g in part if g["mode"] == mode]
            paired[route + "/" + mode + "/sharedMinusNone"] = contrast(
                subset, "key", "none", "shared"
            )
    return {
        "peak": peak,
        "autoSerialLeaveOneOut": {
            doc: group_by(
                [
                    g
                    for g in groups
                    if g["doc"] != doc
                    and g["route"] == "auto"
                    and g["mode"] == "serial"
                ],
                ("key",),
            )
            for doc in sorted({g["doc"] for g in groups})
        },
        "total": describe(groups),
        "cells": group_by(groups, DIM),
        "branchesOutOfOrder": sum(
            any(e["index"] != i + 1 for i, e in enumerate(g["events"])) for g in groups
        ),
        "byRoute": group_by(groups, ("route", "mode", "key")),
        "byMode": group_by(groups, ("route", "mode")),
        "byWidth": group_by(groups, ("width", "mode")),
        "paired": paired,
    }


if __name__ == "__main__":
    pilot = [
        [{"doc": "d2a", "mode": m, "width": 2, "key": k, "route": r} for r in ROUTES]
        for m, k in (("serial", "shared"), ("parallel", "none"))
    ]
    technical, _ = validate(json.loads((HERE / "pilot.json").read_bytes()), pilot)
    main, peak = validate(json.loads((HERE / "results.json").read_bytes()), schedule())
    require(
        len({g["events"][0]["marker"] for g in technical + main}) == 150, "disjoint"
    )
    print(json.dumps(analyze(main, peak), indent=2, sort_keys=True))
