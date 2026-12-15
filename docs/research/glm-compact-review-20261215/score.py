"""Recompute G38 without access to demo, traces or private files."""

import hashlib
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path


def packed(x):
    return json.dumps(
        x, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def digest(x):
    return "sha256:" + hashlib.sha256(packed(x)).hexdigest()


def require(ok, where):
    if not ok:
        raise ValueError(where)


def verify(d):
    require(len(d["pilot"]) == 4 and len(d["runs"]) == 48, "dispatch")
    runs = d["pilot"] + d["runs"]
    require(len({x["run"] for x in runs}) == len(runs), "reused run")
    require(len({x["projectId"] for x in runs}) == 26, "projects")
    for case, s in d["states"].items():
        pair = [x for x in runs if x["case"] == case]
        require(sorted(x["version"] for x in pair) == [6, 7], "missing arm")
        a, b = pair
        for key in ["projectId", "inputRef", "leader", "condition", "part", "family", "encoding"]:
            require(a[key] == b[key], key)
        table = s["table"]
        ys = {q["id"]: packed(q["observed"]) for q in s["observations"]}
        require(len(ys) == 6 and len(table["checks"]) == 6, "coverage")
        distances = {
            c["key"]: sum(
                ys[row["id"]] != packed(row["predictions"][c["key"].split("@")[0]]["value"])
                for row in table["checks"]
            )
            for c in s["candidates"]
        }
        require(
            distances[a["leader"]] == int(a["condition"] == "disputed")
            and sorted(distances.values())[1] >= 2,
            "wrong world",
        )
        for r in pair:
            require(
                r["stateDigest"] == digest(s) and r["tableDigest"] == digest(table),
                "different input",
            )
            require(
                all(q["treeDigest"] == r["tableDigest"] for q in s["observations"]),
                "different forecasts",
            )
            require(
                sum(map(sum, r["tokenPairs"])) == r["tokens"] <= 262144
                and r["priced"] == r["calls"],
                "cost",
            )
            require(r["overGrant"] == (r["tokens"] > 32768), "grant")
            if r["part"] == "transfer":
                note = r.get("auditNote")
                require((r["audit"] == "error") == bool(note), "annotation")
                if note:
                    q = next(q for q in table["checks"] if q["id"] == note["question"])
                    expected = q["predictions"][note["version"].split("@")[0]]["value"]
                    require(packed(expected) == packed(note["forecast"]), "cited forecast")
                    require(ys[q["id"]] == packed(note["observed"]), "cited reading")
                    same = packed(expected) == ys[q["id"]]
                    require(note["actual"] == ("match" if same else "conflict"), "status")
                    require(
                        (note["claim"] != note["actual"]) == (note["kind"] == "status"), "direction"
                    )
                require(len(r["rejectionDetails"]) == r["rejected"], "rejections")
                require(
                    sum(item["proseInIDs"] for item in r["rejectionDetails"]) == r["badIDs"],
                    "invalid IDs",
                )
                require(
                    all(
                        item["proseInIDs"] or item["reasonLength"] > 1024
                        for item in r["rejectionDetails"]
                    ),
                    "unclassified rejection",
                )
            if r["native"] == "succeeded":
                require(
                    r["verified"] and set(r["cites"]) <= ys.keys() and r["reason"].strip(),
                    "delivery",
                )
                require(
                    (r["review"] == "insufficient" and not r["choice"])
                    or (r["review"] == "sufficient" and r["choice"] in distances),
                    "verdict",
                )
            else:
                require(not r["verified"] and not r["choice"], "failure")


def score(rows, strict=False):
    totals = Counter()
    for r in rows:
        disputed = r["condition"] == "disputed"
        accepted = r["native"] == "succeeded" and not (strict and r["overGrant"])
        chosen = r["choice"] if accepted else ""
        totals["assignments"] += 1
        totals["delivered"] += int(accepted)
        totals["tokens"] += r["tokens"]
        totals["overGrant"] += int(r["overGrant"])
        totals["overrun"] += int(r["overrun"])
        totals["correctClean"] += int(not disputed and chosen == r["leader"])
        totals["correctDisputed"] += int(disputed and chosen == r["leader"])
        totals["falseOutside"] += int(disputed and bool(chosen))
        totals["explanationErrors"] += int(r["audit"] == "error")
        totals["unclear"] += int(r["audit"] == "unclear")
        for truth in [r["leader"], None] if disputed else [r["leader"]]:
            totals["worlds"] += 1
            totals["positive"] += int(truth is not None)
            if not accepted:
                totals["failed"] += 1
            elif not chosen:
                totals["miss" if truth else "withheld"] += 1
            else:
                totals["T" if truth == chosen else "W"] += 1
    t, w, pos = totals["T"], totals["W"], totals["positive"]
    return {
        **totals,
        "T": t,
        "W": w,
        "R": t / pos if pos else None,
        "P": t / (t + w) if t + w else None,
        "passes": 5 * t > 4 * pos and 7 * t > 93 * w,
        "usd": str(sum(Decimal(x["usd"]) for x in rows)),
    }


def pair(rows, strict=False):
    return {str(k): score([r for r in rows if r["version"] == k], strict) for k in (6, 7)}


def results(d):
    verify(d)
    rows = d["runs"]
    return {
        "all": pair(rows),
        "strict": pair(rows, True),
        **{
            key: {v: pair([r for r in rows if r[key] == v]) for v in sorted({r[key] for r in rows})}
            for key in ("condition", "family", "encoding")
        },
        "omit": {
            v: pair([r for r in rows if r["family"] != v])
            for v in sorted({r["family"] for r in rows})
        },
    }


if __name__ == "__main__":
    data = json.loads(Path(__file__).with_name("evidence.json").read_bytes())
    summary = results(data)
    require(packed(summary) == packed(data["summary"]), "summary")
    print(json.dumps(summary["all"], ensure_ascii=False, indent=2))
