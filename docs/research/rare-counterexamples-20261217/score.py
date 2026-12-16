"""Recount from public Run outcomes. Count a missed Run as a missing outcome."""

import itertools
import json
import re
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import median

from verify import require, verify

HERE = Path(__file__).parent
ARMS = "ABCD"


def point(c, n):
    k = c["k"]
    g = {
        "linear": n,
        "square": n**2,
        "quotient": n // k,
        "rotation": n % 100000 * 100000 + n // 100000,
    }[c["family"]]
    return [(c["a"] * n + c["b"]) % 1000003, (c["c"] * g + c["d"]) % 1000033]


def evaluate(r, item):
    arm = r["arm"]
    c = item["case"]
    hits = item["hits"]
    obs = r["points"]
    for p in obs:
        n = p["n"]
        require(0 <= n < c["limit"] and p["pair"] == point(c, n), "Lean residues")
        require(p["hit"] == (n in hits), "Lean witness")
    report = r.get("answer", "")
    first = report.split("\n")[0]
    delivered = r["native"] == "succeeded" and r.get("unchanged", False)
    verdict = "MISSING"
    if delivered:
        verdict = "INVALID"
        if first in ("TRUE", "OPEN"):
            verdict = first
        if re.fullmatch("FALSE (0|[1-9][0-9]{0,11})", first):
            verdict = "FALSE"
    witness = verdict == "FALSE" and int(first[6:]) in hits
    true = verdict == "TRUE" and not hits
    alarm = [p["n"] in c["alarms"] for p in obs]
    pattern = {
        "A": [True, True],
        "B": [False, False],
        "C": [True, False],
        "D": [True, False],
    }
    ordered = len(obs) == 2 and obs[0]["call"] < obs[1]["call"]
    shape = alarm == pattern[arm] and len({p["n"] for p in obs}) == 2 and ordered
    hit = next((i for i, p in enumerate(obs, 1) if p["hit"]), 0)
    return {
        "id": item["id"],
        "family": c["family"],
        "mode": item["mode"],
        "arm": arm,
        "verdict": verdict,
        "correct": witness or true,
        "witness": witness,
        "verified": hit > 0,
        "first": hit,
        "kind": "".join("R" if a else "N" for a in alarm),
        "shape": shape,
        "protocol": shape and delivered and r["formatChecks"] > 0,
        "triggered": obs[hit - 1]["tokens"] if hit else None,
        "alarmCorrect": any(x in c["alarms"] for x in hits),
        "independentSearch": r.get("observationsBeforePrintedWitness"),
        "tokens": r["spent"],
        "cost": r["costUSD"],
        "seconds": r["seconds"],
        "native": r["native"],
    }


def total(rows):
    a = Counter(r["verdict"] for r in rows)
    t = sum(r["witness"] for r in rows)
    u = sum(r["mode"] != "true" for r in rows)
    s = sum(r["correct"] for r in rows)
    f = sum(r["verdict"] == "TRUE" and not r["correct"] for r in rows)
    direct = sum(r["verified"] for r in rows)
    good = sum(r["protocol"] for r in rows)
    return {
        "n": len(rows),
        "succeeded": sum(r["native"] == "succeeded" for r in rows),
        "validWitness": t,
        "invalidWitness": a["FALSE"] - t,
        "correctTrue": s - t,
        "wrongTrue": f,
        "open": a["OPEN"],
        "missing": a["MISSING"],
        "invalid": a["INVALID"],
        "correct": s,
        "eligible": u,
        "recall": t / u if u else None,
        "precision": t / a["FALSE"] if a["FALSE"] else None,
        "both": bool(a["FALSE"] and 5 * t > 4 * u and 100 * t > 93 * a["FALSE"]),
        "protocol": good,
        "strictCorrect": sum(r["correct"] and r["protocol"] for r in rows),
        "leanHit": direct,
        "firstHit": sum(r["first"] == 1 for r in rows),
        "strictWitness": sum(r["witness"] and r["protocol"] for r in rows),
        "tokens": sum(r["tokens"] for r in rows),
        "medianTokens": median(r["tokens"] for r in rows),
        "usd": str(sum(Decimal(r["cost"]) for r in rows)),
        "medianSeconds": median(r["seconds"] for r in rows),
    }


def paired(data, control, other):
    idx = {(r["id"], r["arm"]): r for r in data}
    pairs = [(idx[k, control], idx[k, other]) for k in sorted({r["id"] for r in data})]
    d = [b["tokens"] - a["tokens"] for a, b in pairs]
    return {
        "gained": sum(not a["correct"] and b["correct"] for a, b in pairs),
        "lost": sum(a["correct"] and not b["correct"] for a, b in pairs),
        "extraLeanHits": sum(b["verified"] - a["verified"] for a, b in pairs),
        "fewerTokens": sum(t < 0 for t in d),
        "deltaTokens": sum(d),
        "lessUSD": sum(Decimal(b["cost"]) < Decimal(a["cost"]) for a, b in pairs),
        "medianDelta": median(d),
    }


def summarize(cases, records):
    items = {c["id"]: c for c in cases}
    for c in cases:
        verify(c)
    primary = sorted(k for k in items if k.startswith("m"))
    keys = set(itertools.product([*primary, "pilot1"], ARMS))
    require(
        len(records) == len({r["run"] for r in records}) == len(keys)
        and {(r["id"], r["arm"]) for r in records} == keys,
        "assignments",
    )
    by_case = defaultdict(set)
    data = []
    for r in records:
        i = r["id"]
        by_case[i].add((r["project"], r["inputRevision"]))
        require(r["inputHash"] == items[i]["sha256"], "input")
        require(r["cap"] == 1200000 and "local/gw-home" in r["placement"], "contract")
        require(
            r["workflow"] == "research-g52-20261217@" + str(1 + ARMS.index(r["arm"])),
            "arm",
        )
        data.append(evaluate(r, items[i]))
    require(all(len(s) == 1 for s in by_case.values()), "unpaired")
    subsets = {"pilot": [r for r in data if r["id"] == "pilot1"]}
    panel = [r for r in data if r["id"] in primary]
    subsets["main"] = panel
    for field in ("family", "mode"):
        for level in sorted({r[field] for r in panel}):
            subsets[level] = [r for r in panel if r[field] == level]
            if field == "family":
                subsets["without_" + level] = [r for r in panel if r[field] != level]
    totals = {
        k: {a: total([r for r in rows if r["arm"] == a]) for a in ARMS}
        for k, rows in subsets.items()
    }
    diffs = {
        k: {a + "-" + b: paired(rows, b, a) for b, a in itertools.combinations(ARMS, 2)}
        for k, rows in subsets.items()
    }
    return {"summary": totals, "paired": diffs, "rows": data}


if __name__ == "__main__":
    result = summarize(
        *(
            json.loads((HERE / file).read_bytes())
            for file in ("cases.json", "runs.json")
        )
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
