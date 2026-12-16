"""Recount G53 using the observed proposals, independently of reviewer decisions."""

import json
from decimal import Decimal
from math import comb
from pathlib import Path
from statistics import median

from check import parse, require
from worlds import answered, pack, sha, votes

ROOT = Path(__file__).parent


def text(rec):
    if rec and rec["native"] == "succeeded" and rec.get("unchanged"):
        return rec.get("answer", "")
    return ""


def phase(row, arm, design, reader):
    public = row["public"]
    key = row["id"]
    require(design["inputHash"] == sha(pack(public)), key)
    outside = row["mode"] != "control"
    target = "OUTSIDE" if outside else f"H{row['base'] + 1}"
    points = []
    evidence = None
    forecast = []
    out = "MISSING"
    try:
        points = parse(text(design), public)
    except ValueError:
        require(reader is None, key)
    if points:
        forecast = [votes(public, *p) for p in points]
        evidence = answered(row, text(design))
        if reader:
            require(reader["inputHash"] == sha(pack(evidence)), "blind input")
            try:
                out = parse(text(reader), evidence)
            except ValueError:
                out = "INVALID" if text(reader) else "MISSING"
    observations = [] if evidence is None else evidence["new"]
    survivors = set(range(3))
    reports = []
    for x, y, z in observations:
        predictions = votes(public, x, y)
        survivors.intersection_update(i for i, t in enumerate(predictions) if t == z)
        reports.append(
            {
                "x": x,
                "y": y,
                "observed": z,
                "predicted": predictions,
                "flipsBase": (z != predictions[row["base"]]),
                "shared": (z not in predictions),
            }
        )
    justified = "OPEN"
    if not survivors:
        justified = "OUTSIDE"
    if len(survivors) == 1:
        justified = f"H{min(survivors) + 1}"
    require(outside or row["base"] in survivors, "control")
    slots = [rec for rec in (design, reader) if rec]
    spent = sum(r["spent"] for r in slots)
    for rec in slots:
        require(
            rec["id"] == key
            and rec["arm"] == arm
            and rec["project"] == design["project"],
            "pair",
        )
        require(
            rec["cap"] == (600000 if key in {"p1", "p2"} else 1200000)
            and "local/gw-home" in rec["placement"],
            "contract",
        )
        v = 3 if rec["phase"] == "R" else 1 + (arm == "B")
        if key not in {"p1", "p2"}:
            v += 6
        require(rec["workflow"] == f"research-g53-20261217@{v}", "workflow")
    return {
        "id": key,
        "arm": arm,
        "mode": row["mode"],
        "family": public["kind"],
        "target": target,
        "available": bool(points),
        "forecastChecked": bool(points) and forecast in design["forecasts"],
        "probes": reports,
        "consensus": sum(len(set(p)) == 1 for p in forecast),
        "flips": any(p["flipsBase"] for p in reports),
        "common": any(p["shared"] for p in reports),
        "caught": not survivors,
        "justified": justified,
        "decision": out,
        "correct": (out == target == justified),
        "readerFaithful": (out == justified and bool(points)),
        "spent": spent,
        "cost": str(sum(Decimal(r["costUSD"]) for r in slots)),
        "successful": sum(r["native"] == "succeeded" for r in slots),
        "calls": sum(r["calls"] for r in slots),
    }


def summary(rows):
    ext = [r for r in rows if r["target"] == "OUTSIDE"]
    controls = [r for r in rows if r["target"] != "OUTSIDE"]
    good = sum(r["correct"] for r in ext)
    published = sum(r["decision"] == "OUTSIDE" for r in rows)
    return {
        "paths": len(rows),
        "outOfPool": len(ext),
        "controls": len(controls),
        "runsSuccessful": sum(r["successful"] for r in rows),
        "costs": str(sum(Decimal(r["cost"]) for r in rows)),
        "tokens": sum(r["spent"] for r in rows),
        "medianTokens": median(r["spent"] for r in rows),
        "calls": sum(r["calls"] for r in rows),
        "pointsInAgreement": sum(r["consensus"] for r in rows),
        "checked": sum(r["forecastChecked"] for r in rows),
        "touched": sum(r["flips"] for r in ext),
        "single": sum(r["common"] for r in ext),
        "eliminated": sum(r["caught"] for r in ext),
        "outsideCorrect": good,
        "recall": good / len(ext) if ext else None,
        "precision": good / published if published else None,
        "both": bool(
            published and 5 * good > 4 * len(ext) and 100 * good > 93 * published
        ),
        "unsupportedOutside": published - good,
        "falseAlarm": sum(r["decision"] == "OUTSIDE" for r in controls),
        "retained": sum(r["correct"] for r in controls),
        "correct": sum(r["correct"] for r in rows),
        "faithful": sum(r["readerFaithful"] for r in rows),
        "open": sum(r["decision"] == "OPEN" for r in rows),
        "missed": sum(r["decision"] in {"INVALID", "MISSING"} for r in rows),
        "wrongInPool": sum(
            r["decision"].startswith("H") and not r["correct"] for r in rows
        ),
    }


def paired(a, b, field):
    require([r["id"] for r in a] == [r["id"] for r in b], "pair order")
    gains = sum(y[field] and not x[field] for x, y in zip(a, b))
    losses = sum(x[field] and not y[field] for x, y in zip(a, b))
    n = gains + losses
    probability = min(
        1, 2 * sum(comb(n, k) for k in range(min(gains, losses) + 1)) / 2**n
    )
    return {"gain": gains, "loss": losses, "p": probability}


def recount(cases, runs):
    index = {(r["id"], r["arm"], r["phase"]): r for r in runs}
    require(len(index) == len(runs) == len({r["run"] for r in runs}), "duplicates")
    rows = []
    repeated = [dict(cases[0], id="p3"), dict(cases[1], id="p4")]
    for case in [*cases[:2], *repeated, *cases[2:]]:
        k = case["id"]
        require(
            index[k, "A", "Q"]["inputRevision"] == index[k, "B", "Q"]["inputRevision"],
            "source",
        )
        for a in "AB":
            rows.append(phase(case, a, index[k, a, "Q"], index.get((k, a, "R"))))
    groups = {
        "pilot": [r for r in rows if r["id"] in {"p1", "p2"}],
        "calibration": [r for r in rows if r["id"] in {"p3", "p4"}],
    }
    main = [r for r in rows if r["id"].startswith("t")]
    require(
        len(main) == 48 and len(groups["pilot"]) == len(groups["calibration"]) == 4,
        "scope",
    )
    groups["main"] = main
    for field in ("family", "mode"):
        for level in sorted({r[field] for r in main}):
            groups[level] = [r for r in main if r[field] == level]
            if field == "family":
                groups["omit_" + level] = [r for r in main if r[field] != level]
    blocks = {}
    for name, group in groups.items():
        a, b = ([r for r in group if r["arm"] == arm] for arm in "AB")
        blocks[name] = {
            "A": summary(a),
            "B": summary(b),
            "evidence": paired(a, b, "caught"),
            "allCorrect": paired(a, b, "correct"),
        }
    return {"groups": blocks, "paths": rows}


if __name__ == "__main__":
    result = recount(
        *(json.loads((ROOT / n).read_text()) for n in ("cases.json", "runs.json"))
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
