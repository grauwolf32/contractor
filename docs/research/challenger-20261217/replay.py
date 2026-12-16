"""Diagnostic exposure on fixed questions. No new observations or model calls."""

import json
from itertools import product
from math import comb
from pathlib import Path
from statistics import mean

from check import require

ROOT = Path(__file__).parent
AXIS = range(64)
GRID = set(product(AXIS, repeat=2))
MASKS = {
    "edge": [
        {p for p in GRID if p[axis] == side} for axis in (0, 1) for side in (0, 63)
    ],
    "relation": [{(i, i) for i in AXIS}, {(i, 63 - i) for i in AXIS}],
    "patch": [
        set(product(range(x, x + 8), range(y, y + 8)))
        for x, y in [(0, 0), (0, 56), (56, 0), (56, 56), (28, 28)]
    ],
}
N = len(GRID) - 12


def outputs(path):
    return [p["predicted"] for p in path["probes"]]


def base_coverage(predictions):
    """Fraction of base rules identifiable absent an exception."""
    columns = list(zip(*predictions, strict=True))
    return sum(columns.count(col) == 1 for col in columns) / 3


def outcomes(predictions, flips):
    hits = int(any(flips))
    single = int(
        any(f and len(set(v)) == 1 for v, f in zip(predictions, flips, strict=True))
    )
    codes = list(zip(*predictions, strict=True))
    eliminated = 0
    for vals in codes:
        modified = tuple(y ^ f for y, f in zip(vals, flips, strict=True))
        eliminated += int(modified not in codes)
    return (hits, single, eliminated / 3)


def exposure(path, initial):
    predictions = outputs(path)
    coords = [(p["x"], p["y"]) for p in path["probes"]]
    require(len(coords) in (0, 8) and initial.isdisjoint(coords), "design")
    scores = {}
    for mode, candidates in MASKS.items():
        valid = [mask for mask in candidates if mask.isdisjoint(initial)]
        scores[mode] = (
            [
                mean(x)
                for x in zip(
                    *(
                        outcomes(predictions, [int(p in mask) for p in coords])
                        for mask in valid
                    ),
                    strict=True,
                )
            ]
            if valid
            else None
        )
    # Uniformly placed 64-point exception outside the 12 initial observations.
    # Each bit pattern on the queries has exactly this many extensions.
    mass = 0
    weights = [0.0, 0.0, 0.0]
    for bits in product((0, 1), repeat=len(coords)):
        ways = comb(N - len(coords), 64 - sum(bits))
        mass += ways
        for i, v in enumerate(outcomes(predictions, bits)):
            weights[i] += ways / comb(N, 64) * v
    require(mass == comb(N, 64), "probability")
    scores["scattered"] = weights
    return scores


def recount(cases, results):
    public = {w["id"]: w["public"] for w in cases}
    rows = []
    for r in results["paths"]:
        if not r["id"].startswith("t"):
            continue
        initial = {tuple(p[:2]) for p in public[r["id"]]["initial"]}
        pts = {(p["x"], p["y"]) for p in r["probes"]}
        vals = exposure(r, initial)
        rows.append(
            {
                "id": r["id"],
                "arm": r["arm"],
                "structured": vals,
                "control": base_coverage(outputs(r)),
                "bothCuts": len({tuple(v) for v in outputs(r) if len(set(v)) > 1}) == 2,
                "corners": len(pts & {(0, 0), (0, 63), (63, 0), (63, 63)}),
                "center": len(pts & MASKS["patch"][-1]),
                "consensus": r["consensus"],
                "distinctSplits": len(
                    {tuple(v) for v in outputs(r) if len(set(v)) > 1}
                ),
            }
        )
    averages = {}
    for name in (*MASKS, "scattered"):
        av = {}
        for arm in "AB":
            group = [
                r["structured"][name]
                for r in rows
                if r["arm"] == arm and r["structured"][name] is not None
            ]
            av[arm] = dict(
                n=len(group),
                **dict(
                    zip(
                        ("hit", "single", "all"),
                        [mean(v) for v in zip(*group, strict=True)],
                        strict=True,
                    )
                ),
            )
        averages[name] = av
    for arm in "AB":
        group = [r for r in rows if r["arm"] == arm]
        averages[arm] = {
            field: sum(r[field] for r in group)
            for field in ("corners", "center", "consensus", "bothCuts")
        }
        averages[arm]["meanControl"] = mean(r["control"] for r in group)
    return {"averages": averages, "rows": rows}


if __name__ == "__main__":
    data = [
        json.loads((ROOT / name).read_text()) for name in ("cases.json", "results.json")
    ]
    print(json.dumps(recount(*data), indent=2))
