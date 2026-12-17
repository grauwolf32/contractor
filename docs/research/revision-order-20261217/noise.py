"""Exact routing errors over the sixteen possible noisy four-answer histories."""

import json
from itertools import product
from statistics import mean

from check import SIDE, require
from worlds import ROOT


def measurements(w, proposal, e, c):
    rules = [r["bits"] for r in proposal["rules"]]
    pts = proposal["questions"]
    votes = [
        [int(bits[x * SIDE + y]) for x, y in pts]
        for bits in rules
        if all(int(bits[x * SIDE + y]) == z for x, y, z in w["initial"])
    ]
    clean = [int(w["truth"][x * SIDE + y]) for x, y in pts]
    refuted = clean not in votes
    out = {
        "refuted": float(refuted),
        "silent": float(not refuted and w["truth"] not in rules),
        "ambiguous": 0.0,
        "alarm": 0.0,
        "miss": 0.0,
        "rerouted": 0.0,
    }
    mass = 0.0
    for flips in product([0, 1], repeat=4):
        weight = e ** sum(flips) * (1 - e) ** (4 - sum(flips))
        mass += weight
        values = [a ^ b for a, b in zip(clean, flips)]
        empty = values not in votes
        potential = set()
        if empty:
            for pred in votes:
                errors = [j for j in range(4) if pred[j] != values[j]]
                if len(errors) == 1:
                    potential.add(errors[0])
        change = 0
        if len(potential) == 1:
            out["ambiguous"] += weight
            j = next(iter(potential))
            if c is not None:
                # A switch requires both fresh votes to disagree with the original.
                p = (1 - c) * (1 - e if flips[j] else e)
                change = p * p
                out["rerouted"] += weight * change
        publish_conflict = int(empty) * (1 - change)
        out["alarm"] += weight * publish_conflict * (not refuted)
        out["miss"] += weight * (1 - publish_conflict) * refuted
    require(abs(mass - 1) < 1e-10, "mass")
    out["extraReads"] = 0.0 if c is None else 2 * out["ambiguous"]
    return out


def study(folder):
    cases = {w["id"]: w for w in json.loads((folder / "cases.json").read_bytes())}
    seeds = {
        r["id"]: r["delivered"]["submission"]
        for r in json.loads((folder / "runs.json").read_bytes())
        if r["phase"] == "S" and not r["id"].startswith("p") and r.get("delivered")
    }
    out = []
    for e in [0, 0.10, 0.20]:
        for c in [None, 0, 0.50, 0.80]:
            rows = [measurements(cases[k], p, e, c) for k, p in seeds.items()]
            m = {k: mean(r[k] for r in rows) for k in rows[0]}
            if not e:
                require(m["alarm"] == m["miss"] == 0, "exact")
            out.append({"projects": len(rows), "error": e, "copy": c, **m})
    return out


def calculate():
    return {"G54": study(ROOT.parent / "induction-20261217"), "G55": study(ROOT)}


if __name__ == "__main__":
    print(json.dumps(calculate(), indent=2))
