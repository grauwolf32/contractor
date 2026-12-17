"""Descriptive cross-check. Keep the published table fixed, no LLM or re-selection."""

import json
from math import comb

from check import SIDE, require
from score import label, read
from worlds import initial, make, transition


def crosscheck():
    data = read("results")["paths"]
    index = {label(r): r for r in read("runs")}
    world = {w["id"]: w for w in make()}
    rows = []
    for p, q in zip(data[::2], data[1::2]):
        if not p["id"].startswith("n"):
            continue
        for path, alternative in ((p, q), (q, p)):
            if not (path["correct"] or path["wrong"]):
                continue
            k = path["id"]
            w = world[k]
            s = initial(w)
            for tag in ("S", path["arm"] + "1", path["arm"] + "2"):
                r = index[k + tag]
                s, _ = transition(w, s, r["delivered"]["submission"], r["role"])
            chosen = next(r for r in s["pool"] if r["id"] == path["decision"])
            require(
                not chosen["errors"],
                "check for existing contradictory observations first",
            )
            known = {(x, y) for x, y, z in s["observations"]}
            other = [
                (x, y, z)
                for b in alternative["batches"]
                for x, y, z in b["observed"]
                if (x, y) not in known
            ]
            hits = [
                (x, y) for x, y, z in other if int(chosen["bits"][SIDE * x + y]) != z
            ]
            errors = sum(x != y for x, y in zip(chosen["bits"], w["truth"]))
            left = SIDE * SIDE - len(known)
            probability = 1 - comb(left - errors, len(other)) / comb(left, len(other))
            rows.append(
                {
                    "id": k,
                    "arm": path["arm"],
                    "additional": len(other),
                    "wrong": bool(errors),
                    "contradictions": hits,
                    "randomExpected": probability,
                }
            )
    return rows


if __name__ == "__main__":
    print(json.dumps(crosscheck(), indent=2))
