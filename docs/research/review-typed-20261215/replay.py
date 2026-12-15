"""From the repository root run runtime/.venv/bin/python -B docs/research/review-typed-20261215/replay.py."""

import argparse
import hashlib
import json
from collections import Counter
from contextlib import nullcontext
from fractions import Fraction
from statistics import median

from history import history
from model import decision, sensitivity, stress, summary
from panel import CAL, CODES, NAMES, TRANSFER, blocks
from views import HERE, claims, digest, pack, project, require


def mask(bits):
    return sum(int(bit) << i for i, bit in enumerate(bits))


def as_case(block, views):
    # Decode the forecasts from actual values, not from the generator's truth bit.
    controls = [views[state][0] for state in block["views"].values()]
    require(pack(controls[2]) == pack(controls[3]), "unpaired control")
    require(
        pack(views[block["views"]["noise"]][1]) == pack(views[block["views"]["missing"]][1]),
        "unpaired treatment",
    )
    disputed = controls[2]
    true = pack(CODES[block["encoding"]][1])
    columns = tuple(
        mask(pack(q["predictions"][name]["value"]) == true for q in disputed["checks"])
        for name in NAMES
    )
    seventh = tuple(pack(block["fresh"]["predictions"][name]) == true for name in NAMES)
    for condition, view in zip(block["views"], controls, strict=True):
        observed = {a["id"]: pack(a["observed"]) == true for a in view["observations"]}
        ys = mask(observed[q["id"]] for q in view["checks"])
        leader, action = decision(columns, ys)
        require(leader is not None, "no nearest rule on pilot")
        target = f"{NAMES[leader]}@{leader + 1}"
        require(target == block["truth"]["clean"], "nearest key")
        require(
            action == ("clean" if condition in ("clean", "shared") else block["position"]),
            "conflict position",
        )
        statuses = [
            row["cells"][view["evidenceTable"]["versions"].index(target)]
            for row in view["evidenceTable"]["rows"]
        ]
        require(
            statuses == ["conflict" if action == i else "match" for i in range(6)],
            "decision/view disagreement",
        )
    return columns, seventh, leader, block["position"]


def run_family(name, output):
    tasks = list(blocks(name))
    pairs = []
    for block in tasks:
        for state in block["states"].values():
            ref = {"namespace": "inputs", "name": "state", "revision": "rev_" + digest(state)[7:39]}
            pairs.append((ref, pack(state)))
    stream = project(pairs)
    cases = Counter()
    counts = Counter()
    size = [[], []]
    coverage = Counter()
    frozen = hashlib.sha256()
    per_code = {}
    for task in tasks:
        line = pack(task) + b"\n"
        frozen.update(line)
        if output:
            output.write(line)
        views = {mode: next(stream) for mode in task["states"]}
        for control, treatment, _ in views.values():
            for i, view in enumerate((control, treatment)):
                size[i].append(len(pack(view)))
            for row in treatment["rows"]:
                counts.update(cell["status"] for cell in row["forecasts"].values())
        case = as_case(task, views)
        cases[case] += 1
        per_code.setdefault(task["encoding"], Counter())[case] += 1
        key = task["truth"]["clean"]
        index = views["disputed"][0]["evidenceTable"]["versions"].index(key)
        coverage[task["position"], index, task["encoding"], case[2]] += 1
        probe = views["partial"][1]
        invalid = claims(probe, key, [("q1", "match"), ("q2", "match"), ("q6", "match")])
        require(
            [x["actual"] for x in invalid["errors"]] == ["unknown", "outside", "unmeasured"],
            "invalid support",
        )
    require(
        next(stream, None) is None
        and len(coverage) == len(tasks) == 384
        and set(coverage.values()) == {1},
        "coverage",
    )
    require(
        all(v == per_code["number"] for v in per_code.values()),
        "encoding changed semantics",
    )
    sizes = [{"total": sum(v), "median": median(v), "max": max(v)} for v in size]
    return cases, {
        "digest": "sha256:" + frozen.hexdigest(),
        "blocks": len(tasks),
        "states": len(pairs),
        "cells": counts,
        "control": sizes[0],
        "typed": sizes[1],
        "arms": summary(cases),
        "stress": stress(cases),
    }


def report(names, output):
    summaries = {}
    groups = {}
    for family in names:
        groups[family], summaries[family] = run_family(family, output)
    cases = sum(groups.values(), Counter())
    return {
        "families": summaries,
        "combined": summary(cases),
        "stress": stress(cases),
        "sensitivity": sensitivity(cases),
        "omit": {name: summary(cases - group) for name, group in groups.items()},
    }


def encode(x):
    if isinstance(x, Fraction):
        return x.numerator if x.denominator == 1 else str(x)
    raise TypeError(type(x))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument(
        "--panel", help="Optional local answer-bearing JSONL for offline analysis only"
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    require(decision((0, 3), 1) == (None, "tie"), "near tie")
    results = {
        "history": history(),
        "sources": {
            p.name: digest(p.read_text())
            for p in sorted(HERE.iterdir())
            if p.suffix in (".go", ".py") or p.name == "PLAN.md"
        },
    }
    with open(args.panel, "xb") if args.panel else nullcontext() as output:
        results["calibration"] = report(CAL, output)
        for name, limit in zip(CAL, [7432736, 7528896], strict=True):
            require(
                results["calibration"]["families"][name]["typed"]["total"] < limit, "compactness"
            )
        if not args.calibrate:
            results["transfer"] = report(TRANSFER, output)
    raw = json.dumps(results, ensure_ascii=False, sort_keys=True, default=encode, indent=2) + "\n"
    if args.check:
        require(raw == (HERE / "results.json").read_text(), "replay differs")
        print(
            "G36 pins, G37 panel, reconstructions, exact action scores and source hashes verified"
        )
    else:
        print(raw, end="")


if __name__ == "__main__":
    main()
