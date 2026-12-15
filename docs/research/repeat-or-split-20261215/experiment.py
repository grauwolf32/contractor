"""Generate and freeze calibration, then evaluate the predeclared transfer panels."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from choice import COPY, STOP, choose, evaluate
from panel import (
    CAL,
    PANELS,
    POOLS,
    TEST,
    check,
    draw,
    fingerprint,
    pools,
    signature,
    stream,
)

ROOT = Path(__file__).parent.resolve()
GRID = {
    "main": {},
    "clean": {"p": 0},
    "low": {"p": 5},
    "high": {"p": 20},
    "fresh": {"c": 0},
    "dependent": {"c": 100},
    "hidden": {"r": 0},
    "visible": {"r": 100},
    "narrow": {"b": 0},
    "broad": {"b": 100},
    "discard": {"discard": True},
}
LEVELS = (*range(50, 91, 5), 93, 95, 97, 99)
FIELDS = (
    "n",
    "positive",
    "correct",
    "wrong",
    "outside",
    "abstain",
    "fixed",
    "recovered",
    "spoiled",
    "lost",
    "prevented",
    "changed",
    "cost",
    "old",
    "copied",
    "unseenCopy",
    "usedCopy",
    "admitted",
)
GROUPS = (
    "all",
    "d1",
    "d2",
    "d3",
    "tie",
    "localOnly",
    "noSplit",
    "missing",
    "unknownSource",
    "knownFresh",
    "knownCopy",
)


def save(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, indent=2) + "\n"


def manifest():
    versions = {
        f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest()
        for f in ("panel.py", "choice.py", "experiment.py", "PLAN.md")
    }
    structures = {}
    sets = {}
    for name, (n, k, _, _) in PANELS.items():
        raw, public = pools(name)
        keys = {signature(x, n, k) for x in raw}
        check(len({q.tobytes() for q in raw}) == POOLS, "duplicate pool")
        check(all(keys.isdisjoint(group) for group in sets.values()), "shared geometry")
        sets[name] = keys
        structures[name] = {
            "dimensions": PANELS[name],
            "pools": POOLS,
            "fingerprint": fingerprint(raw, public),
            "distinctSignaturesAtLeast": len(keys),
            "unknown": int((public == -1).sum()),
            "outside": int((public == -2).sum()),
        }
    return {"sources": versions, "structures": structures}


def observe(world, act, discard=False):
    # A paid request may deliver a known duplicate or an unsupported origin.
    # Neither a policy name nor the true source identity reaches the decision rule.
    n = world.observed.shape[1]
    old = (act >= 0) & (act < n)
    ignored = old & ((world.lineage == 1) | (discard & (world.lineage < 0)))
    question = np.where((act < 0) | ignored, STOP, act)
    answer = np.where(question < 0, -1, world.answers[np.arange(len(act)), question.clip(min=0)])
    return question, answer


def decisions(world, act, discard=False):
    q, a = observe(world, act, discard)
    return evaluate(world.forecasts, world.observed, world.k, q, a)


def calibrate():
    result = manifest()
    counts = {level: np.zeros(3, dtype=int) for level in LEVELS}
    for name in CAL:
        w = draw(name)
        acts, _ = choose(w.forecasts, w.observed, w.lineage, stream(name, 2))
        for arm in ("repeat", "new"):
            best, confidence, _ = decisions(w, acts[arm])
            for level in LEVELS:
                published = (best >= 0) & (confidence >= level / 100)
                counts[level] += [
                    (w.truth >= 0).sum(),
                    (published & (best == w.truth)).sum(),
                    published.sum(),
                ]
    grid = [
        {
            "level": level,
            "positive": int(n),
            "correct": int(t),
            "published": int(s),
            "eligible": bool(100 * t > 93 * s),
        }
        for level, (n, t, s) in counts.items()
    ]
    eligible = [row for row in grid if row["eligible"]]

    def order(row):
        precision = row["correct"] / max(1, row["published"])
        recall = row["correct"] / row["positive"]
        return (
            (recall, precision, -row["level"]) if eligible else (precision, recall, -row["level"])
        )

    result.update(
        grid=grid, level=max(eligible or grid, key=order)["level"], feasible=bool(eligible)
    )
    return result


def events(w, action, prior, choice, discard):
    true = w.truth >= 0
    good = true & (choice == w.truth)
    issued = choice >= 0
    before = true & (prior == w.truth)
    was_wrong = (prior >= 0) & ~before
    old = (action != STOP) & (action < w.observed.shape[1])
    copy = (action == COPY) | (old & w.copied)
    hidden = copy & (action != COPY) & (w.lineage < 0)
    admitted = observe(w, action, discard)[0] >= 0
    # Fixed = wrong to right, recovered = abstention to right.
    return np.column_stack(
        (
            np.ones_like(good),
            true,
            good,
            issued & ~good,
            issued & ~true,
            ~issued,
            was_wrong & good,
            (prior < 0) & good,
            before & issued & ~good,
            before & ~issued,
            was_wrong & ~issued,
            choice != prior,
            action != STOP,
            old,
            copy,
            hidden,
            admitted & copy,
            admitted,
        )
    ).astype(np.int32)


def totals(matrix):
    return dict(zip(FIELDS, map(int, matrix.sum(axis=0)), strict=True))


def run(name, cell, level, archive=None):
    options = GRID[cell].copy()
    discard = options.pop("discard", False)
    w = draw(name, **options)
    acts, signals = choose(w.forecasts, w.observed, w.lineage, stream(name, 2))
    n = w.observed.shape[1]
    active = signals["active"]
    masks = [
        np.ones(len(w.pool), dtype=bool),
        w.pool < 16,
        (w.pool >= 16) & (w.pool < 32),
        w.pool >= 32,
        signals["tie"],
        active & (signals["local"] >= 3) & (signals["global"] < 3),
        active & ~signals["split"],
        w.truth < 0,
        w.lineage < 0,
        w.lineage == 0,
        w.lineage == 1,
    ]
    check(
        all(np.array_equal(a != STOP, active) for key, a in acts.items() if key != "stop"),
        "unbalanced requests",
    )
    check(np.sum(acts["trusted"] < n) == np.sum(acts["shuffle"] < n), "unmatched mix")
    out = {
        "inputs": fingerprint(w.forecasts, w.observed, w.lineage),
        "tape": fingerprint(w.truth, w.answers, w.copied),
        "actions": fingerprint(*acts.values()),
    }
    # Reuse outcomes for routes selecting one of the two scored actions.
    grades = {}
    for key in ["stop", "repeat", "new", "random"]:
        best, confidence, simple = decisions(w, acts[key], discard)
        grades[key] = np.stack([np.where(confidence >= level / 100, best, -1), simple])
    grades["copy"] = grades["stop"]
    for key in acts.keys() - grades.keys():
        grades[key] = np.where(acts[key] == acts["repeat"], grades["repeat"], grades["new"])
    for j, gate in enumerate(("common", "simple")):
        scores = {}
        for arm, action in acts.items():
            body = events(w, action, grades["stop"][j], grades[arm][j], discard)
            if cell == "main":
                scores[arm] = {
                    group: totals(body[mask]) for group, mask in zip(GROUPS, masks, strict=True)
                }
                if archive is not None:
                    archive[name, gate, arm] = body.reshape(POOLS, -1, len(FIELDS)).sum(axis=1)
            else:
                scores[arm] = {"all": totals(body)}
        check(scores["copy"]["all"]["changed"] == 0, "copy added support")
        out[gate] = scores
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["freeze", "transfer", "check"])
    args = parser.parse_args()
    pin = calibrate()
    if args.phase == "freeze":
        print(save(pin), end="")
        return
    check(save(pin) == (ROOT / "freeze.json").read_text(), "calibration or protocol changed")
    archive = {}
    outcomes = {
        name: {cell: run(name, cell, pin["level"], archive) for cell in GRID} for name in TEST
    }
    by_pool = {":".join(key): v.tolist() for key, v in archive.items()}
    combined = (
        json.dumps(
            {"outcomes": outcomes, "fields": FIELDS, "byPool": by_pool},
            sort_keys=True,
            separators=(",", ":"),
        )
        .replace("},", "},\n")
        .replace("],", "],\n")
        + "\n"
    )
    if args.phase == "check":
        check((ROOT / "results.json").read_text() == combined, "result drift")
        print("Matched the panel, calibration, all paired actions and counts")
    else:
        print(combined, end="")


if __name__ == "__main__":
    main()
