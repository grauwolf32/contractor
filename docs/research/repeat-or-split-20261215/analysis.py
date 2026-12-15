"""Prespecified paired comparisons and a separate post hoc upper bound."""

import json

import numpy as np
from choice import choose
from experiment import ROOT, decisions, save
from panel import TEST, check, draw, stream


def rates(x):
    # Last dimension: n, positives, correct, wrong, ...
    return np.stack((x[..., 2] / x[..., 1], x[..., 2] / (x[..., 2] + x[..., 3])), axis=-1) * 100


def paired(rows):
    names = sorted({key.split(":")[-1] for key in rows})
    rng = np.random.default_rng(391216)
    # Pairs keep the same weights across all strategies. Resample whole pools
    # within each of 4 families x 3 difficulty groups.
    draws = rng.integers(16, size=(2000, 12, 16)) + np.arange(12)[None, :, None] * 16
    draws = draws.reshape(2000, 192)
    report = {}
    for gate in ("common", "simple"):
        vectors = {name: np.asarray([rows[f"{f}:{gate}:{name}"] for f in TEST]) for name in names}
        averages = {}
        intervals = {}
        for name, x in vectors.items():
            family = x.sum(axis=1)
            totals = family.sum(axis=0)
            rp = rates(family)
            averages[name] = {
                "micro": rates(totals).tolist(),
                "macro": rp.mean(axis=0).tolist(),
                "omit": {f: rates(totals - family[j]).tolist() for j, f in enumerate(TEST)},
                "familiesPassed": int(((rp[:, 0] > 80) & (rp[:, 1] > 93)).sum()),
            }
            intervals[name] = rates(x[:, :, :4].reshape(192, 4)[draws].sum(axis=1))
        differences = {}
        for a, b in (
            ("trusted", "repeat"),
            ("trusted", "new"),
            ("trusted", "shuffle"),
            ("local", "global"),
        ):
            delta = intervals[a] - intervals[b]
            differences[a + "-" + b] = {
                "delta": (np.array(averages[a]["micro"]) - averages[b]["micro"]).tolist(),
                "bounds95": np.quantile(delta, [0.025, 0.975], axis=0).tolist(),
                "family": (rates(vectors[a].sum(axis=1)) - rates(vectors[b].sum(axis=1))).tolist(),
            }
        report[gate] = {"panel": averages, "pairs": differences}
    return report


def ceiling(name, level):
    # Diagnostic using hidden labels and all potential observations. NOT a policy.
    w = draw(name)
    acts, info = choose(w.forecasts, w.observed, w.lineage, stream(name, 2))
    present = w.truth >= 0
    before = np.zeros(len(present), dtype=bool)
    by_kind = {}
    intersections = {}
    groups = {}
    for value, label in ((0, "fresh"), (1, "copy"), (-1, "hidden")):
        for near, scope in ((True, "close"), (False, "apart")):
            groups[f"{label}-{scope}"] = (
                info["active"] & (w.lineage == value) & ((info["local"] < 3) == near)
            )
    for tag, a in acts.items():
        key, p, _ = decisions(w, a)
        right = present & (key == w.truth)
        passed = right & (p >= level / 100)
        by_kind[tag] = {
            "correct": int(passed.sum()),
            "below": int((right & ~passed).sum()),
            "tie": int((present & (key < 0)).sum()),
            "wrongLeader": int((present & (key >= 0) & ~right).sum()),
        }
        if tag in ("new", "repeat", "source", "stop"):
            intersections[tag] = {}
            check(sum(int(g.sum()) for g in groups.values()) == int(info["active"].sum()), "strata")
            for label, g in groups.items():
                intersections[tag][label] = {
                    "n": int(g.sum()),
                    "positive": int((g & present).sum()),
                    "correct": int((g & passed).sum()),
                    "published": int((g & (key >= 0) & (p >= level / 100)).sum()),
                }
        if tag == "stop":
            before = passed
    possible = before.copy()
    top_possible = before.copy()
    all_paths = before.copy()
    for j in range(w.forecasts.shape[1]):
        choice = np.full(len(present), j)
        key, p, _ = decisions(w, choice)
        right = present & (key == w.truth)
        passed = right & (p >= level / 100)
        possible |= info["active"] & passed
        top_possible |= info["active"] & right
        all_paths |= passed
    check(all(v["correct"] <= int(possible.sum()) for v in by_kind.values()), "oracle")
    return {
        "positive": int(present.sum()),
        "attainable": int(possible.sum()),
        "anyTrigger": int(all_paths.sum()),
        "canLeadAfter": int(top_possible.sum()),
        "byAction": by_kind,
        "activeByLineage": intersections,
    }


def analyse():
    data = json.loads((ROOT / "results.json").read_text())
    threshold = json.loads((ROOT / "freeze.json").read_text())["level"]
    for raw, values in data["byPool"].items():
        name, gate, arm = raw.split(":")
        total = dict(zip(data["fields"], np.sum(values, axis=0).tolist(), strict=True))
        check(total == data["outcomes"][name]["main"][gate][arm]["all"], "pool total")
    result = paired(data["byPool"])
    result["retrospective"] = {name: ceiling(name, threshold) for name in TEST}
    return result


if __name__ == "__main__":
    print(save(analyse()), end="")
