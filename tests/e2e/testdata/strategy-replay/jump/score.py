"""Paired forecasts are immutable before labels are requested for a block."""

from __future__ import annotations

from collections import defaultdict
from math import fsum, isfinite
from statistics import mean

from kit.contract import require

from .runner import encode, sha

EPS = 1e-8


def compare(rows):
    """Use one denominator per date. Missing outcomes never mean negative."""
    sums = defaultdict(list)
    for row in rows:
        if row["y"] is not None:
            sums[row["day"]].append(row)
    require(sums, "no known outcomes")
    keys = sorted(rows[0]["p"])
    daily = {}
    for day, group in sorted(sums.items()):
        loss = {
            k: fsum((r["p"][k] - r["y"]) ** 2 for r in group) / len(group) for k in keys
        }
        daily[day] = {
            "n": len(group),
            "brier": loss,
            "gain": {k: x - loss["full"] for k, x in loss.items() if k != "full"},
        }
    brier = {k: mean(d["brier"][k] for d in daily.values()) for k in keys}
    known = [r["y"] for r in rows if r["y"] is not None]
    return {
        "rows": len(rows),
        "known": len(known),
        "events": sum(known),
        "rate": mean(known),
        "dates": len(daily),
        "byDate": daily,
        "brier": brier,
        "increment": brier["joint"] - brier["full"],
        "passes": len(set(known)) == 2
        and all(
            brier[k] - brier["full"] > EPS
            for k in keys
            if k == "frequency" or k.startswith("single")
        ),
    }


def select(scores, pool):
    passed = [k for k, v in scores.items() if v["passes"] and not v.get("duplicateOf")]
    if not passed:
        return None
    best = min(scores[k]["brier"]["full"] for k in passed)
    tied = [k for k in passed if scores[k]["brier"]["full"] <= best + EPS]

    def order(k):
        p = pool[k]["proposal"]
        return len(p["components"]) + len(p["joint"]), list(pool).index(k)

    return min(tied, key=order)


def validate_probabilities(values, k, count):
    require(
        type(values) is dict
        and set(values)
        == {"full", "joint", "frequency", *(f"single{i + 1}" for i in range(k))},
        "missing controls",
    )
    require(
        all(
            type(row) is list
            and len(row) == count
            and all(
                type(x) in (float, int) and isfinite(x) and 0 <= x <= 1 for x in row
            )
            for row in values.values()
        ),
        "missing forecasts",
    )


class Evaluator:
    def __init__(self, panel, computer, save):
        self.panel = panel
        self.computer = computer
        self.save = save
        self.cache = {}
        self.last = 0

    def _forecast(self, name, candidate, block, *, replay=False):
        train, labels, test, keys = [], [], [], []
        cache = {} if replay else self.cache.setdefault(name, {})
        for b in range(block + 1):
            for i in self.panel.dates(b):
                if i not in cache:
                    w = self.panel.window(i)
                    cache[i] = self.computer.features(candidate, w) if w else {}
                for s, x in sorted(cache[i].items()):
                    if b == block:
                        keys.append((i, s))
                        test.append(x)
                    else:
                        y = self.panel.outcome(i, s)
                        if y is not None:
                            train.append(x)
                            labels.append(y)
        require(keys and set(labels) == {0, 1}, "empty block or single training class")
        k = len(candidate["proposal"]["components"])
        probs = self.computer.estimate(
            {"train": train, "labels": labels, "components": k, "test": test}
        )
        validate_probabilities(probs, k, len(keys))
        return {
            "source": candidate["digest"],
            "matrix": sha(encode(cache)),
            "trainingRows": len(labels),
            "trainingEvents": sum(labels),
            "rows": [
                {
                    "day": self.panel.days[i],
                    "symbol": s,
                    "p": {m: ps[j] for m, ps in probs.items()},
                }
                for j, (i, s) in enumerate(keys)
            ],
        }

    def measure(self, block, pool):
        require(
            block == self.last + 1
            and 1 <= block <= 4
            and 0 < len(pool) <= 6
            and (block != 4 or len(pool) == 1),
            "unexpected release",
        )
        self.last = block
        self.save(f"pool-{block}", {k: v["digest"] for k, v in pool.items()})
        forecasts = {k: self._forecast(k, v, block) for k, v in pool.items()}
        first = next(iter(forecasts.values()))
        keys = [(r["day"], r["symbol"]) for r in first["rows"]]
        for forecast in forecasts.values():
            require(
                [(r["day"], r["symbol"]) for r in forecast["rows"]] == keys,
                "different eligibility",
            )
        self.save(f"forecast-{block}", forecasts)
        # One lookup for every distinct fact, shared across all versions.
        facts = {
            (day, s): self.panel.outcome(self.panel.days.index(day), s)
            for day, s in keys
        }
        rows = {}
        scores = {}
        seen = {}
        for name, f in forecasts.items():
            rows[name] = [dict(r, y=facts[r["day"], r["symbol"]]) for r in f["rows"]]
            score = compare(rows[name])
            if f["matrix"] in seen:
                score["duplicateOf"] = seen[f["matrix"]]
            else:
                seen[f["matrix"]] = name
            if block == 4:
                halves = [
                    compare(
                        [r for r in rows[name] if (r["day"] < "2026-07-01") == early]
                    )
                    for early in (True, False)
                ]
                score["halves"] = halves
                score["stable"] = score["passes"] and all(h["passes"] for h in halves)
            scores[name] = score
        observation = {
            "rows": rows,
            "scores": scores,
            "forecastDigest": sha(encode(forecasts)),
        }
        self.save(f"observed-{block}", observation)
        return forecasts, observation

    def replay(self, key, candidate, original):
        require(self.last == 3, "replay only after selection")
        repeat = self._forecast(key, candidate, 3, replay=True)
        self.save("replay", repeat)
        require(encode(original) == encode(repeat), "clean replay mismatch")
