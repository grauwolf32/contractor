"""Replay a small immutable ledger before ranking any proposal."""
from collections import Counter
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from statistics import mean

from panels import PANELS, digest, outcome, rng, save

RULES = ("equal", "identity", "group", "discount")


@dataclass(frozen=True)
class Reading:
    key: str
    group: str
    revision: int
    forecast: tuple
    value: int | None
    via: str
    replaces: int | None = None
    possible_copy: bool = False


def reconcile(rows):
    if not 1 <= len(rows) <= 16:
        raise ValueError("history length")
    active = {}
    seen = set()
    gaps = []
    size = len(rows[0].forecast)
    for r in rows:
        if (not r.key or not r.group or max(len(r.key), len(r.group)) > 48
                or type(r.revision) is not int or r.revision < 1 or r.revision > 16
                or len(r.forecast) != size or not 2 <= size <= 4
                or any(type(x) is not int or x not in (0, 1) for x in r.forecast)
                or r.via not in ("summary", "original", "fact", "evidence", "planned", "required", "inconclusive")):
            raise ValueError("invalid row")
        if r.via == "required":
            raise FileNotFoundError("required pin unavailable")
        if r.via in ("planned", "inconclusive"):
            if r.value is not None or r.replaces is not None:
                raise ValueError("invalid gap")
            gaps.append((r.key, r.via))
            continue
        if type(r.value) is not int or r.value not in (0, 1):
            raise ValueError("missing observation")
        prev = active.get(r.key)
        if prev:
            if (r.group, r.forecast, r.possible_copy) != (prev.group, prev.forecast, prev.possible_copy):
                raise ValueError("conflicting provenance")
            if r.revision == prev.revision and r.value == prev.value and prev.replaces == r.replaces:
                continue
            if (r.via != "original" or r.replaces != prev.revision or
                    r.revision <= prev.revision or (r.key, r.revision) in seen):
                raise ValueError("unverified replacement")
        elif r.replaces is not None:
            raise ValueError("missing predecessor")
        seen.add((r.key, r.revision))
        active[r.key] = r
    if len(active) > 8:
        raise ValueError("projection length")
    return tuple(active[k] for k in sorted(active)), tuple(gaps)


def score(rows, arm):
    active, _ = reconcile(rows)
    groups = Counter(r.group for r in active)
    repeats = Counter((r.key, r.revision) for r in rows)
    costs = [Fraction()] * len(rows[0].forecast)
    for r in active:
        w = {"equal": repeats[r.key, r.revision], "identity": 1,
             "group": Fraction(1, groups[r.group]),
             "discount": Fraction(1, groups[r.group] * (1 + r.possible_copy))}[arm]
        for i, x in enumerate(r.forecast):
            costs[i] += w * (x != r.value)
    best, second = sorted(costs)[:2]
    return (costs.index(best) if best < second else None, min(3, int(second - best)))


def histories(name, level, i):
    g = rng("origin", name, level, i)
    truth = g.randrange(4)
    forecasts = [(0, 0, 1, 1), (0, 1, 0, 1), (0, 1, 1, 0)]
    rows = []
    original = 0
    for j in range(5):
        common = j < 3 and level != "independent"
        pred = forecasts[0 if common else (j + i) % 3]
        group = "a" if common and level == "shared" else f"g{j}"
        value = pred[truth] ^ (g.random() < (0.25 if name == "transfer" else 0.15))
        if j == 0:
            original = value
        suspect = common and j > 0 and level == "unknown"
        rows.append(Reading(f"k{j}", group, 1, pred, original if common else value,
                            "summary", possible_copy=suspect))
    rows[0] = replace(rows[0], value=original ^ int(g.random() < .32))
    rows.extend([replace(rows[0], via="fact"), replace(rows[0], via="evidence")])
    before = tuple(rows)
    rows.append(replace(rows[0], revision=2, via="original", replaces=1, value=original))
    return before, tuple(rows), truth


def run():
    output = {}
    for level in ("independent", "shared", "unknown"):
        fit = {k: Counter() for k in RULES}
        for name in PANELS:
            data = [histories(name, level, i) for i in range(32)]
            cell = {}
            for k in RULES:
                codes, previous, gaps = [], [], []
                for a, b, truth in data:
                    choice, gap = score(b, k)
                    previous.append(outcome(score(a, k)[0], truth))
                    codes.append(outcome(choice, truth))
                    gaps.append(gap)
                    if name == "calibration" and choice is not None:
                        fit[k][gap, "total"] += 1
                        fit[k][gap, "correct"] += int(choice == truth)
                prob = [(1 + fit[k][i, "correct"]) / (2 + fit[k][i, "total"]) for i in range(4)]
                squared = [(prob[g] - (y == "C"))**2 for g, y in zip(gaps, codes) if y != "A"]
                cell[k] = {"before": "".join(previous), "after": "".join(codes), "bin": gaps,
                           "p": prob, "brier": mean(squared) if squared else None}
            output[name + "-" + level] = {"arms": cell, "ledger": digest(str(data)), "cost": 32*6}
    return output


if __name__ == "__main__":
    save("origin", run(), Path(__file__))
