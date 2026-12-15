"""Structural sensitivity analysis after G37. No further fitting or LLM calls."""

import json
import sys
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, combinations_with_replacement, permutations
from math import factorial, prod
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from model import distribution, metrics
from panel import CAL, TRANSFER, sample
from views import require


def normalize(row, order):
    value = sum(((row >> i) & 1) << j for j, i in enumerate(order))
    return min(value, 15 - value)


PERMS = [[normalize(row, order) for row in range(16)] for order in permutations(range(4))]


def canonical(rows):
    return min(tuple(sorted(perm[r] for r in rows)) for perm in PERMS)


def words(rows):
    return tuple(sum(((r >> j) & 1) << i for i, r in enumerate(rows)) for j in range(4))


def distance(rules):
    return min((a ^ b).bit_count() for a, b in combinations(rules, 2))


def groups():
    # Flip output labels separately on each input to make one named rule identically zero.
    labeled = Counter()
    for rows in combinations_with_replacement(range(8), 6):
        if len(set(words(rows))) == 4:
            labeled[canonical(rows)] += factorial(6) // prod(
                factorial(k) for k in Counter(rows).values()
            )
    require(sum(labeled.values()) == 63 * 62 * 61, "ordered distinct normalized rules")
    require(all((n * 64) % 24 == 0 for n in labeled.values()), "nonintegral orbit")
    sizes = {rows: n * 64 // 24 for rows, n in labeled.items()}
    # A second, direct count has no factoring by permutations.
    direct = Counter(distance(w) for w in combinations(range(64), 4))
    counted = Counter()
    for rows, size in sizes.items():
        counted[distance(words(rows))] += size
    require(direct == counted, "direct distance distribution")
    return sizes


def evaluate(rows):
    rules = words(rows)
    cases = {}
    for i, rule in enumerate(rules):
        available = [j for j in range(6) if (rule ^ (1 << j)) not in rules]
        # 60 is divisible by all possible counts (3..6). Each parent has the same mass.
        for pos in available:
            cases[rules, (False,) * 4, i, pos] = 60 // len(available)
    events = distribution(cases, F(1, 10))
    require(sum(events.values()) == 960, "unbalanced parents")
    return events


def report():
    sizes = groups()
    panel = {}
    for name in CAL + TRANSFER:
        rows = [sum(v << j for j, v in enumerate(r.values())) for _, r in sample(name)[0]]
        key = canonical(rows)
        require(key in sizes, "unknown geometry")
        panel[name] = "".join(map(str, key))
    totals = {}
    for rows, size in sizes.items():
        events = evaluate(rows)
        passed = metrics(events)["target"]["passes"]
        for d in ["all", str(distance(words(rows)))]:
            for weighting, weight in [("classes", 1), ("sets", size)]:
                cell = totals.setdefault((weighting, d), [0, 0, Counter()])
                cell[0] += weight
                cell[1] += weight * passed
                for item, mass in events.items():
                    cell[2][item] += mass * weight
    out = {"equivalence": panel, "classes": {}, "sets": {}}
    for (weighting, d), (n, passed, counts) in sorted(totals.items()):
        table = metrics(counts)
        arms = {}
        for arm in ("exact", "nearest", "copy", "random", "target"):
            row = table[arm]
            arms[arm] = {k: str(row[k]) for k in ("R", "P")}
            for k in ("correct", "wrong", "checks", "outside", "miss", "withheld"):
                arms[arm][k] = str(F(row[k], row["n"]))
        out[weighting][d] = {"count": n, "passBothTarget": passed, "ratesPerTask": arms}
    return out


if __name__ == "__main__":
    print(json.dumps(report(), ensure_ascii=False, indent=2))
