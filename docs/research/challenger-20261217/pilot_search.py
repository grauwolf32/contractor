"""Count distinct and repeated branches in pilot p1's minimum-cover objective."""

import json
from collections import Counter
from pathlib import Path

from check import require


def counts(c):
    points = c["initial"]
    require(c["kind"] == "radius", "family")

    def dist(p, x, y):
        return abs(p[0] - x) + abs(p[1] - y)

    centers = [(i, j) for i in range(64) for j in range(64)]
    hyps = []
    for p in centers:
        lo = max(dist(p, x, y) for x, y, z in points if not z)
        hi = min(dist(p, x, y) for x, y, z in points if z)
        hyps.extend((p, t) for t in range(lo + 1, hi + 1))
    candidates = [hyps.index(((c["a"], c["b"]), cut)) for cut in c["cuts"]]
    lookup = [(i, j) for i in range(len(hyps)) for j in candidates if i != j]
    uncovered = (1 << len(lookup)) - 1
    patterns = {}
    for x, y in centers:
        if [x, y] in [q[:2] for q in points]:
            continue
        vs = [dist(p, x, y) >= t for p, t in hyps]
        mask = int(
            "".join("1" if vs[i] != vs[j] else "0" for i, j in reversed(lookup)), 2
        )
        patterns.setdefault(mask, (x, y))
    print(len(hyps), len(lookup), len(patterns))
    current = Counter([uncovered])
    for depth in range(1, 4):
        steps = Counter()
        for state, n in current.items():
            first = state & -state
            for pattern in patterns:
                if pattern & first:
                    steps[state & ~pattern] += n
        print(depth, sum(steps.values()), len(steps), steps[0])
        require(not steps[0], "no solution through depth three")
        current = steps
    best = []
    # Prune supersets of a stricter requirement only in this independent
    # feasibility check. The original enumeration did not perform this pruning.
    by_constraint = [
        sum(1 << j for j, mask in enumerate(patterns) if (mask >> i) & 1)
        for i in range(len(lookup))
    ]
    minimum = []
    for rule in sorted(set(by_constraint), key=int.bit_count):
        if not any((old & rule) == old for old in minimum):
            minimum.append(rule)
    print("nonredundant", len(minimum), [m.bit_count() for m in minimum[:8]])

    def possible(rules, budget):
        if not rules:
            return True
        if not budget:
            return False
        options = rules[0]
        while options:
            p = options & -options
            options -= p
            if possible([r for r in rules if not r & p], budget - 1):
                return True
        return False

    best_size = next(n for n in range(1, 9) if possible(minimum, n))
    require(best_size == 6, "minimum")
    print("best", best_size)
    fourth = sum(
        by_constraint[(state & -state).bit_length() - 1].bit_count() * n
        for state, n in steps.items()
    )
    require(fourth == 60225168, "depth four")
    print("fourth", fourth)
    while uncovered and len(best) < 8:
        choice = max(patterns, key=lambda m: (uncovered & m).bit_count())
        uncovered &= ~choice
        best.append(patterns[choice])
    require(not uncovered and len(best) == 7, "greedy solution")
    print(best, uncovered.bit_count())


if __name__ == "__main__":
    counts(json.loads(Path(__file__).with_name("cases.json").read_text())[0]["public"])
