"""Cross-check G37 without the policy scorer, rates formula, or orbit-size formula."""

import json
from collections import Counter
from fractions import Fraction
from itertools import permutations
from math import comb

from matrices import HERE, distance, groups, require, words


def enumerate_target(rules):
    # For each true six-bit output, integrate every delivered vector and both fresh answers.
    # Units per parent: 180 in-pool and 60 outside, then 10**6 initial and 10 repeat draws.
    mass = Counter({r: 180 for r in rules})
    for r in rules:
        alternatives = {r ^ (1 << i) for i in range(6)} - set(rules)
        for hidden in alternatives:
            mass[hidden] += 60 // len(alternatives)
    totals = Counter()
    for seen in range(64):
        if seen in rules:
            picks = {seen: 10}
            index = None
        else:
            repairs = [i for i in range(6) if (seen ^ (1 << i)) in rules]
            if len(repairs) != 1:
                continue
            index = repairs[0]
            picks = {}
        for truth, count in mass.items():
            w = count * 9 ** (6 - (seen ^ truth).bit_count())
            if index is not None:
                totals["checks"] += w * 10
                picks = Counter()
                for error, weight in [(0, 9), (1, 1)]:
                    value = ((truth >> index) & 1) ^ error
                    reread = (seen & ~(1 << index)) | (value << index)
                    if reread in rules:
                        picks[reread] += weight
            for key, frequency in picks.items():
                totals["correct" if key == truth else "wrong"] += frequency * w
    return totals


def verify():
    data = json.loads((HERE / "results.json").read_bytes())
    summary = Counter()
    for rows, expected in groups().items():
        # Construct the distinct sets obtained by permuting questions and flipping output labels.
        orbit = {
            tuple(sorted(k ^ flips for k in w))
            for p in set(permutations(rows))
            for w in [words(p)]
            for flips in range(64)
        }
        require(len(orbit) == expected, "orbit size")
        rules = words(rows)
        counts = enumerate_target(rules)
        t, w = counts["correct"], counts["wrong"]
        passed = 5 * t > 4 * 720 * 10**7 and 7 * t > 93 * w
        require(passed == (distance(rules) >= 3), "distance condition")
        for unit, weight in (("classes", 1), ("sets", len(orbit))):
            for d in ("all", str(distance(rules))):
                summary[unit, d, "n"] += weight
                for field in ("correct", "wrong", "checks"):
                    summary[unit, d, field] += counts[field] * weight
    require(summary["sets", "all", "n"] == comb(64, 4), "incomplete census")
    for unit in ("classes", "sets"):
        for d, row in data[unit].items():
            for field in ("correct", "wrong", "checks"):
                rate = Fraction(summary[unit, d, field], summary[unit, d, "n"] * 960 * 10**7)
                require(rate == Fraction(row["ratesPerTask"]["target"][field]), field)
    print(
        "All 103 classes, 635376 sets, 30 weighted rates and individual threshold outcomes agree."
    )


if __name__ == "__main__":
    verify()
