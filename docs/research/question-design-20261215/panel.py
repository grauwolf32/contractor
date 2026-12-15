"""Finite neutral functions. Only the visible public description goes to the agents."""

from itertools import product
from random import Random

from choices import KEYS, digest, quality, require

DOMAIN = "a,b,c are independent integers from 0 to 5 inclusive. Inputs are ordered [a,b,c]. Exact integer arithmetic, // is floor division, % is remainder, ^ is bitwise XOR."
GRID = list(product(range(6), repeat=3))
SEEDS = [(0, 0, 0), (3, 3, 3)]
POOL = {
    "merge": [
        ("max(a,b)+c", lambda a, b, c: max(a, b) + c),
        ("max(b,c)+a", lambda a, b, c: max(b, c) + a),
        ("max(a,c)+b", lambda a, b, c: max(a, c) + b),
        ("min(a,b)+c", lambda a, b, c: min(a, b) + c),
        ("min(b,c)+a", lambda a, b, c: min(b, c) + a),
        ("min(a,c)+b", lambda a, b, c: min(a, c) + b),
        ("2*max(a,b,c)", lambda a, b, c: 2 * max(a, b, c)),
        ("2*min(a,b,c)", lambda a, b, c: 2 * min(a, b, c)),
    ],
    "tariff": [
        ("a+2 if b>c else a", lambda a, b, c: a + 2 if b > c else a),
        ("b+3 if a>c else b", lambda a, b, c: b + 3 if a > c else b),
        ("c+1 if a>b else c", lambda a, b, c: c + 1 if a > b else c),
        ("c+4 if b>a else c", lambda a, b, c: c + 4 if b > a else c),
        ("a+3 if c>b else a", lambda a, b, c: a + 3 if c > b else a),
        ("b+1 if c>a else b", lambda a, b, c: b + 1 if c > a else b),
        ("max(a,b,c)", max),
        ("min(a,b,c)", min),
    ],
    "average": [
        ("(2*a+b+c)//4", lambda a, b, c: (2 * a + b + c) // 4),
        ("(a+2*b+c)//4", lambda a, b, c: (a + 2 * b + c) // 4),
        ("(a+b+2*c)//4", lambda a, b, c: (a + b + 2 * c) // 4),
        ("(a+b+c+1)//3", lambda a, b, c: (a + b + c + 1) // 3),
        ("(a+b+1)//2", lambda a, b, c: (a + b + 1) // 2),
        ("(b+c)//2", lambda a, b, c: (b + c) // 2),
        ("(a+c+1)//2", lambda a, b, c: (a + c + 1) // 2),
        ("(a+b+c+2)//3", lambda a, b, c: (a + b + c + 2) // 3),
    ],
    "clock": [
        ("(a+2*b+c)%5", lambda a, b, c: (a + 2 * b + c) % 5),
        ("(2*a+b+c)%5", lambda a, b, c: (2 * a + b + c) % 5),
        ("(a+b+2*c)%5", lambda a, b, c: (a + b + 2 * c) % 5),
        ("(3*a+c)%5", lambda a, b, c: (3 * a + c) % 5),
        ("(3*b+a)%5", lambda a, b, c: (3 * b + a) % 5),
        ("(3*c+b)%5", lambda a, b, c: (3 * c + b) % 5),
        ("(2*a+2*b)%5", lambda a, b, c: (2 * a + 2 * b) % 5),
        ("(2*b+2*c)%5", lambda a, b, c: (2 * b + 2 * c) % 5),
    ],
    "stock": [
        ("max(0,a+b-c)", lambda a, b, c: max(0, a + b - c)),
        ("max(0,b+c-a)", lambda a, b, c: max(0, b + c - a)),
        ("max(0,c+a-b)", lambda a, b, c: max(0, c + a - b)),
        ("max(0,2*a-b)", lambda a, b, c: max(0, 2 * a - b)),
        ("max(0,2*b-c)", lambda a, b, c: max(0, 2 * b - c)),
        ("max(0,2*c-a)", lambda a, b, c: max(0, 2 * c - a)),
        ("min(a+b,c)", lambda a, b, c: min(a + b, c)),
        ("min(b+c,a)", lambda a, b, c: min(b + c, a)),
    ],
    "distance": [
        ("abs(a-b)", lambda a, b, c: abs(a - b)),
        ("abs(b-c)", lambda a, b, c: abs(b - c)),
        ("abs(a-c)", lambda a, b, c: abs(a - c)),
        ("max(a,b,c)-min(a,b,c)", lambda a, b, c: max(a, b, c) - min(a, b, c)),
        ("a ^ b", lambda a, b, c: a ^ b),
        ("b ^ c", lambda a, b, c: b ^ c),
        ("a ^ c", lambda a, b, c: a ^ c),
        ("abs(a-b)+abs(b-c)", lambda a, b, c: abs(a - b) + abs(b - c)),
    ],
}


def panel():
    # Order and labels use separate streams from the visible design and fixed menus.
    rng, labels, fixed = Random(4001), Random(4002), Random(4003)
    cases = {}
    ids = list(range(101, 125))
    rng.shuffle(ids)
    for f, rules in POOL.items():
        masks = [(0, 1, 3, 6), (1, 2, 4, 7), (0, 2, 5, 7), (3, 4, 5, 6)]
        targets = [0, 1, 2, 3]
        labels.shuffle(targets)
        for mask, t in zip(masks, targets, strict=True):
            versions = list(mask)
            rng.shuffle(versions)
            asked = fixed.sample([x for x in GRID if x not in SEEDS], 4)
            held = labels.choice([i for i in range(len(rules)) if i not in mask])
            # Uniform within-pool label without any dependence on menu quality.
            i = "u" + str(ids.pop())
            cases[i] = {
                "family": f,
                "versions": versions,
                "fixed": [list(x) for x in asked],
                "truth": KEYS[t] + "@1",
                "target": versions[t],
                "outside": held,
                "stress": mask == masks[0] and f in ("merge", "average", "stock"),
            }
    return cases


def row(case, x):
    rules = POOL[case["family"]]
    return {
        "input": list(x),
        "predictions": [rules[i][1](*x) for i in case["versions"]],
    }


def visible(case):
    rules = POOL[case["family"]]
    return {
        "domain": DOMAIN,
        "rules": [rules[i][0] for i in case["versions"]],
        "known": [[list(x), row(case, x)["predictions"][0]] for x in SEEDS],
    }


def reading(case, x):
    return POOL[case["family"]][case["target"]][1](*x)


def inspect_panel():
    profiles = set()
    for c in panel().values():
        rows = [row(c, x) for x in GRID]
        for x in SEEDS:
            require(
                set(row(c, x)["predictions"]) == {reading(c, x)}, "ambiguous prefix"
            )
        require(all(0 <= p < 16 for r in rows for p in r["predictions"]), "vocabulary")
        require(len(set(zip(*(r["predictions"] for r in rows)))) == 4, "duplicates")
        require(max(quality(r)[0] for r in rows) > 0, "unidentifiable")
        profiles.add(digest(sorted(r["predictions"] for r in rows)))
    return len(profiles)


if __name__ == "__main__":
    print("Designs checked", len(panel()), inspect_panel())
