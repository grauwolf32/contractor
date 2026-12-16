"""Private-to-grader generators. Only the two strings returned in a row are sent."""

import json
import random
import runpy
from itertools import combinations, permutations

from design import HERE, source

make = runpy.run_path(str(HERE.parent / "long-reading-20261216" / "documents.py"))[
    "make"
]
FAMILIES = ("route", "grants", "order", "ballot")


def check(valid, msg):
    if not valid:
        raise ValueError(msg)


def optimal(scores, rank):
    if len(scores) < 2:
        return {}
    best = min(scores.values())
    return {path[rank]: [path, best] for path, v in sorted(scores.items()) if v == best}


def route(rng, n):
    nodes = "ABCDEFGH"[:n]
    names = "Z" + nodes
    dist = {a: {b: rng.randint(2, 19) for b in names if b != a} for a in names}
    a, b, c, d = rng.sample(nodes, 4)
    goal = "Which gallery is visited third on the least expensive tour? Give only the single gallery letter if all optimal tours agree. Otherwise leave it open."
    parts = [
        f"The gallery tour starts at depot Z, visits each gallery in {nodes} exactly once and then returns to Z. Include both depot legs. Use the sum of directed costs, without shortcuts or revisits. Any minimum-cost tour is allowed.",
        f"The tour card requires gallery {a} to be visited before {b}. Galleries {c} and {d} may not be consecutive in either order. These are the only route constraints.",
    ]
    for x in names:
        parts.append(
            f"Gallery transfer table. Outgoing costs from {x} to each destination, in points: "
            + ", ".join(f"{y} {v}" for y, v in dist[x].items())
            + ". Reverse journeys are priced separately."
        )
    cost = {}
    for path in permutations(nodes):
        if path.index(a) < path.index(b) and abs(path.index(c) - path.index(d)) > 1:
            cost["".join(path)] = sum(
                dist[x][y] for x, y in zip(("Z",) + path, path + ("Z",), strict=True)
            )
    return (
        goal,
        parts,
        optimal(cost, 2),
        {"nodes": nodes, "dist": dist, "rule": a + b + c + d},
    )


def grants(rng, n):
    names = "ABCDEFGHIJKLMN"[: n + 5]
    sizes = rng.sample(range(3, len(names) + 5), len(names))
    costs = {
        x: [v, rng.randint(1, 8), rng.randint(7, 28)]
        for x, v in zip(names, sizes, strict=True)
    }
    cap = 4 * sum(sizes) // len(sizes)
    pairs = ["".join(p) for p in combinations(names, 2)]
    rng.shuffle(pairs)
    adjust = {p: rng.choice([-11, -7, 8, 10, 12, 16]) for p in pairs[:8]}
    goal = "Which single project consumes the most cash among the four actually funded? Give its one-letter code only if the answer is the same in all optimal selections. Otherwise leave open."
    parts = [
        f"Arts grants, candidates {names}. Select exactly four distinct projects, costing at most {cap} cash and at most 18 staff days in total. The objective is the greatest combined merit after all applicable pair adjustments. Any maximizing feasible selection can be adopted.",
        "Grant adjustments affect merit only. Apply each listed adjustment once whenever both projects in the pair are selected. Multiple adjustments on one project stack. The cost and days do not change.",
    ]
    for i in range(0, len(names), 2):
        parts.append(
            "Grant ledger. "
            + " ".join(
                f"{x} costs {costs[x][0]} cash, needs {costs[x][1]} days and has {costs[x][2]} merit."
                for x in names[i : i + 2]
            )
        )
    for i in (0, 4):
        parts.append(
            "Signed joint merit adjustments. "
            + ", ".join(f"{x} {v:+d}" for x, v in list(adjust.items())[i : i + 4])
            + "."
        )
    score = {}
    for p in combinations(names, 4):
        if sum(costs[x][0] for x in p) <= cap and sum(costs[x][1] for x in p) <= 18:
            val = sum(costs[x][2] for x in p) + sum(
                v for xy, v in adjust.items() if set(xy) <= set(p)
            )
            score["".join(sorted(p, key=lambda x: -costs[x][0]))] = -val
    return (
        goal,
        parts,
        optimal(score, 0),
        {"costs": costs, "cap": cap, "adjust": adjust},
    )


def order(rng, n):
    names = "ABCDEFGHI"[: n + 1]
    goal = "Which exhibit occupies the fourth slot? Give its single letter only if all arrangements satisfying the catalogue agree. Otherwise leave it open."
    cards = []
    parts = [
        f"Exhibition register. The exhibits {names} occupy consecutive slots 1 through {len(names)}, each once. Every signed constraint card below is binding. No other restrictions or preferences apply. A difference of one in slot numbers means adjacent."
    ]
    for j in range(10):
        a, b, c, d = rng.sample(names, 4)
        mode = rng.randrange(3)
        cards.append((a + b + c + d, mode))
        claim = [
            f"{c} is earlier than {d}",
            f"{c} and {d} are adjacent",
            f"{c} and {d} are two slots apart in either direction",
        ][mode]
        parts.append(
            f"Signed constraint card {j + 1}. Exactly one of these statements holds: ({a} is earlier than {b}) or ({claim}). They cannot both hold."
        )
    answers = {}
    for p in permutations(names):
        for (a, b, c, d), m in cards:
            if (p.index(a) < p.index(b)) == (
                p.index(c) < p.index(d) if m == 0 else abs(p.index(c) - p.index(d)) == m
            ):
                break
        else:
            answers[p[3]] = ["".join(p), 0]
    return goal, parts, answers, {"names": names, "cards": cards}


def ballot(rng, n):
    names = "ABCDEFGHI"[: n + 1]
    rows = [
        ["".join(rng.sample(names, rng.randint(3, len(names)))), rng.randint(3, 18)]
        for _ in range(15)
    ]
    goal = "Which design wins the binding ballot? Give just the winning letter if every permitted tie resolution gives the same winner. Otherwise leave open."
    parts = [
        f"Binding ballot, designs {names}. A row gives a number of identical ballots and a string in descending preference order, best first. Count every batch once. Every ballot counts for its first remaining design. A ballot with no remaining choice is exhausted.",
        "A design wins immediately with strictly over half the non-exhausted votes. Otherwise eliminate exactly one remaining design with fewest votes, including zero. If tied, any one tied for last can be eliminated, with a fresh choice at each such round. Reassign ballots and repeat.",
    ]
    for i in range(0, 15, 2):
        parts.append(
            f"Binding ballot batch {1 + i // 2}. "
            + " ".join(f"{k} ballots rank {s}." for s, k in rows[i : i + 2])
        )
    winners = {}

    def vote(live, path):
        counts = dict.fromkeys(live, 0)
        for ranking, k in rows:
            for x in ranking:
                if x in counts:
                    counts[x] += k
                    break
        top = max(live, key=counts.get)
        if sum(counts.values()) == 0:
            return
        if counts[top] * 2 > sum(counts.values()):
            winners[top] = [path + top, counts[top]]
        else:
            for x in live:
                if counts[x] == min(counts.values()):
                    vote(live.replace(x, ""), path + x)

    vote(names, "")
    return goal, parts, winners, {"names": names, "rows": rows}


def build(index, family, open_case, n=6):
    rng = random.Random(93831 + index)
    for _ in range(320):
        goal, parts, out, details = globals()[family](rng, n)
        if len(out) == (2 if open_case else 1):
            break
    else:
        raise ValueError((index, family, open_case))
    row, ids = make(index, goal, parts)
    return row, {
        "family": family,
        "seedIndex": index,
        "n": n,
        "target": None if open_case else next(iter(out)),
        "witness": out,
        "records": ids,
        "data": details,
    }


def save(name, inputs, keys):
    for suffix, data in [("", inputs), ("-keys", keys)]:
        path = HERE / (name + suffix + ".json")
        val = json.dumps(data, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
        if path.exists():
            check(path.read_text() == val, "frozen")
        else:
            path.write_text(val)


def pilot():
    docs = {}
    keys = {}
    for i, f in enumerate(FAMILIES + ("route", "order")):
        name = f"p{i}"
        docs[name], keys[name] = build(100 + i, f, i == 5)
    return docs, keys


if __name__ == "__main__":
    docs, keys = pilot()
    save("calibration", docs, keys)
    print(
        [(d, k["family"], k["target"], len(source(docs[d]))) for d, k in keys.items()]
    )
