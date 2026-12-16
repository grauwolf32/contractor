"""Harder full-solution tasks. Closed optima are graded as complete certificates."""

import random
from itertools import combinations, permutations

from cases import FAMILIES, make, save


def route(r, n):
    names = "Z" + "ABCDEFGHIJ"[:n]
    dist = {a: {b: r.randrange(7, 40) for b in names if b != a} for a in names}
    a, b, c, d, e, f = r.sample(names[1:], 6)
    parts = [
        f"The gallery tour starts and ends at Z. Visit each of {names[1:]} exactly once. No other stops. Minimize the sum of directed leg costs including both depot legs, with all applicable adjustments. Any minimum-cost order may be used.",
        f"Gallery tour supplement. {a} must be earlier than {b}. If {c} is visited immediately before {d}, subtract 14 from the total. If {e} is visited at any point before {f}, add 11 to the total. The adjustments are cumulative. There are no other constraints.",
    ]
    for x in names:
        parts.append(
            f"Tour row. Travel from {x} to these destinations costs "
            + ", ".join(f"{y} {v}" for y, v in dist[x].items())
            + ". Each amount is directional."
        )

    def scored():
        for p in permutations(names[1:]):
            if p.index(a) > p.index(b):
                continue
            val = sum(dist[u][v] for u, v in zip(("Z",) + p, p + ("Z",), strict=True))
            yield (
                "".join(p),
                val
                - 14 * ("".join(p).find(c + d) >= 0)
                + 11 * (p.index(e) < p.index(f)),
            )

    return (
        "Give the complete minimum-cost gallery order as one letter string without Z or separators. Leave open if more than one order minimizes the total.",
        parts,
        best(scored()),
        {"names": names, "dist": dist, "rule": a + b + c + d + e + f},
    )


def best(rows):
    out = {}
    cost = 1000000
    for v, n in rows:
        if n < cost:
            out = {}
            cost = n
        if n == cost:
            out[v] = n
    return out


def grants(r, n):
    names = "ABCDEFGHIJKLMNOP"[: n + 6]
    take = 6
    projects = {
        x: [r.randint(5, 18), r.randint(1, 11), r.randint(12, 39)] for x in names
    }
    price = sum(q[0] for q in projects.values()) * take // len(names)
    days = sum(q[1] for q in projects.values()) * take // len(names)
    pairs = ["".join(p) for p in combinations(names, 2)]
    r.shuffle(pairs)
    adj = {p: r.choice([-19, -12, 9, 13, 16, 21, 24]) for p in pairs[:20]}
    parts = [
        f"Arts grants. Select exactly six distinct projects from {names}. Spend at most {price} cash and use at most {days} days. Maximize the sum of merit including all applicable adjustments. Every optimum is permitted. No eligibility restrictions beyond the two caps.",
        "All grant adjustments affect merit only. Apply each listed pair adjustment exactly once if both members are funded. Multiple bonuses and penalties involving the same project stack. Neither cash nor days may be ignored.",
    ]
    for i in range(0, len(names), 2):
        parts.append(
            "Grant ledger. "
            + " ".join(
                f"{x} costs {projects[x][0]} cash, uses {projects[x][1]} days and earns {projects[x][2]} merit."
                for x in names[i : i + 2]
            )
        )
    for i in range(0, 20, 5):
        parts.append(
            "Signed joint merit adjustments. "
            + ", ".join(f"{x} {v:+d}" for x, v in list(adj.items())[i : i + 5])
            + "."
        )

    def scored():
        for p in combinations(names, take):
            if (
                sum(projects[x][0] for x in p) <= price
                and sum(projects[x][1] for x in p) <= days
            ):
                yield (
                    "".join(p),
                    -sum(projects[x][2] for x in p)
                    - sum(v for xy, v in adj.items() if xy[0] in p and xy[1] in p),
                )

    return (
        "Give the complete optimal set of funded projects as one alphabetically sorted letter string without separators. Leave open if several sets are optimal.",
        parts,
        best(scored()),
        {
            "names": names,
            "projects": projects,
            "price": price,
            "days": days,
            "adj": adj,
        },
    )


def order(r, n):
    names = "ABCDEFGHIJ"[:n]
    hidden = r.sample(names, len(names))
    cards = []
    parts = [
        f"Exhibition register. The exhibits {names} occupy slots 1 through {len(names)}, each once. Every signed constraint card below is binding. No extra restrictions. A difference of one in slot numbers means adjacent. Earlier means anywhere before."
    ]
    while len(cards) < 16:
        a, b, c, d, e, f = r.sample(names, 6)
        gap = r.randint(1, 3)
        count = (
            int(hidden.index(a) < hidden.index(b))
            + int(abs(hidden.index(c) - hidden.index(d)) == gap)
            + int(hidden.index(e) < hidden.index(f))
        )
        if count not in (1, 2):
            continue
        cards.append((a + b + c + d + e + f, gap, count))
    for j in range(0, len(cards), 2):
        part = []
        for (a, b, c, d, e, f), gap, count in cards[j : j + 2]:
            part.append(
                f"Exactly {count} of these three statements hold: {a} earlier than {b}, the absolute slot difference between {c} and {d} equals {gap}, {e} earlier than {f}."
            )
        parts.append("Two separate signed constraint cards. " + " ".join(part))
    out = {}
    for p in permutations(names):
        ix = {x: i for i, x in enumerate(p)}
        for (a, b, c, d, e, f), gap, count in cards:
            if (ix[a] < ix[b]) + (abs(ix[c] - ix[d]) == gap) + (ix[e] < ix[f]) != count:
                break
        else:
            out["".join(p)] = 0
    return (
        "Which complete exhibit order satisfies all signed cards? Give the entire order as one letter string without separators. Leave open if more than one order is possible.",
        parts,
        out,
        {"names": names, "cards": cards},
    )


def ballot(r, n):
    names = "ABCDEFGHIJK"[: n + 1]
    rows = [
        ["".join(r.sample(names, r.randint(2, len(names)))), r.randint(4, 23)]
        for _ in range(31)
    ]
    parts = [
        f"The binding ballot includes designs {names}. Each string ranks designs best first. Count all batches once, including identical preferences from different rows. Each ballot counts for its first remaining design. Discard exhausted ballots.",
        "A design wins immediately on strictly more than half the continuing ballots. Otherwise remove exactly one remaining design with fewest votes, including zero, and recount all ballots. At a tie for fewest, any one tied design may be removed at that step. Stop immediately at the first majority.",
    ]
    for i in range(0, len(rows), 3):
        parts.append(
            f"Binding ballot batch {1 + i // 3}. "
            + " ".join(f"{k} ballots rank {s}." for s, k in rows[i : i + 3])
        )
    out = {}

    def rec(live, path):
        cnt = dict.fromkeys(live, 0)
        for ranking, k in rows:
            for x in ranking:
                if x in live:
                    cnt[x] += k
                    break
        top = max(live, key=cnt.get)
        if not sum(cnt.values()):
            raise ValueError("all exhausted")
        if cnt[top] * 2 > sum(cnt.values()):
            out[path + top] = cnt[top]
        else:
            for x in live:
                if cnt[x] == min(cnt.values()):
                    rec(live.replace(x, ""), path + x)

    rec(names, "")
    return (
        "Return the full elimination code for the binding ballot. Concatenate the eliminated letters in order followed immediately by the winner. Omit other survivors. Give one string without separators. Leave open if any permitted resolution changes this code.",
        parts,
        out,
        {"names": names, "rows": rows},
    )


def build(index, family, open_case, n=8):
    r = random.Random(822634 + index)
    for _ in range(200):
        goal, parts, out, details = globals()[family](r, n)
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


def extra():
    docs = {}
    keys = {}
    for i, f in enumerate(FAMILIES + ("route", "grants")):
        name = f"q{i}"
        docs[name], keys[name] = build(240 + i, f, i == 5)
    return docs, keys


if __name__ == "__main__":
    docs, keys = extra()
    save("extra", docs, keys)
    print([(d, k["family"], k["target"]) for d, k in keys.items()])
