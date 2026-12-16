"""Held-out projects: paired interventions within each document, distinct data across documents."""

import json
import random

from cases import check, make, save
from design import CHECKS, HERE


def evaluate(names, initial, events, reverse):
    balances = initial.copy()
    steps = []
    for a, b, c, t, m in events:
        k = (balances[a] + balances[c] + t) % m
        if reverse and balances[b] < balances[c]:
            b, c = c, b
        balances[a] -= k
        balances[b] += k
        steps.append(balances.copy())
        check(sum(balances.values()) == sum(initial.values()), "point conservation")
    return "".join(sorted(names, key=lambda x: (-balances[x], x))), steps


def independent(names, initial, events, reverse):
    v = [initial[x] for x in names]
    history = []
    for a, b, c, t, m in events:
        i, j, h = map(names.index, (a, b, c))
        q = v[i] + v[h] + t
        if reverse and v[h] > v[j]:
            j = h
        amount = q - (q // m) * m
        v = [s + amount * ((p == j) - (p == i)) for p, s in enumerate(v)]
        history.append(dict(zip(names, v, strict=True)))
    return "".join(
        k for _, k in sorted(zip([-s for s in v], names, strict=True))
    ), history


def create(ix, reverse, n, ambiguous):
    rng = random.Random(681601 + ix)
    names = "ABCDEFGH"
    start = {x: rng.randint(640, 668) for x in names}
    ops = [
        (*rng.sample(names, 3), rng.randint(7, 38), rng.choice((11, 13, 17, 19, 23)))
        for _ in range(n)
    ]

    def verified(events):
        r = evaluate(names, start, events, reverse)
        check(independent(names, start, events, reverse) == r, "oracle disagreement")
        return r

    winner, history = verified(ops)
    counts = [winner]
    alternative = None
    # In some projects only the final rate is known to have one of two values.
    if ambiguous:
        for i in range(n - 1, n - 17, -1):
            for m in (11, 13, 17, 19, 23, 29, 31):
                if m == ops[i][-1]:
                    continue
                other = list(ops)
                other[i] = (*ops[i][:4], m)
                candidate, report = verified(other)
                if candidate != winner:
                    alternative = {"index": i + 1, "m": m, "states": report}
                    counts.append(candidate)
                    break
            if alternative:
                break
        check(alternative is not None, "different completions")
    rows = []
    for j, row in enumerate(ops, 1):
        a, b, c, t, m = row
        value = str(m)
        if alternative and alternative["index"] == j:
            value = "(" + str(m) + " or " + str(alternative["m"]) + ")"
        rows.append(f"{j}: {a} {b} {c} {t} {value}")
    parts = [
        "Official club points ledger. Initial balances "
        + ", ".join(f"{k} {v}" for k, v in start.items())
        + f". Execute all {n} events in increasing event number. Each event uses balances immediately before it. No transactions outside the points log affect this ranking.",
        "Points log notation. X Y Z t m transfers a number of points equal to the nonnegative remainder when the current balance of X plus the current balance of Z plus t is divided by m. Subtract this amount from X and add it once to the recipient. Nothing else changes.",
        (
            "Points log recipient. Give the points to whichever of Y and Z has the higher pre-event balance. If tied, give them to Y. Use Z in the amount calculation regardless of the recipient."
            if reverse
            else "Points log recipient. The recipient is always Y. Z enters the amount calculation but does not receive points in that event."
        ),
        "Points ledger ranking. Order the clubs by descending final balance and break ties alphabetically. If two possible divisors are printed for an event, exactly one was applied. Both are allowed and there is no further information. No rounding or other corrections apply.",
    ]
    chunks = []
    width = (n + 7) // 8
    for i in range(0, n, width):
        chunks.append("Points log. " + " / ".join(rows[i : i + width]) + ".")
    rng.shuffle(chunks)
    goal = "Give the complete final club ranking as one best-to-worst string of letters without separators. If the record allows more than one final ranking, leave the question open and identify the unresolved condition."
    doc, ids = make(ix, goal, parts + chunks)
    return doc, {
        "family": "conditional" if reverse else "fixed",
        "index": ix,
        "size": n,
        "initial": start,
        "ops": ops,
        "states": history,
        "alternative": alternative,
        "target": None if ambiguous else winner,
        "outcomes": counts,
        "records": ids,
    }


def panel():
    docs = {}
    keys = {}
    for i in range(16):
        # Both recipient rules at each size, with two partial records per rule.
        name = f"d{i + 1:02}"
        docs[name], keys[name] = create(
            600 + i, bool(i % 2), [48, 54, 60, 66][(i // 2) % 4], i in (2, 7, 8, 13)
        )
    check(len({d["material"] for d in docs.values()}) == 16, "distinct")
    # Baseline is always run once before its children. Rotate within a group.
    order = []
    for j, k in enumerate(docs):
        order.append(k + "-B")
        order.extend(k + "-" + CHECKS[(j + l) % 3] for l in range(3))
    return docs, keys, order


if __name__ == "__main__":
    d, k, o = panel()
    save("materials", d, k)
    p = HERE / "order.json"
    if p.exists():
        check(json.loads(p.read_bytes()) == o, "order")
    else:
        p.write_text(json.dumps(o) + "\n")
    print(len(d), len(o), [x for x, v in k.items() if not v["target"]])
