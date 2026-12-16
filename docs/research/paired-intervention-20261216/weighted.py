"""G44B: hold the publication and reading policy fixed, change transfer weights."""

import json

from cases import check, save
from design import CHECKS, HERE
from panel import create


def weighted():
    docs, keys, order = {}, {}, []
    for ix in range(8):
        d = f"w{ix + 1:02}"
        conditional = bool(ix % 2)
        row, k = create(808 + ix, conditional, 48 + 6 * (ix // 2), False)
        old = "the current balance of X plus the current balance of Z plus t"
        new = "three times the current balance of X plus twice the current balance of Z plus t (3 * X_balance + 2 * Z_balance + t)"
        check(
            sum(
                line.count(old)
                for line in row["material"].splitlines()
                if line[1:5] in k["records"]
            )
            == 1,
            "one definition",
        )
        row["material"] = row["material"].replace(old, new)
        ledger = k["initial"].copy()
        names = sorted(ledger)
        other = [ledger[n] for n in names]
        history = []
        for a, b, c, t, m in k["ops"]:
            v = (3 * ledger[a] + 2 * ledger[c] + t) % m
            recipient = c if conditional and ledger[c] > ledger[b] else b
            ledger[a] -= v
            ledger[recipient] += v
            i, j, h = map(names.index, (a, b, c))
            amount = divmod(sum([other[i]] * 3 + [other[h]] * 2) + t, m)[1]
            if conditional:
                j = max([j, h], key=lambda p: other[p])
            other = [s + amount * ((p == j) - (p == i)) for p, s in enumerate(other)]
            check(
                sum(other) == sum(k["initial"].values())
                and other == list(ledger.values()),
                "recompute",
            )
            history.append(ledger.copy())
        target = "".join(sorted(names, key=lambda x: (-ledger[x], x)))
        check(
            target
            == "".join(
                n for _, n in sorted(zip([-s for s in other], names, strict=True))
            ),
            "ranking",
        )
        k.update(states=history, target=target, outcomes=[target])
        docs[d] = row
        keys[d] = k
        order.append(d + "-B")
    for j in range(3):
        order.extend(d + "-" + CHECKS[(i + j) % 3] for i, d in enumerate(docs))
    return docs, keys, order


if __name__ == "__main__":
    d, k, o = weighted()
    save("weighted", d, k)
    path = HERE / "weighted-order.json"
    if path.exists():
        check(json.loads(path.read_bytes()) == o, "frozen")
    else:
        path.write_text(json.dumps(o) + "\n")
    print(len(d), len(o))
