"""Dependent transformations of a programme or a points ledger."""

import random

from cases import check, make, save


def strip_move(chars, row):
    op, i, j, k = row
    i -= 1
    if op == "swap":
        chars[i], chars[j - 1] = chars[j - 1], chars[i]
    if op == "flip":
        chars[i:j] = reversed(chars[i:j])
    if op == "move":
        segment = chars[i:j]
        del chars[i:j]
        chars[k:k] = segment
    if op == "turn":
        segment = chars[i:j]
        chars[i:j] = segment[-k:] + segment[:-k]
    return chars


def transfer(vals, row):
    a, b, c, t, m = row
    amount = (vals[a] + vals[c] + t) % m
    vals[a] -= amount
    vals[b] += amount
    return vals


def independent(d):
    if d["family"] == "strip":
        seq = d["start"]
        for op, i, j, k in d["ops"]:
            p, q, r = seq[: i - 1], seq[i - 1 : j], seq[j:]
            if op == "flip":
                seq = p + q[::-1] + r
            elif op == "swap":
                seq = p + q[-1] + q[1:-1] + q[0] + r
            elif op == "move":
                seq = (p + r)[:k] + q + (p + r)[k:]
            else:
                seq = p + q[len(q) - k :] + q[: len(q) - k] + r
        return seq
    names = d["names"]
    ledger = [d["start"][a] for a in names]
    for a, b, c, t, m in d["ops"]:
        i, j, h = map(names.index, (a, b, c))
        v = ledger[i] + ledger[h] + t
        amount = v - (v // m) * m
        ledger = [
            s - amount * (e == i) + amount * (e == j) for e, s in enumerate(ledger)
        ]
    return "".join(k for _, k in sorted(zip([-v for v in ledger], names, strict=True)))


def puzzle(index, kind, size):
    rng = random.Random(701009 + index)
    ops = []
    plain = []
    steps = []
    if kind == "strip":
        start = "".join(rng.sample("ABCDEFGHIJKLMNPQ", 16))
        desc = [
            f"The concert strip initially reads {start} from left to right. Carry out the ordered edit log by increasing step number, ignoring page order. Positions refer to the current strip, numbered from 1. Each event uses the preceding result.",
            "Edit log notation. swap i j exchanges just those two positions. flip i j reverses positions i through j inclusive. turn i j k rotates that inclusive block k places to the right, wrapping within the block.",
            "Edit log notation continued. move i j k cuts positions i through j inclusive and inserts the intact block after exactly k characters in the shortened strip. Zero means the front. Retain all other characters in sequence. No other edits apply.",
        ]
        val = list(start)
        for t in range(size):
            op = rng.choice(["flip", "turn", "move", "swap"])
            i, j = sorted(rng.sample(range(1, 17), 2))
            if op == "move":
                k = rng.randrange(16 - (j - i))
            elif op == "turn":
                k = rng.randint(1, j - i)
            else:
                k = 0
            ops.append((op, i, j, k))
            plain.append(f"{op} {i} {j}" + (f" {k}" if op in ("turn", "move") else ""))
            val = strip_move(val, ops[-1])
            steps.append("".join(val))
        answer = steps[-1]
        goal = "What is the complete final concert strip? Give the entire left-to-right letter string without separators."
        data = {"family": kind, "start": start, "ops": ops}
    else:
        letters = "ABCDEFGH"
        start = {x: rng.randint(640, 668) for x in letters}
        desc = [
            "The club points ledger starts with "
            + ", ".join(f"{k} {v}" for k, v in start.items())
            + ". Apply the points log by increasing event number. Use current balances before each event. No external balances or other events count.",
            "Points log notation. A row X Y Z t m transfers from X to Y the remainder of (balance of X plus balance of Z plus t) upon division by m. Use the nonnegative remainder strictly less than m. Read both balances before the transfer. Nothing else changes.",
            "Final standings in the points ledger are by descending final balance. For exactly equal balances only, put the alphabetically earlier club first. No intermediate ranking rule applies.",
        ]
        val = start.copy()
        for t in range(size):
            a, b, c = rng.sample(letters, 3)
            ops.append((a, b, c, rng.randint(7, 38), rng.choice([11, 13, 17, 19, 23])))
            plain.append(" ".join(map(str, ops[-1])))
            val = transfer(val, ops[-1])
            steps.append(val.copy())
        answer = "".join(sorted(letters, key=lambda x: (-val[x], x)))
        goal = "What is the full ranking of clubs after the points log? Give the entire sequence of club letters, best to worst, without separators."
        data = {"family": kind, "start": start, "ops": ops, "names": letters}
    check(independent(data) == answer, "independent result")
    chunks = []
    width = (size + 8) // 9
    for i in range(0, size, width):
        chunks.append(
            ("Edit log. " if kind == "strip" else "Points log. ")
            + " / ".join(f"{j + 1}: {plain[j]}" for j in range(i, min(size, i + width)))
            + "."
        )
    rng.shuffle(chunks)
    row, ids = make(index, goal, desc + chunks)
    return row, {
        "family": kind,
        "seedIndex": index,
        "n": size,
        "target": answer,
        "records": ids,
        "data": data,
        "states": steps,
    }


def third():
    docs = {}
    keys = {}
    for i, size in enumerate((24, 36, 48)):
        for j, f in enumerate(["strip", "points"]):
            k = "r" + str(i * 2 + j)
            docs[k], keys[k] = puzzle(320 + i * 2 + j, f, size)
    return docs, keys


if __name__ == "__main__":
    d, k = third()
    save("third", d, k)
    print([(i, q["target"]) for i, q in k.items()])
