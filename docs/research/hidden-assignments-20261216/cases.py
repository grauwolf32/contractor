"""Generate G48 scheduling dossiers with machine-checkable alternatives."""

import json
from itertools import permutations
from pathlib import Path
from random import Random

HERE = Path(__file__).parent
NAMES = [
    "Amber",
    "Birch",
    "Cedar",
    "Dune",
    "Echo",
    "Flint",
    "Glen",
    "Hazel",
    "Iris",
    "Jade",
    "Kite",
    "Lake",
    "Maple",
    "Night",
    "Opal",
    "Pine",
    "Quartz",
    "Reed",
    "Sage",
    "Thorn",
    "Vale",
    "Willow",
]
LEVELS = {"standard": (5, 6, 7), "simpler": (5, 5, 6), "harder": (6, 7, 7)}


def require(ok, where):
    if not ok:
        raise ValueError(where)


def holds(t, pos):
    k, *xs = t
    a, b = pos[xs[0]], pos[xs[1]]
    if k == "lt":
        return a < b
    if k == "near":
        return abs(a - b) <= xs[2]
    if k == "xor":
        return (a < b) != (pos[xs[2]] < pos[xs[3]])
    if k == "mid":
        return min(b, pos[xs[2]]) < a < max(b, pos[xs[2]])
    if k == "parity":
        return a % 2 == b % 2
    raise ValueError(k)


def render(t, names):
    k, i, j, *xs = t
    a, b = names[i], names[j]
    if k == "lt":
        return f"{a} precedes {b}"
    if k == "near":
        return f"the distance in slot numbers between {a} and {b} is at most {xs[0]}"
    if k == "xor":
        return f"exactly one is true ({a} precedes {b} / {names[xs[0]]} precedes {names[xs[1]]})"
    if k == "mid":
        return f"{a} lies strictly between {b} and {names[xs[0]]} in either direction"
    if k == "parity":
        return f"{a} and {b} have slot numbers of the same parity"
    raise ValueError(k)


def records(pool, n, transfer, rng):
    world = rng.choice(pool)
    kinds = ["lt", "near", "xor", "parity"]
    if transfer:
        kinds.append("mid")
    restrictions = []
    for step in range(90):
        kind = "mid" if step == 0 and transfer else rng.choice(kinds)
        a, b, c, d = rng.sample(range(n), 4)
        t = {
            "lt": ("lt", a, b),
            "near": ("near", a, b, rng.randrange(1, n - 1)),
            "xor": ("xor", a, b, c, d),
            "mid": ("mid", a, b, c),
            "parity": ("parity", a, b),
        }[kind]
        val = holds(t, world)
        rest = [p for p in pool if holds(t, p) == val]
        if len(rest) < 2 or len(rest) == len(pool):
            continue
        restrictions.append((t, val))
        pool = rest
        if len(pool) <= 5:
            break
    return restrictions, pool


def build(index, level, transfer):
    offset = list(LEVELS).index(level)
    rng = Random(48000 + index + offset * 100 + 1000 * transfer)
    n = LEVELS[level][index % 3]
    # Balance truth types within each difficulty, vary their presentation order.
    mode = ("unique", "same", "open", "unique")[(index // 3 + index % 3) % 4]
    names = rng.sample(NAMES, n)
    allpos = list(permutations(range(n)))
    for _ in range(300):
        rules, pool = records(allpos, n, transfer, rng)
        if transfer and not any(t[0] == "mid" for t, v in rules):
            continue
        if not any(t[0] == "xor" for t, v in rules):
            continue
        options = []
        for slot in range(n):
            if len({p.index(slot) for p in pool}) != 2:
                continue
            for i, j in permutations(range(n), 2):
                if any(
                    set(used[1:]) == {i, j} for used, val in rules if used[0] == "lt"
                ):
                    continue
                yes = [p for p in pool if p[i] < p[j]]
                no = [p for p in pool if p[i] > p[j]]
                if not yes or not no:
                    continue
                if any(len({p.index(slot) for p in side}) != 1 for side in (yes, no)):
                    continue
                if mode == "unique" and len(yes) != 1:
                    continue
                if mode == "same" and len(yes) < 2:
                    continue
                options.append((slot, i, j))
        if not options:
            continue
        slot, i, j = rng.choice(options)
        # Some recoverable log lines are redundant. Dropping one should have no effect.
        controls = [
            ("lt", u, v)
            for u, v in permutations(range(n), 2)
            if all(p[u] < p[v] for p in pool)
            and not any(set(t[1:]) == {u, v} for t, w in rules if t[0] == "lt")
        ]
        if controls:
            break
    else:
        raise ValueError((index, level, transfer))
    pivot = ("lt", i, j)
    missing = "One line is illegible. It imposes no condition."
    ordinary = "For this performance it is "

    def text(t, v):
        return ("true" if v else "false") + " that " + render(t, names) + "."

    records_out = []
    exception = rng.randrange(len(rules))
    for k, (t, v) in enumerate(rules):
        default = (
            "Default policy says it is " + text(t, not v) + " Exception. "
            if k == exception
            else ""
        )
        records_out.append((default + ordinary + text(t, v), "base"))
    if mode != "open":
        records_out.append((missing, "gap"))
    records_out.extend(
        [
            (missing if mode == "open" else ordinary + text(pivot, True), "pivot"),
            (ordinary + text(rng.choice(controls), True), "control"),
        ]
    )
    rng.shuffle(records_out)
    ids = [f"R{a:03d}" for a in rng.sample(range(2, 113), len(records_out))]
    pivot_id = ids[
        next(j for j, (_, role) in enumerate(records_out) if role == "pivot")
    ]
    ctrl = ids[next(j for j, (_, role) in enumerate(records_out) if role == "control")]
    goal = f"Which troupe occupies slot {slot + 1}? Return its name if it is forced in every admissible schedule. Otherwise leave the question open."
    header = f"[R001] Troupes: {', '.join(names)}. Each performs once, one per slot, numbered 1 to {n} in chronological order. All surviving statements for this performance must hold together. A local exception replaces its default. Precedence need not be immediate."
    lines = {key: t for key, (t, _) in zip(ids, records_out, strict=True)}

    def schedules(q):
        return sorted(" ".join(names[p.index(s)] for s in range(n)) for p in q)

    visible = pool if mode == "open" else [p for p in pool if p[i] < p[j]]
    one = names[visible[0].index(slot)] if mode != "open" else None
    other = [p for p in pool if (p[i] < p[j]) == (mode == "open")]
    return {
        "goal": goal,
        "material": "\n".join(
            [header] + ["[" + k + "] " + lines[k] for k in sorted(lines)]
        ),
    }, {
        "n": n,
        "kind": mode,
        "answer": one,
        "solutions": schedules(visible),
        "alternative": schedules(other),
        "replace": {pivot_id: ordinary + text(pivot, mode == "open")},
        "drop": ctrl,
        "withoutPivot": schedules(pool),
    }


def generate(level):
    docs, keys = {}, {}
    for t in (False, True):
        for i in range(12):
            idx = ("h" if t else "c") + str(i + 1).zfill(2)
            docs[idx], keys[idx] = build(i, level, t)
    return docs, keys


def dump(data):
    return json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    import sys

    for level in LEVELS:
        docs, keys = generate(level)
        print(level, [len(k["solutions"]) for k in keys.values()])
        if "--save" in sys.argv:
            for name, obj in [("docs", docs), ("keys", keys)]:
                (HERE / f"{level}-{name}.json").write_text(dump(obj))
