"""Generate neutral G49 choice problems. Never send solutions to the model."""

import json
from itertools import combinations
from pathlib import Path
from random import Random
from string import ascii_uppercase

HERE = Path(__file__).parent


def require(test, reason):
    if not test:
        raise ValueError(reason)


def dump(v):
    return json.dumps(v, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def solve(x):
    out = {}
    for s in combinations(sorted(x["catalog"]), x["count"]):
        if sum(x["catalog"][a][0] for a in s) > x["cap"]:
            continue
        if any(set(c) <= set(s) for c in x["exclude"]):
            continue
        if set(s).isdisjoint(x["required"]):
            continue
        out["".join(s)] = sum(x["catalog"][a][1] for a in s) + sum(
            v for pair, v in x["adjust"].items() if set(pair) <= set(s)
        )
    return out


def document(x):
    goal = f"Choose exactly {x['count']} activities for the festival to maximize total points. Return the winning letters concatenated in alphabetical order, without spaces. A tie for maximum means no unique answer. Include the total cost, points and strongest competing choice in the explanation."
    lines = [
        f"The spending limit is {x['cap']}, inclusive. Use each activity at most once. Add each selected activity's base points. Apply every listed adjustment once whenever both its activities are selected. No other rules or adjustments apply."
    ]
    for name, (cost, score) in x["catalog"].items():
        lines.append(f"Activity {name} costs {cost} and earns {score} base points.")
    lines.append("At least one of " + ", ".join(x["required"]) + " must be selected.")
    for a, b in x["exclude"]:
        lines.append(f"Activities {a} and {b} cannot both be selected.")
    for (a, b), v in x["adjust"].items():
        lines.append(f"Pair {a} and {b} changes total points by {v:+d}.")
    return {
        "goal": goal,
        "material": "\n".join(f"[R{j:03}] " + s for j, s in enumerate(lines, 1)),
    }


def generate(i):
    rng = Random(49191 + i)
    tier = (i - 1) % 3 if i else 0
    n, k = (7, 3) if not i else [(7, 3), (9, 4), (11, 5)][tier]
    names = ascii_uppercase[:n]
    pairs = ["".join(t) for t in combinations(names, 2)]
    for _ in range(500):
        rng.shuffle(pairs)
        m = tier + 1
        x = {
            "count": k,
            "cap": k * 7,
            "catalog": {s: [rng.randrange(3, 13), rng.randrange(6, 23)] for s in names},
            "exclude": pairs[:m],
            "required": sorted(rng.sample(names, 3)),
            "adjust": {
                v: rng.choice([-12, -8, -6, 5, 7, 9, 11, 13, 16])
                for v in pairs[m : m + n]
            },
        }
        scores = solve(x)
        if len(scores) < [6, 14, 30][tier]:
            continue
        best, second = sorted(scores, key=scores.get, reverse=True)[:2]
        gap = scores[best] - scores[second]
        if gap not in (1, 2):
            continue
        if not any(set(pair) <= set(best) for pair in x["adjust"]):
            continue
        base = solve({**x, "adjust": {}})
        if base[best] >= max(base.values()):
            continue
        return document(x), {
            "spec": x,
            "feasible": len(scores),
            "winner": best,
            "second": second,
            "best": scores[best],
            "gap": gap,
        }
    raise ValueError("limit")


def score_text(doc):
    # Independent exhaustive optimizer on visible text, using bit masks.
    names = {}
    adj = []
    ban = []
    need = set()
    count = int(doc["goal"].split()[2])
    for row in doc["material"].splitlines():
        toks = row[7:].rstrip(".").split()
        if toks[0] == "The":
            cap = int(toks[4].strip(","))
        elif toks[0] == "Activity":
            names[toks[1]] = (int(toks[3]), int(toks[6]))
        elif toks[0] == "Activities":
            ban.append((toks[1], toks[3]))
        elif toks[0] == "Pair":
            adj.append((toks[1], toks[3], int(toks[-1])))
        elif toks[0] == "At":
            need = {w.strip(",") for w in toks[4:7]}
        else:
            raise ValueError(row)
    result = {}
    for bits in range(1 << len(names)):
        if bits.bit_count() != count:
            continue
        chosen = [name for j, name in enumerate(names) if (bits >> j) & 1]
        if not any(c in need for c in chosen):
            continue
        if any(a in chosen and b in chosen for a, b in ban):
            continue
        cost = points = 0
        for c in chosen:
            cost += names[c][0]
            points += names[c][1]
        if cost > cap:
            continue
        for a, b, delta in adj:
            if a in chosen and b in chosen:
                points += delta
        result["".join(chosen)] = points
    return result


def panel():
    docs = {}
    keys = {}
    for i in range(13):
        lab = f"b{i:02}"
        doc, key = generate(i)
        scores = score_text(doc)
        require(scores == solve(key["spec"]) and len(scores) == key["feasible"], lab)
        require(
            sorted(scores.values())[-2:] == [key["best"] - key["gap"], key["best"]], lab
        )
        require(key["winner"] in scores and scores[key["winner"]] == key["best"], lab)
        docs[lab] = doc
        keys[lab] = key
    require(len({x["material"] for x in docs.values()}) == 13, "duplicate")
    return docs, keys


if __name__ == "__main__":
    import sys

    docs, keys = panel()
    for name, rows in [("materials", docs), ("keys", keys)]:
        path = HERE / (name + ".json")
        if "--save" in sys.argv:
            path.write_text(dump(rows))
        require(path.read_text() == dump(rows), "drift")
    print(
        "admissible portfolios by case",
        [(k, v["feasible"], v["gap"]) for k, v in keys.items()],
    )
