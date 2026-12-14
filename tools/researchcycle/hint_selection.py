"""Paired rule scores for G16. Only the evaluator can see the full answer table."""

from collections import Counter

CAP = 131_072
STRATEGIES = ("free", "early", "late", "dual", "mixed", "repeat")


def survivors(pair, evidence):
    """Collapse exact duplicates. One supporting version is sufficient for a decision."""
    return {s for s in pair if s and all(s[i] == y for i, y in evidence)}


def score(doc, case, run, cap=CAP):
    if cap < 1 or run["tokens"] < 0:
        raise ValueError("budget")
    t = doc["truth"]
    a, b = case["pair"]
    v = case["decision"]
    held = doc["held"]
    seen = doc["train"] + doc["probe"]
    if (
        len(t) != 256
        or any(c not in "01" for c in t)
        or len(held) != 242
        or sorted(seen + held) != list(range(256))
        or any(
            s is not None and (len(s) != len(t) or set(s) - set("01")) for s in (a, b)
        )
    ):
        raise ValueError("inconsistent table")
    if v is not None and (type(v) is not int or v not in (0, 1, 2)):
        raise ValueError("decision")

    # Count the pair when it was validly frozen, even if the judge later failed.
    stages = run["stages"]
    pair_cost = sum(q["tokens"] for q in stages[:2])
    if sum(q["tokens"] for q in stages) != run["tokens"]:
        raise ValueError("stage charges")
    generated = (
        len(stages) >= 2
        and [q["stage"] for q in stages[:2]] == ["first", "second"]
        and not any(q["issues"] for q in stages[:2])
        and a is not None
        and b is not None
    )
    prefix = generated and pair_cost <= cap
    pair = generated and run["tokens"] <= cap
    complete = pair and not run["issues"] and v is not None and not case["issues"]
    pick = (a, b)[v - 1] if complete and v else None
    available = pair and t in (a, b)
    ok = pick == t
    wrong = pick is not None and not ok
    if ok and not available:
        raise ValueError("answer outside pool")
    viable = survivors((a, b), [(i, t[i]) for i in seen]) if pair else set()
    fixed = next(iter(viable)) if len(viable) == 1 else None
    matched = sum(pick[i] == t[i] for i in held) if pick else 0
    return {
        "n": 1,
        "pair": int(pair),
        "prefix": int(prefix),
        "prefixTrue": int(prefix and t in (a, b)),
        "delivered": int(complete),
        "first": int(pair and a == t),
        "second": int(pair and b == t),
        "new": int(pair and b == t and a != t),
        "covered": int(available),
        "duplicate": int(pair and a == b),
        "kept": int(available and ok),
        "lost": int(available and not ok),
        "wrongAbsent": int(wrong and not available),
        "wrongPresent": int(wrong and available),
        "explicitSkip": int(complete and not pick),
        "over": int(run["tokens"] > cap),
        "right": int(ok),
        "wrong": int(wrong),
        "miss": int(not ok and not wrong),
        "predRight": matched,
        "predWrong": len(held) - matched if pick else 0,
        "predMiss": len(held) if not pick else 0,
        "filterRight": int(fixed == t),
        "filterWrong": int(fixed is not None and fixed != t),
        "filterMiss": int(fixed is None),
        "filterRescue": int(fixed == t and not ok),
        "filterHarm": int(fixed != t and ok),
    }


def ratio(a, b):
    return a / b if b else None


def aggregate(rows):
    c = Counter()
    for row in rows:
        c.update(row)
    if not c:
        return None
    if (
        c["n"] != c["right"] + c["wrong"] + c["miss"]
        or c["covered"] != c["right"] + c["lost"]
        or c["covered"] != c["first"] + c["new"]
        or c["n"] * 242 != c["predRight"] + c["predWrong"] + c["predMiss"]
    ):
        raise ValueError("denominator")
    result = dict(c)
    for prefix in ("", "filter", "pred"):
        right = c[prefix + "Right" if prefix else "right"]
        wrong = c[prefix + "Wrong" if prefix else "wrong"]
        result[prefix + "Recall"] = right / (c["n"] * (242 if prefix == "pred" else 1))
        result[prefix + "Precision"] = ratio(right, right + wrong)
    result["retention"] = ratio(c["right"], c["covered"])
    result["passes"] = 100 * c["right"] > 80 * c["n"] and 100 * c["right"] > 93 * (
        c["right"] + c["wrong"]
    )
    return result
