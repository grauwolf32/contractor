"""Finite expectations. The policy sees only the observed bits and frozen predictions."""

from collections import Counter
from fractions import Fraction as F
from functools import lru_cache

from views import require

ACTIONS = ("exact", "nearest", "copy", "first", "random", "target", "next")
HALF = F(1, 2)
TENTH = F(1, 10)


@lru_cache(maxsize=1024)
def decision(predictions, observed):
    distances = [(mask ^ observed).bit_count() for mask in predictions]
    best = min(distances)
    if distances.count(best) > 1:
        return None, "tie"
    if best > 1:
        return None, "far"
    leader = distances.index(best)
    if not best:
        return leader, "clean"
    return leader, (predictions[leader] ^ observed).bit_length() - 1


def classify(case, missing, flips):
    columns, seventh, parent, pos = case
    truth = columns[parent] ^ ((1 << pos) if missing else 0)
    leader, action = decision(columns, truth ^ flips)
    hit = not missing and leader == parent
    if leader is None or action == "clean":
        return missing, hit, action, None, None
    on_dispute = not ((columns[leader] ^ truth) & (1 << action))
    on_next = seventh[leader] == seventh[parent]
    return missing, hit, action, on_dispute, on_next


def distribution(cases, initial=None, omitted=HALF):
    """Integer masks use q1 as the low bit. Aggregate identical encodings exactly."""
    totals = Counter()
    for case, weight in cases.items():
        _, _, _, pos = case
        if initial is None:
            totals[classify(case, False, 0)] += 2 * weight
            totals[classify(case, False, 1 << pos)] += 2 * (1 - omitted) * weight
            totals[classify(case, True, 0)] += 2 * omitted * weight
        else:
            for mask in range(64):
                for missing in (False, True):
                    totals[mask.bit_count(), classify(case, missing, mask)] += weight * (
                        1 if missing else 3
                    )
    if initial is None:
        return totals
    counts = Counter()
    for (n, item), freq in totals.items():
        counts[item] += freq * initial**n * (1 - initial) ** (6 - n)
    return counts


def metrics(events, p=TENTH, copy=0, extends=HALF):
    """Score only after choosing the action. Never switch to a post-hoc alternative."""
    total = sum(events.values())
    positive = sum(w for (out, *_), w in events.items() if not out)
    opened = sum(w for (_, _, a, _, _), w in events.items() if type(a) is int)
    rows = {arm: Counter() for arm in ACTIONS}
    for (out, hit, action, agrees, agrees_next), w in events.items():
        if type(action) is int:
            # At another previously measured input even a perfect confirmation
            # leaves the original conflict in place under the replacement rule.
            fresh = (1 - copy) * ((1 - p) if agrees else p)
            right_next = (1 - extends if agrees_next else extends) if out else int(agrees_next)
            novel = p + (1 - 2 * p) * right_next
            rates = {
                "exact": 0,
                "nearest": 1,
                "copy": 0,
                "first": int(action == 0) * fresh,
                "random": fresh / 6,
                "target": fresh,
                "next": novel,
            }
        else:
            rates = dict.fromkeys(ACTIONS, int(action == "clean"))
        for arm, rate in rates.items():
            dest = rows[arm]
            dest["correct" if hit else "wrong"] += rate * w
            if out:
                dest["outside"] += rate * w
    base = rows["exact"].copy()
    for arm, row in rows.items():
        t, w = row["correct"], row["wrong"]
        rows[arm] = dict(row)
        row = rows[arm]
        row.update(
            n=total,
            positive=positive,
            miss=positive - t - w + row["outside"],
            withheld=total - positive - row["outside"],
            gained=t - base["correct"],
            addedWrong=w - base["wrong"],
            lost=0,
            checks=0 if arm in ("exact", "nearest") else opened,
            R=F(t, positive) if positive else None,
            P=F(t, t + w) if t + w else None,
            passes=bool(positive and 5 * t > 4 * positive and 7 * t > 93 * w),
        )
        require(
            row["miss"] >= 0
            and row["withheld"] >= 0
            and t + w + row["miss"] + row["withheld"] == total,
            "count",
        )
    return rows


def summary(cases):
    events = distribution(cases)
    require(sum(events.values()) == 4 * sum(cases.values()), "lost assignments")
    table = metrics(events)
    require(table["target"]["R"] == table["target"]["P"] == F(29, 30), "analytic benchmark")
    require(
        table["copy"]["R"] == F(2, 3) and table["first"]["R"] == table["random"]["R"],
        "balance",
    )
    return table


def stress(cases):
    result = []
    for pct in [0, 5, 10, 15, 20, 30]:
        events = distribution(cases, F(pct, 100))
        require(sum(events.values()) == 4 * sum(cases.values()), "mask weights")
        for c in [0, HALF]:
            flags = Counter()
            for (_, hit, action, _, _), w in events.items():
                if action == "clean" and not hit:
                    flags["undetected"] += w
                if action in ("tie", "far"):
                    flags[action] += w
            result.append(
                {"initial": pct, "copy": c, "events": flags, "arms": metrics(events, copy=c)}
            )
    return result


def sensitivity(cases):
    events = distribution(cases)
    return {
        "target": [
            dict(p=p, copy=c, **metrics(events, p=F(p, 100), copy=F(c, 100))["target"])
            for p in (0, 5, 10, 15, 20, 21, 25, 30)
            for c in (0, 25, 50, 60, 75, 100)
        ],
        "next": [
            dict(extends=b, **metrics(events, extends=F(b, 100))["next"])
            for b in (0, 25, 50, 75, 85, 90, 100)
        ],
        "omitted": [
            dict(percent=o, **metrics(distribution(cases, omitted=F(o, 100)))["target"])
            for o in (25, 50, 75)
        ],
    }
