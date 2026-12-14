"""Exact finite decision tree for one unresolved binary threshold in G19.

Both possible readings of an explicit ambiguity are supplied by the
interpreter. Until refined, their shared parent occupies one slot. Only
unanimous predictions of the unresolved pair may drive a question.
"""

from functools import cache


def design(rules, pending, menu, budget):
    if (
        not 0 <= budget <= 4
        or len(menu) > 10
        or len(rules) > 5
        or len(pending) not in (0, 2)
        or len(set(pending)) != len(pending)
        or not set(pending).issubset(rules)
        or len(rules) - bool(pending) > 4
        or len(set(rules.values())) != len(rules)
    ):
        raise ValueError("outside the bounded tree")
    pending = frozenset(pending)

    @cache
    def solve(ids, opened, left, checked):
        stop = ids[0] if checked and len(ids) == 1 else None
        best = (int(stop is not None), 0, {"stop": stop})
        if left == 0 or not ids or stop:
            return best
        unresolved = not opened and pending.issubset(ids) and bool(pending)
        for q in menu:
            if unresolved and len({rules[t][q] for t in pending}) > 1:
                continue
            parts = [tuple(t for t in ids if rules[t][q] == v) for v in (0, 1)]
            if not all(parts) and (len(ids) != 1 or checked):
                continue
            sons = [solve(s, opened, left - 1, True) for s in parts]
            score = sum(s[0] for s in sons)
            cost = len(ids) + sum(s[1] for s in sons)
            if (score, -cost) > (best[0], -best[1]):
                best = (score, cost, {"q": q, "then": [s[2] for s in sons]})
        if unresolved and len(ids) <= 4:
            score, cost, plan = solve(ids, True, left - 1, checked)
            cost += len(ids)
            if (score, -cost) > (best[0], -best[1]):
                best = (score, cost, {"expand": plan})
        return best

    return solve(tuple(rules), False, budget, False)


def execute(plan, target):
    history = []
    while "stop" not in plan:
        if "expand" in plan:
            history.append("expand")
            plan = plan["expand"]
        else:
            q = plan["q"]
            value = target[q]
            history.append((q, value))
            plan = plan["then"][value]
    return plan["stop"], history
