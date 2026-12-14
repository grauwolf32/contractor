"""Paired counterfactuals for G19. Selection never receives a shop's answers."""

from collections import Counter


def truth(points, k, name):
    def predicts(amount, member):
        if name == "member":
            return bool(member)
        if name in ("yes", "no"):
            return name == "yes"
        kind, op, cutoff = name.split()
        if op not in (">=", ">") or kind not in ("amount", "and", "exception"):
            raise ValueError(name)
        test = amount >= int(cutoff) if op == ">=" else amount > int(cutoff)
        if kind == "amount":
            return test
        if kind == "exception":
            return test or (member and amount >= k - 1)
        return member and test

    return tuple(int(predicts(*point)) for point in points)


def worlds(k):
    return [f"amount >= {k}", f"amount > {k}", "member", f"and >= {k}", f"and > {k}"]


def fits(points, examples, rule):
    return all(rule[points.index((x, m))] == y for x, m, y in examples)


def table(points, candidates, menu):
    if not candidates or len(candidates) > 4:
        raise ValueError("one to four distinct candidates required")
    checks = _questions(points, candidates, menu)
    return {
        "schema": "contractor.research.proposals.v1",
        "hypotheses": list(candidates),
        "observations": [],
        "checks": checks,
    }


def _questions(points, candidates, menu):
    return [
        {"id": f"q{idx}", "predictions": [r[idx] for r in candidates.values()]}
        for idx in (points.index(tuple(p)) for p in menu)
    ]


def choose(rows, remaining, policy):
    if not rows or not remaining:
        return None
    if policy == "fixed" or len(remaining) == 1:
        return rows[0]

    def merit(row):
        ones = sum(row["predictions"][i] for i in remaining)
        return ones * (len(remaining) - ones)

    if policy != "split":
        raise ValueError(policy)
    return max(rows, key=merit)


def replay(prepared, target, policy, budget):
    if budget < 0:
        raise ValueError("budget")
    pool = list(prepared)
    action_log = []
    remaining = list(range(len(pool)))
    rows = list(prepared.checks)
    while len(action_log) < budget and rows and remaining:
        if len(remaining) == 1 and action_log:
            break
        probe = choose(rows, remaining, policy)
        if len(remaining) > 1 and not any(
            len({q["predictions"][i] for i in remaining}) > 1 for q in rows
        ):
            break
        rows.remove(probe)
        y = target[int(probe["id"][1:])]
        action_log.append(dict(**probe, observed=y))
        remaining = [i for i in remaining if probe["predictions"][i] == y]
    choice = pool[remaining[0]] if len(remaining) == 1 and action_log else None
    return {
        "label": choice,
        "hit": bool(choice and prepared[choice] == target),
        "wrong": bool(choice and prepared[choice] != target),
        "covered": target in prepared.values(),
        "abstain": choice is None,
        "log": action_log,
    }


class Pool(dict):
    def __init__(self, doc, names):
        super().__init__()
        points = list(map(tuple, doc["points"]))
        for key, name in names.items():
            if not name:
                continue
            rule = truth(points, doc["k"], name)
            if fits(points, doc["examples"], rule) and rule not in self.values():
                self[key] = rule
        if len(self) > 5:
            raise ValueError("the offline experiment permits at most five classes")
        self.checks = _questions(points, self, doc["questions"]) if self else []


def summary(items):
    counts = Counter()
    for item in items:
        counts["n"] += 1
        for key in ["hit", "wrong", "covered", "abstain"]:
            counts[key] += int(item[key])
        counts["questions"] += len(item["log"])
    n = counts["n"]
    t, f = counts["hit"], counts["wrong"]
    if not n or n != t + f + counts["abstain"]:
        raise ValueError("bad denominator")
    return dict(
        counts,
        recall=t / n,
        precision=t / (t + f) if t + f else None,
        passes=100 * t > 80 * n and 100 * t > 93 * (t + f),
    )
