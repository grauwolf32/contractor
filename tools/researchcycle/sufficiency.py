"""One visible evidence prefix. The experiment driver owns outcomes and budgets."""

from dataclasses import dataclass

POLICIES = ("end", "early", "fit", "margin", "groups", "stable", "fresh", "core", "all")


def proposal(facts, menu, size):
    """Omit only rows contributing zero disagreement to every candidate."""
    if not 2 <= size <= 4 or len(facts) > 11 or len(menu) > 16:
        raise ValueError("state bounds")
    checks = []
    observed = []
    for i, (_, values, bit) in enumerate(facts):
        if len(values) != size or bit not in (0, 1):
            raise ValueError("observation")
        if any(b != bit for b in values):
            observed.append(
                {"id": f"o{i}", "predictions": list(values), "observed": bit}
            )
    if len(observed) > 8:
        raise ValueError("too many nonzero rows")
    for j, values in enumerate(menu):
        if len(values) != size:
            raise ValueError("predictions")
        checks.append({"id": f"q{j}", "predictions": list(values)})
    return {
        "schema": "contractor.research.proposals.v1",
        "hypotheses": [f"h{i}" for i in range(size)],
        "observations": observed,
        "checks": checks,
    }


def rank(facts, size):
    cost = [0] * size
    for _, values, answer in facts:
        for i, b in enumerate(values):
            cost[i] += int(b != answer)
    return sorted((c, i) for i, c in enumerate(cost))


def leader(order):
    return order[0][1] if order[0][0] < order[1][0] else None


@dataclass(frozen=True)
class Prefix:
    observations: int
    costs: int
    expanded: bool
    choice: int | None
    errors: int
    gap: int
    origins: int
    stable_one: bool
    stable_group: bool
    streak: int

    def accepts(self, policy, strict):
        if policy not in POLICIES or policy == "end":
            raise ValueError("not a prefix policy")
        if self.choice is None or self.observations < 2:
            return False
        conditions = {
            "fit": self.errors <= 1 - int(strict),
            "margin": self.gap >= 2 + int(strict),
            "groups": self.origins >= 2 + int(strict),
            "stable": self.stable_group if strict else self.stable_one,
            "fresh": self.streak >= 1 + int(strict),
        }
        if policy == "early":
            return True
        if policy == "all":
            return all(conditions.values())
        if policy == "core":
            return all(conditions[k] for k in ("fit", "margin", "groups"))
        return conditions[policy]


def extend(facts, size, cost, expanded, prior_choice, prior_streak):
    order = rank(facts, size)
    best = leader(order)
    sources = {g for g, v, y in facts if best is not None and v[best] == y}

    def survives(groups):
        return best is not None and all(
            leader(rank([r for j, r in enumerate(facts) if j not in removed], size))
            == best
            for removed in groups
        )

    one = survives([{j} for j in range(len(facts))])
    group = survives(
        [{i for i, r in enumerate(facts) if r[0] == g} for g in {r[0] for r in facts}]
    )
    streak = 0
    if best is not None and best == prior_choice and facts[-1][1][best] == facts[-1][2]:
        streak = prior_streak + 1
    return Prefix(
        len(facts),
        cost,
        expanded,
        best,
        order[0][0],
        order[1][0] - order[0][0],
        len(sources),
        one,
        group,
        streak,
    )


def stop(path, policy, strict=False):
    if policy == "end":
        return path[-1], path[-1].choice
    for row in path:
        if row.accepts(policy, strict):
            return row, row.choice
    return path[-1], None
