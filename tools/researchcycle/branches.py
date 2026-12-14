"""Shared starting state and held-out comparisons for the G27–G28 experiments."""

from itertools import combinations

from hierarchy import vector


def simple_rules():
    """Short univariate and pairwise rules, with a fixed, label-free ordering."""
    names = list("abcd")
    rules = names + ["not " + v for v in names]
    for a, b in combinations(names, 2):
        rules.extend([f"{a} {op} {b}" for op in ("and", "or", "!=", "==")])
        for x, y in ((a, b), (b, a)):
            rules.extend([f"{x} {op} not {y}" for op in ("and", "or")])
        rules.extend([f"not {a} {op} not {b}" for op in ("and", "or")])
    return tuple((s, vector(s)) for s in rules)


LIBRARY = simple_rules()


def seed(facts):
    if len(facts) != 5 or any(k not in range(16) or y not in (0, 1) for k, y in facts.items()):
        raise ValueError("expected five observed labels")

    def rank(rule):
        return sum(int(rule[1][k]) != y for k, y in facts.items())

    return min(LIBRARY, key=rank)


def route(misses):
    if misses not in range(9):
        raise ValueError("invalid error count")
    return "repair" if misses == 1 else "blind"


def agreements(vectors, facts):
    return [v for v in vectors if v and all(int(v[k]) == y for k, y in facts.items())]
