"""Counterfactual alternatives at one visible prefix, six slots including reserve."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import ceil
from pathlib import Path

from panels import PANELS, counts, digest, grid, outcome, rng, save, world
from policy import Fact, Question
import strategies

# Decision, generation, context, original read, compression, publication, observation.
COST = {"prefix": (0, 80, 56, 0, 24, 0, 128),
        "split": (0, 0, 24, 0, 0, 0, 32),
        "other": (0, 0, 24, 0, 0, 0, 32),
        "read": (0, 0, 24, 24, 0, 0, 0),
        "expand": (0, 72, 48, 0, 0, 0, 32),
        "stop": (0,) * 7}
ACTIONS = ("split", "other", "read", "expand")
ARMS = ACTIONS + ("fixed", "first", "adaptive", "fit", "matched")
VALUE = {"C": 1, "W": -1, "A": 0, "F": -1}
CAP = 440


@dataclass(frozen=True)
class Prefix:
    columns: tuple
    observed: tuple
    origins: tuple

    def __post_init__(self):
        if (len(self.columns) != 8 or len(self.observed) != 4 or len(self.origins) != 8
                or any(len(row) != 2 for row in self.columns)
                or any(type(x) is not int or x not in range(3)
                       for row in (*self.columns, self.observed) for x in row)
                or self.origins not in (tuple(range(8)), tuple(i // 2 for i in range(8)))):
            raise ValueError("invalid projection")

    def options(self, credits=CAP, slots=2, costs=COST):
        if not 0 <= slots <= 2 or not sum(COST["prefix"]) <= credits <= CAP:
            raise ValueError("limits")
        prices = {k: sum(costs[k]) for k in ACTIONS}
        if any(len(costs[k]) != 7 or any(type(i) is not int or i < 0 for i in costs[k])
               for k in ACTIONS):
            raise ValueError("invalid price")
        split = next((i for i in (4, 5) if len(set(self.columns[i])) > 1), None)
        targets = {"split": split, "other": 6, "read": 0, "expand": (4, 5, 6, 7)}
        return {k: v for k, v in targets.items() if v is not None
                and slots >= 1 + (k == "expand") and prices[k] <= credits - sum(COST["prefix"])}

    def rank(self):
        return sorted((sum(y != row[j] for row, y in zip(self.columns[:4], self.observed)), j)
                      for j in range(2))

    def feature(self):
        (a, _), (b, _) = self.rank()
        return (a == b, a > 0)

    def choose(self, policy, estimates=None, credits=CAP, slots=2, costs=COST):
        menu = self.options(credits, slots, costs)
        if not menu:
            return "stop"
        if policy == "fixed":
            return next(iter(menu))
        (a, j), (b, _) = self.rank()
        if policy == "first":
            if a and self.columns[0][j] != self.observed[0] and "read" in menu:
                return "read"
            return "expand" if (a or a == b) and "expand" in menu else next(iter(menu))
        if policy == "fit":
            scores = estimates[self.feature()]
            return max(menu, key=lambda k: (scores[k], -sum(costs[k])))
        if policy != "adaptive":
            raise ValueError("selector")
        origin = lambda i: "s" + str(self.origins[i])
        facts = tuple(Fact(origin(i), y, self.columns[i]) for i, y in enumerate(self.observed))
        questions = tuple(Question(k, origin(i), self.columns[i])
                          for k, i in menu.items() if k in ("split", "other"))
        # One summary is attached to one reading, including under shared provenance.
        facts = (Fact("summary", facts[0].observed, facts[0].predictions), *facts[1:])
        turn = strategies.Turn(("A", "B"), facts, questions,
                               tuple(("AB"[k], e) for e, k in self.rank()),
                               ("summary",) if "read" in menu else (), 2 if "expand" in menu else 1)
        pick, _ = strategies.select_action("adaptive", turn, None)
        return "read" if pick.startswith("reread ") else pick.removeprefix("observe ")


def project(panel, cell, flags, i):
    weak, shared, noise = flags
    key = ("fork", panel, cell, i)
    rows, groups, tape, true = world(key, (0, shared, noise))
    g = rng("model", *key)
    order = list(range(4))
    g.shuffle(order)
    order.remove(true)
    order.insert(g.randrange(2) + 2 * (g.random() < (0.65 if weak else 0.2)), true)
    rows = [tuple(row[k] for k in order) for row in rows]
    seen = tape[:4]
    if g.random() < (0.35 if weak else 0.05):
        seen[0] = (seen[0] + 1) % (3 if panel == "transfer" else 2)
    return Prefix(tuple(r[:2] for r in rows), tuple(seen), tuple(groups)), rows, tape, order.index(true)


def leader(scores):
    return scores.index(min(scores)) if scores.count(min(scores)) == 1 else None


def resolve(p, rows, tape, action):
    # The answer is read only after the target is bound. Expansion adds two
    # hypotheses, but revises the incumbent only on prospective separation.
    old = leader([sum(r[k] != y for r, y in zip(rows[:4], p.observed)) for k in range(2)])
    if action == "stop":
        return old, None
    target = p.options()[action]
    n = 4 if action == "expand" else 2
    if n == 4:
        target = max(target, key=lambda i: sum(rows[i][a] != rows[i][b]
                                              for a in range(4) for b in range(a)))
    start = int(action == "read")
    scores = [sum(rows[i][k] != p.observed[i] for i in range(start, 4))
              + (rows[target][k] != tape[target]) for k in range(n)]
    new = leader(scores)
    if n == 4 and old is not None and (new is None or rows[target][new] != tape[target]
                                        or rows[target][old] == tape[target]):
        new = old
    return new, target


def shard(panel, cell, flags, fit):
    projects = [project(panel, cell, flags, i) for i in range(32)]
    picks = [p.choose("fit", fit) for p, *_ in projects] if fit else []
    matched = picks.copy()
    by_menu = defaultdict(list)
    for i, (p, *_) in enumerate(projects):
        by_menu[tuple(p.options())].append(i)
    for menu, indices in by_menu.items():
        perm = indices.copy()
        rng("shuffle", panel, cell, menu).shuffle(perm)
        for i, j in zip(indices, perm):
            if fit:
                matched[i] = picks[j]
    data = []
    for i, (p, rows, tape, true) in enumerate(projects):
        options = p.options()
        decisions = {k: k if k in options else None for k in ACTIONS}
        decisions.update({k: p.choose(k) for k in ("fixed", "first", "adaptive")})
        if fit:
            decisions.update(fit=picks[i], matched=matched[i])
        results = {k: resolve(p, rows, tape, k) for k in (*options, "stop")}
        initial = outcome(results["stop"][0], true)
        data.append({"prefix": digest(vars(p)), "feature": p.feature(), "before": initial,
                     "unavailable": sorted(set(ACTIONS) - options.keys()), "actions": decisions,
                     "targets": {k: v[1] for k, v in results.items()},
                     "outcomes": {k: outcome(results[a][0], true) if a else "A"
                                  for k, a in decisions.items()}})
    return data


def aggregate(rows, arm):
    labels = [r["outcomes"][arm] for r in rows]
    actions = [r["actions"][arm] for r in rows]
    c = counts(labels)
    cost = sum(sum(COST["prefix"]) + (sum(COST[k]) if k else 0) for k in actions)
    m = ceil(len(rows) / 10)
    return dict(c, tail=sum(sorted(map(VALUE.get, labels))[:m]) / m,
                recall=c["C"] / len(rows), precision=c["C"] / (c["C"] + c["W"]) if c["C"] + c["W"] else None,
                recovered=sum(y == "C" and r["before"] != "C" for r, y in zip(rows, labels)),
                damaged=sum(y != "C" and r["before"] == "C" for r, y in zip(rows, labels)),
                different=sum(k != r["actions"]["fixed"] for r, k in zip(rows, actions)),
                actions=dict(Counter(k or "unavailable" for k in actions)), cost=cost)


def run():
    fit, panels = {}, {}
    for panel in PANELS:
        cells = {cell: shard(panel, cell, flags, fit) for cell, flags in grid()}
        rows = [r for shard_rows in cells.values() for r in shard_rows]
        if panel == "calibration":
            for f in sorted(set(r["feature"] for r in rows)):
                fit[f] = {}
                for k in ACTIONS:
                    sample = [VALUE[r["outcomes"][k]] for r in rows
                              if r["feature"] == f and k not in r["unavailable"]]
                    fit[f][k] = sum(sample) / len(sample)
        panels[panel] = {"cells": cells, "arms": {k: aggregate(rows, k) for k in rows[0]["actions"]}}
    return {"cost": COST, "cap": CAP, "panels": panels, "estimates": {str(k): v for k, v in fit.items()}}


if __name__ == "__main__":
    report = run()
    save("fork", report, Path(__file__), Path(strategies.__file__))
    for name in PANELS[1:]:
        print(name, [(k, r["C"], r["W"], r["A"], r["cost"]) for k, r in report["panels"][name]["arms"].items()])
