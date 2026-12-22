"""Paired X39 search with exact worst-environment scoring and a frozen transfer."""

import itertools
from fractions import Fraction

from panels import BASE, ENV, FLOW, SIMPLE, require

ROUTES = ("repeat", "simple", "local", "uniform", "explore")
FIELDS = ("depth", "margin", "route", "replan", "robust", "joint", "cut")
AG = (0, 2, 0, 0, 1, 1, 20)
CONTROLS = (SIMPLE, BASE, AG, FLOW)
PRIMARY = ENV[:6]
MAX_POLICIES = 16384
CAP = 648704


def budget(policy):
    prefix = 128 * policy[0] if policy[0] else 1380
    return 209920 + prefix * 264 + (prefix - 4 * 128) * 6 + 256 * 270


def check_policy(p):
    require(len(p) == 7 and all(type(x) is int for x in p), "policy type")
    depth, margin, route, replan, robust, joint, cut = p
    require(depth in (0, 4, 5, 6, 7, 8, 9, 10) and -1 <= margin <= 16, "prefix limits")
    require(
        0 <= route < len(ROUTES) and all(x in (0, 1) for x in (replan, robust, joint)),
        "route",
    )
    require(
        not (route == 1 and replan) and 1 <= cut <= 99 and budget(p) <= CAP,
        "budget or cut",
    )


def grid(spec):
    require(set(spec) == set(FIELDS), "grid keys")
    axes = []
    size = 1
    for name in FIELDS:
        axis = spec[name]
        require(type(axis) is list and 1 <= len(axis) <= 99, name)
        require(all(type(x) is int for x in axis) and len(set(axis)) == len(axis), name)
        size *= len(axis)
        require(size <= MAX_POLICIES, "grid limit")
        axes.append(axis)
    result = set(CONTROLS)
    for p in itertools.product(*axes):
        if p[2] == 1 and p[3] == 1:
            continue  # Random new inputs do not depend on weighted leaders.
        check_policy(p)
        result.add(p)
    require(len(result) <= MAX_POLICIES, "grid with controls exceeds limit")
    require(any(p not in CONTROLS for p in result), "no alternative")
    return sorted(result)


def describe(p):
    return dict(zip(FIELDS, p), route_name=ROUTES[p[2]], cost=budget(p))


def passed(t, w, worlds):
    return 5 * t > 4 * 96 * worlds and 7 * t > 93 * w


def check_row(row, worlds):
    t, w, u, success = row
    require(
        all(type(x) is int and x >= 0 for x in row)
        and t + w + u == worlds * 128
        and t <= 96 * worlds
        and success <= worlds,
        "invalid denominators",
    )


def quality(row, worlds):
    check_row(row, worlds)
    t, w, *_ = row
    return (Fraction(t, 96 * worlds), Fraction(t, t + w) if t + w else None)


def worst(rows, worlds):
    # All environments share the recall denominator. Cross-multiply to
    # compare precision exactly and construct just the two final fractions.
    require(len(rows) == len(ENV), "missing environment")
    for row in rows:
        check_row(row, worlds)
    fewest = 96 * worlds
    right, published = 1, 1
    for t, w, _, _ in rows[: len(PRIMARY)]:
        fewest = min(fewest, t)
        if t + w == 0 or t * published < right * (t + w):
            right, published = t, t + w
    return Fraction(fewest, 96 * worlds), (
        Fraction(right, published) if published else None
    )


def inspect(rows, worlds):
    data = {}
    for env, row in zip(ENV, rows, strict=True):
        t, w, u, success = row
        recall, precision = quality(row, worlds)
        data[env] = {
            "correct": t,
            "wrong": w,
            "silent": u,
            "passing_worlds": success,
            "worlds": worlds,
            "recall": float(recall),
            "precision": float(precision) if precision is not None else None,
            "passed": passed(t, w, worlds),
        }
    return data


def order_key(policy, rows, worlds):
    # Reject all rounded threshold comparisons. Empty publications cannot qualify.
    r, precision = worst(rows, worlds)
    p = precision or Fraction(0)
    tier = (
        2 if r > Fraction(4, 5) and p > Fraction(93, 100) else int(r > Fraction(4, 5))
    )
    a, b = (p, r) if tier == 1 else (r, p)
    simple = CONTROLS.index(policy) if policy in CONTROLS else len(CONTROLS)
    return (-tier, -a, -b, budget(policy), simple, policy)


def choose(policies, totals, worlds):
    require(len(totals) == len(policies) > 0 and worlds > 0, "selection size")
    keys = [
        order_key(p, rows, worlds) for p, rows in zip(policies, totals, strict=True)
    ]
    return sorted(range(len(keys)), key=keys.__getitem__), sum(k[0] == -2 for k in keys)


def independent(development, transfer):
    require(
        development.source == "develop" and transfer.source == "transfer",
        "fresh split required",
    )
    require(development.models == transfer.models, "model drift")
    for field in ("family", "seed", "table", "sha256"):
        dev = {p[field] for p in development.projects}
        require(
            not dev.intersection(p[field] for p in transfer.projects),
            f"overlap {field}",
        )


def add_counts(totals, rows):
    """Combine four linked worlds for each environment without changing the denominator."""
    require(len(rows) == 32, "wrong world count")
    for index, (t, w, u) in enumerate(rows):
        if not (0 <= t <= 96 and w >= 0 and u >= 0 and t + w + u == 128):
            raise ValueError("invalid project counts")
        row = totals[index % 8]
        row[0] += t
        row[1] += w
        row[2] += u
        row[3] += passed(t, w, 1)
