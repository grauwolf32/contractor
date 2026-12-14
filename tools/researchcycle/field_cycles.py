"""G31 external controller over immutable Contractor tables.

The caller supplies model proposals, sealed Server comparisons and measured
receipts. Only the evaluator sees control rows. No label enters query choice.
"""

from enum import StrEnum


class Arm(StrEnum):
    SIMPLE = "simple"
    FIXED = "fixed"
    CONTRAST = "contrast"
    REOPEN = "reopen"


MAX_TOKENS = 262_144
MAX_CHECKS = 2


def select(arm, menu, asked, *, choice=None, decision=None):
    """Use the next fixed question, the Worker's pick or the Server's pick."""
    arm = Arm(arm)
    if not menu or len(set(menu)) != len(menu) or len(set(asked)) != len(asked):
        raise ValueError("invalid menu or repeated receipt")
    if not set(asked) <= set(menu):
        raise ValueError("question outside menu")
    if len(asked) >= MAX_CHECKS or len(menu) == len(asked):
        return None
    if arm == Arm.FIXED:
        return next(key for key in menu if key not in asked)
    if arm != Arm.SIMPLE:
        if decision is None or decision["observations"] != len(asked):
            raise ValueError("stale comparison")
        if decision["kind"] in {"stop", "clarify", "expand"}:
            return None
        if decision["kind"] not in {"discriminate", "verify"}:
            raise ValueError("unexpected advice")
        choice = decision["choice"]
    if choice not in menu or choice in asked:
        raise ValueError("unavailable question")
    return choice


def survivors(decision):
    return [k for group in decision["classes"] for k in group["members"]]


def leader(table, decision):
    """Rank by prior support, then breadth on the public menu and ordinal."""
    pool = {
        key: group["supportGroups"]
        for group in decision["classes"]
        for key in group["members"]
    }
    rows = table["checks"]

    def rank(k):
        count = sum("value" in r["predictions"][k] for r in rows)
        return (-pool[k], -count, int(k[1:]))

    return min(pool, key=rank, default=None)


def mismatch(prediction, observed):
    if prediction is None:
        return None
    return type(prediction) is not type(observed) or prediction != observed


def reopen(decision, errors):
    """One bounded repair. Exhaustion and two observed misses are distinct."""
    if len(errors) != decision["observations"] or len(errors) > MAX_CHECKS:
        raise ValueError("unpaired probe history")
    if decision["kind"] == "expand" and not survivors(decision):
        return "exhausted"
    if len(errors) == MAX_CHECKS and all(v is True for v in errors):
        return "two_misses"
    return None


def admit_repair(votes, actual):
    """A proposed rule must predict both measured outcomes correctly."""
    return len(actual) == len(votes) == MAX_CHECKS and all(
        mismatch(x, y) is False for x, y in zip(votes, actual, strict=True)
    )


def verdict(votes, *, tokens, delivered=True, strict=False):
    """An unpriced, undelivered or over-budget conclusion is not scored as issued."""
    if not delivered or tokens is None or not 0 <= tokens <= MAX_TOKENS:
        return None
    concrete = [v for v in votes if v is not None]
    if not concrete or (strict and len(concrete) < len(votes)):
        return None
    first = concrete[0]
    return first if all(mismatch(v, first) is False for v in concrete) else None
