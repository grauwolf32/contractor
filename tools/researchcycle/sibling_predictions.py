"""G18. Selection sees only the two forecast strings. Truth is evaluator-only."""

import re
from collections import Counter

CAP = 131_072
SIZE = 6


def validate(value):
    if not isinstance(value, str) or re.fullmatch(r"[01?]{6}", value) is None:
        raise ValueError("expected six binary or unknown predictions")
    return value


def split_positions(left, right):
    validate(left)
    validate(right)
    return [
        i
        for i, (x, y) in enumerate(zip(left, right, strict=True), 1)
        if x != y and "?" not in (x, y)
    ]


def select(left, right):
    choices = split_positions(left, right)
    return choices[0] if choices else 0


def parent_labels(submissions):
    """Diagnose missing family parents without inventing a root link."""
    result = {}
    for author, values in submissions.items():
        if "root" in values:
            raise ValueError("root is reserved")
        for name, parent in values.items():
            label = (author, name)
            if parent == "root":
                result[label] = "root"
            elif parent is None:
                result[label] = None
            elif parent in values and values[parent] == "root" and parent != name:
                result[label] = (author, parent)
            else:
                raise ValueError("missing local family")
    return result


def score(truth, forecasts=None, decision=None):
    valid = split_positions(*truth)
    row = Counter(
        n=1,
        eligible=int(bool(valid)),
        impossible=int(not valid),
        opportunities=len(valid),
    )
    if forecasts is None:
        if decision is not None:
            raise ValueError("missing table")
        row["missing"] = 1
        return dict(row)
    marks = split_positions(*forecasts)
    pick = select(*forecasts) if decision is None else decision
    if type(pick) is not int or not 0 <= pick <= SIZE:
        raise ValueError("invalid choice")
    good = pick in valid
    exact = good and all(
        t[pick - 1] == f[pick - 1] for t, f in zip(truth, forecasts, strict=True)
    )
    row.update(
        delivered=1,
        correct=int(good),
        exact=int(exact),
        false=int(bool(pick) and not good),
        uncertainPick=int(bool(pick) and any(t[pick - 1] == "?" for t in truth)),
        correctStop=int(not pick and not valid),
        refused=int(not pick),
        missed=int(not pick and bool(valid)),
        inconsistent=int(bool(pick) and pick not in marks),
        found=int(bool(set(marks) & set(valid))),
        falseMarks=len(set(marks) - set(valid)),
        trueMarks=len(set(marks) & set(valid)),
        predictedMarks=len(marks),
        lostChoice=int(not good and bool(set(marks) & set(valid))),
        wrongKnown=int(
            bool(pick) and not good and all(t[pick - 1] != "?" for t in truth)
        ),
    )
    for t, f in zip(truth, forecasts, strict=True):
        for x, y in zip(t, f, strict=True):
            row["forecastCount"] += 1
            row["accurate"] += int(x == y)
            row["unknown"] += int(x == "?")
            row["invented"] += int(x == "?" and y != "?")
            row["unresolved"] += int(y == "?")
    return dict(row)


def totals(rows):
    c = Counter()
    for row in rows:
        c.update(row)
    if c["n"] != c["missing"] + c["correct"] + c["false"] + c["refused"]:
        raise ValueError("denominator")
    if c["eligible"] + c["impossible"] != c["n"]:
        raise ValueError("eligibility")

    def ratio(a, b):
        return a / b if b else None

    t, w = c["correct"], c["false"]
    return dict(
        c,
        recall=ratio(t, c["eligible"]),
        precision=ratio(t, t + w),
        passes=bool(
            c["eligible"] and t * 100 > c["eligible"] * 80 and t * 100 > (t + w) * 93
        ),
        randomExpected=c["opportunities"] / SIZE,
    )
