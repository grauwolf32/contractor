"""Public phase of G40. No labels or new readings are needed for selection."""

import hashlib
import json
from itertools import combinations

KEYS = ("amber", "jade", "opal", "ruby")
LIMIT = 98304
ARMS = ("FC", "FL", "GC", "GL")


def packed(x):
    return json.dumps(
        x, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def digest(x):
    return "sha256:" + hashlib.sha256(packed(x)).hexdigest()


def require(ok, label):
    if not ok:
        raise ValueError(label)


def valid_menu(out, seen):
    if not isinstance(out, dict) or set(out) != {"questions"}:
        return False
    q = out["questions"]
    return (
        isinstance(q, list)
        and len(q) == 4
        and all(
            isinstance(t, list)
            and len(t) == 3
            and all(type(v) is int and 0 <= v <= 5 for v in t)
            and t not in seen
            for t in q
        )
        and len({tuple(t) for t in q}) == 4
    )


def selected(out):
    if (
        isinstance(out, dict)
        and set(out) == {"choice"}
        and type(out["choice"]) is int
        and 1 <= out["choice"] <= 4
    ):
        return out["choice"] - 1
    return None


def quality(row):
    y = row["predictions"]
    return [sum(y.count(v) == 1 for v in y), sum(a != b for a, b in combinations(y, 2))]


def first_split(menu):
    return next((i for i, row in enumerate(menu) if quality(row)[1]), None)


def snapshot(info, row, answer, closed=False):
    """Reviewer sees the same prefix and selected forecast, never the menu provenance."""
    goal = (
        "Identify the deterministic rule. Measurements are exact. "
        "Alternatives may be incomplete. Leave open if the evidence is insufficient."
    )
    if closed:
        goal = (
            "Identify which of the four rules runs the device. Exactly one of these four rules "
            "is guaranteed to be installed. Readings are exact. Leave open if the evidence cannot distinguish them."
        )
    versions = [{"id": "hypothesis_" + k, "key": k, "revision": 1} for k in KEYS]
    candidates = [
        {
            "key": k + "@1",
            "producer": "author",
            "rule": r,
            "scope": info["domain"],
            "assumptions": "One stable deterministic mapping",
            "reserve": False,
        }
        for k, r in zip(KEYS, info["rules"], strict=True)
    ]
    checks = []
    observed = []
    for x, value in info["known"]:
        checks.append((x, [value] * 4))
        observed.append(value)
    checks.append((row["input"], row["predictions"]))
    observed.append(answer)
    vocab = list(range(16))
    qs = [
        {
            "id": f"q{j}",
            "group": f"reading{j}",
            "channel": "evidence",
            "question": f"Evaluate [a,b,c]={x}",
            "outcomes": vocab,
            "predictions": {k: {"value": y} for k, y in zip(KEYS, ys, strict=True)},
        }
        for j, (x, ys) in enumerate(checks, 1)
    ]
    table = {
        "schema": "contractor.research.table.v1",
        "goal": goal,
        "versions": versions,
        "registryDigest": digest(versions),
        "rulesDigest": digest(candidates),
        "vocabularyDigest": digest(vocab),
        "menuDigest": digest([q["question"] for q in qs]),
        "checks": qs,
    }
    obs = [
        {
            "schema": "contractor.research.answer.v1",
            "treeDigest": digest(table),
            "id": q["id"],
            "observed": y,
        }
        for q, y in zip(qs, observed, strict=True)
    ]
    return {
        "schema": "contractor.research.state.v1",
        "sourceDigest": digest(info),
        "goal": goal,
        "turn": 0,
        "menu": [],
        "history": [],
        "candidates": candidates,
        "table": table,
        "observations": obs,
    }
