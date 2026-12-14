"""G32 fixed preflight policies. No truth from a probe or holdout enters the gate."""

from copy import deepcopy
from itertools import combinations

from field_cycles import mismatch
from translation_fidelity import _forecast


def state(rule, fields, outcomes):
    # The existing scalar evaluator maps both forms of silence to None.
    # A constant in the same scope distinguishes them without a second grammar.
    if rule["appliesIf"]:
        probe = {
            "appliesIf": rule["appliesIf"],
            "cases": [{"expect": "inside", "when": []}],
        }
        if _forecast(probe, fields, {"inside": True}) is None:
            return {"outside": True}
    value = _forecast(rule, fields, outcomes)
    return {"unknown": True} if value is None else {"value": value}


def preflight(rules, examples, outcomes):
    """Classify disagreements with exact facts. A disagreement has no assigned cause."""
    result = {}
    for rule in rules:
        key = rule["key"]
        if key in result:
            raise ValueError("duplicate key")
        marks = []
        for row in examples:
            if row.get("channel", "fact") != "fact":
                marks.append("evidence")
                continue
            cell = state(rule, row["values"], outcomes)
            if "value" in cell:
                marks.append(
                    "wrong" if mismatch(cell["value"], row["observed"]) else "right"
                )
            else:
                marks.append(next(iter(cell)))
        result[key] = marks
    return result


def triggers(report):
    """Only substantive claims are eligible. H1 is the pinned nonpredictive seed."""
    return [
        k
        for k, log in report.items()
        if k != "H1" and ("wrong" in log or "unknown" in log)
    ]


def admit(old, new):
    """Do not reject a faithfully translated alternative just for being wrong.

    A substitute must retain all confirmed rows and scope, improve coverage of
    exact facts and have no explicit disagreement left on them.
    """
    if len(old) != len(new):
        raise ValueError("unpaired examples")
    if "wrong" in new or new.count("right") <= old.count("right"):
        return False
    return all(
        (a != "right" or b == "right")
        and (a == "outside") == (b == "outside")
        and (a == "evidence") == (b == "evidence")
        for a, b in zip(old, new, strict=True)
    )


def relations(types):
    pairs = {}
    for a, b in combinations(sorted(types), 2):
        if types[a] != types[b]:
            continue
        key = f"cmp_{a}_{b}"
        if len(types) + len(pairs) >= 8 or key in types or key in pairs:
            raise ValueError("comparison vocabulary overflow or collision")
        pairs[key] = (a, b)
    return pairs


def extend(values, types):
    out = dict(values)
    for k, (a, b) in relations(types).items():
        x, y = values[a], values[b]
        if type(x) is not type(y):
            raise ValueError("mixed types")
        if types[a] == "integer":
            out[k] = "less" if x < y else "greater" if x > y else "equal"
        else:
            out[k] = "equal" if x == y else "different"
    return out


def repair_input(case, registry, report):
    """Build a derived card view, keeping all identities and claims unchanged."""
    if not triggers(report):
        raise ValueError("no triggered cards")
    raw = case["vocabulary"]["types"]
    out = deepcopy(case)
    cards = deepcopy(registry)
    for k, (a, b) in relations(raw).items():
        choices = "less, equal, greater" if raw[a] == "integer" else "equal, different"
        out["fields"][k] = f"Comparison of {a} to {b}. Values: {choices}."
        out["vocabulary"]["types"][k] = "string"
    cards["fields"] = dict(out["fields"])
    for row in out["menu"]["checks"]:
        row["values"] = extend(row["values"], raw)
    feedback = " ".join(
        f"{k}: {report[k].count('wrong')} conflicts, {report[k].count('unknown')} gaps."
        for k in triggers(report)
    )
    out["vocabulary"]["goal"] += (
        " Review the original claims for translation loss on known examples. "
        + feedback
        + " Preserve the claim even if it is wrong. Use the derived comparison fields for relations. "
        "Values are literals. Encode explicit complements. Leave unstated outcomes open."
    )
    if len(out["vocabulary"]["goal"].encode()) > 1024:
        raise ValueError("feedback too long")
    return out, cards
