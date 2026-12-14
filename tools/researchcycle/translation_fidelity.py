"""Offline G30R scoring. No model calls, discovery of rules or selection by truth.

Rows are paired by their frozen IDs. None is an abstention. Each reference
cell describes the literal claim, even when the claim is false in the world.
"""

from collections import Counter
from itertools import combinations
from statistics import mean


def same(a, b):
    return type(a) is type(b) and a == b


def classify(reference, forecast):
    if reference is None:
        return "open" if forecast is None else "invented"
    if forecast is None:
        return "omitted"
    return "preserved" if same(reference, forecast) else "contradicted"


def fidelity(reference, forecast):
    """Count cells and the fate of testable disagreements at fixed inputs."""
    if not reference or reference.keys() != forecast.keys():
        raise ValueError("unpaired hypotheses")
    sizes = {len(row) for matrix in (reference, forecast) for row in matrix.values()}
    if len(sizes) != 1 or 0 in sizes:
        raise ValueError("unpaired inputs")
    items = Counter()
    for key in reference:
        for a, b in zip(reference[key], forecast[key], strict=True):
            items[classify(a, b)] += 1
    for a, b in combinations(reference, 2):
        for x, y, u, v in zip(
            reference[a], reference[b], forecast[a], forecast[b], strict=True
        ):
            if x is None or y is None or same(x, y):
                continue
            if u is None or v is None or same(u, v):
                items["lost_split"] += 1
            elif same(x, u) and same(y, v):
                items["faithful_split"] += 1
            else:
                items["distorted_split"] += 1
    return dict(items)


def consensus(forecasts, members, *, require_all):
    """Read each individual surviving version. An empty vote always abstains."""
    observed = [forecasts[k] for k in members if forecasts[k] is not None]
    if not observed or (require_all and len(observed) != len(members)):
        return None
    return observed[0] if all(same(v, observed[0]) for v in observed) else None


def replay(rows, comparisons, values, *, require_all):
    """Three fixed prefix scores. Never score a missing delivery as a win."""
    if not rows or len(comparisons) > 3:
        raise ValueError("expected controls and up to two observations")
    for j, state in enumerate(comparisons):
        if state["observations"] != j:
            raise ValueError("missing comparison prefix")
    result = []
    for turn in range(3):
        live = []
        if comparisons:
            state = comparisons[min(turn, len(comparisons) - 1)]
            live = [k for group in state["classes"] for k in group["members"]]
        outcome = []
        for i, row in enumerate(rows):
            votes = {k: values[k][i] for k in live}
            pred = consensus(votes, live, require_all=require_all)
            outcome.append(
                "-" if pred is None else "+" if same(pred, row["observed"]) else "x"
            )
        result.append("".join(outcome))
    return result


def summarize(masks):
    text = "".join(masks)
    if not text or set(text) - set("+-x"):
        raise ValueError("missing or invalid score")
    ok, wrong, skipped = (text.count(c) for c in "+x-")
    return {
        "correct": ok,
        "wrong": wrong,
        "skipped": skipped,
        "recall": ok / len(text),
        "precision": ok / (ok + wrong) if ok + wrong else None,
    }


def paired_recall(projects):
    """Equal project weights. Drop whole families together for sensitivity."""
    if not projects:
        raise ValueError("missing panel")
    delta = {}
    for key, (family, plain, checked) in projects.items():
        if not family or not plain or len(plain) != len(checked):
            raise ValueError("unpaired controls")
        delta[key] = summarize([checked])["recall"] - summarize([plain])["recall"]
    families = {p[0] for p in projects.values()}
    return {
        "project": delta,
        "mean": mean(delta.values()),
        "minus_family": {
            name: mean(d for k, d in delta.items() if projects[k][0] != name)
            for name in sorted(families)
            if len(families) > 1
        },
    }


def _forecast(rule, fields, outcomes):
    # Independent evaluation of the small comparison vocabulary on hidden rows.
    import operator

    compare = {
        "eq": operator.eq,
        "ne": operator.ne,
        "gt": operator.gt,
        "ge": operator.ge,
        "lt": operator.lt,
        "le": operator.le,
    }

    def matches(terms):
        for term in terms:
            x, y = fields[term["field"]], term["value"]
            if type(x) is not type(y):
                raise ValueError("untyped comparison")
            if not compare[term["op"]](x, y):
                return False
        return True

    if not matches(rule["appliesIf"]):
        return None
    ids = {case["expect"] for case in rule["cases"] if matches(case["when"])}
    return outcomes[ids.pop()] if len(ids) == 1 else None


def reconstruct(project, arm):
    """Rebuild the prediction matrix, cross-checking the live menu before scoring."""
    case = project["case"]
    menu = case["menu"]["checks"]
    rows = menu + project["control"]
    actual = arm["table"]
    keys = [v["key"] for v in actual["versions"]]
    if keys != [h["key"] for h in arm["rules"]["rules"]] or len(set(keys)) != len(keys):
        raise ValueError("changed registry")
    matrix = {
        rule["key"]: [
            _forecast(rule, row["values"], case["vocabulary"]["outcomes"])
            for row in rows
        ]
        for rule in arm["rules"]["rules"]
    }
    for i, (q, entry) in enumerate(zip(menu, actual["checks"], strict=True)):
        if q["id"] != entry["id"] or matrix.keys() != entry["predictions"].keys():
            raise ValueError("changed question")
        for key, cell in entry["predictions"].items():
            if not same(cell.get("value"), matrix[key][i]):
                raise ValueError("forecast differs from live table")
    return matrix


def check_evidence(data):
    """Reproduce both external decisions and paired estimates from stored rules."""
    panels = {}
    for panel, names in (
        ("transfer", data["lock"]["family"]),
        ("repeat", data["lock"]["repeat"]),
    ):
        scores = {"strict": {}, "known": {}}
        totals = {"plain": Counter(), "checked": Counter()}
        for name in names:
            project = data["projects"][name]
            rows = project["control"]
            forecasts = project["translations"]
            pins = set()
            for arm, rec in forecasts.items():
                values = {}
                if rec["table"] is not None:
                    pins.add(
                        tuple(
                            rec["table"][k]
                            for k in (
                                "registryDigest",
                                "menuDigest",
                                "vocabularyDigest",
                            )
                        )
                    )
                    matrix = reconstruct(project, rec)
                    if panel == "transfer":
                        hits = fidelity(project["reference"], matrix)
                        if hits != rec["fidelity"]:
                            raise ValueError("semantic score mismatch")
                        totals[arm].update(hits)
                    values = {k: v[-len(rows) :] for k, v in matrix.items()}
                for key in scores:
                    score = replay(
                        rows, rec["comparisons"], values, require_all=key == "strict"
                    )
                    if score != rec[key]:
                        raise ValueError("control score mismatch")
            if len(pins) > 1:
                raise ValueError("different paired inputs")
            for key, masks in scores.items():
                masks[name] = (
                    project["family"],
                    forecasts["plain"][key][-1],
                    forecasts["checked"][key][-1],
                )
        panels[panel] = {}
        for key, masks in scores.items():
            paired = paired_recall(masks)
            if paired != data[panel][key]:
                raise ValueError("paired estimates differ")
            panels[panel][key] = paired
            for index, arm in enumerate(("plain", "checked"), start=1):
                aggregate = summarize([p[index] for p in masks.values()])
                if (
                    aggregate != data[panel][arm][key][-1]
                    or totals[arm] != data[panel][arm]["semantics"]
                ):
                    raise ValueError("panel totals differ")
                panels[panel][key][arm] = aggregate
    return panels


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(
        description="Check G30R evidence and print paired scores."
    )
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    print(json.dumps(check_evidence(json.loads(args.evidence.read_bytes())), indent=2))
