"""Recheck G31 from recorded Run outputs. Does not contact a model or a demo."""

import argparse
import hashlib
import json
from decimal import Decimal
from itertools import combinations
from pathlib import Path

from field_cycles import (
    Arm,
    admit_repair,
    leader,
    mismatch,
    reopen,
    select,
    survivors,
    verdict,
)
from translation_fidelity import _forecast, reconstruct, summarize


def require(ok, message):
    if not ok:
        raise ValueError(message)


def grade(actual, issued):
    pairs = list(zip(actual, issued, strict=True))
    mask = "".join(
        "-" if y is None else "x" if mismatch(y, x) else "+" for x, y in pairs
    )
    tp = sum(x is True and y is True for x, y in pairs)
    fp = sum(x is False and y is True for x, y in pairs)
    positives = sum(x is True for x in actual)
    return {
        "mask": mask,
        **summarize([mask]),
        "positive": positives,
        "tp": tp,
        "fp": fp,
        "change_recall": tp / positives if positives else None,
        "change_precision": tp / (tp + fp) if tp + fp else None,
    }


def cost(runs):
    require(len({x["run"] for x in runs}) == len(runs), "duplicate Run")
    complete = all(
        x["traceOK"]
        and x["tokens"] == x["metrics"]
        and (not x["calls"] or x["coverage"] == "complete")
        for x in runs
    )
    return {
        "count": len(runs),
        "calls": sum(r["calls"] for r in runs),
        "tokens": sum(r["tokens"] for r in runs),
        "costUSD": str(sum(Decimal(r["cost"] or 0) for r in runs)),
        "delivered": complete and all(r["state"] == "succeeded" for r in runs),
    }


def baseline_errors(project):
    """Count contradicted original rows per version without hidden answers."""
    case = project["case"]
    outcomes = case["vocabulary"]["outcomes"]
    diagnoses = {}
    for rule in project["translations"]["plain"]["rules"]["rules"]:
        wrong = 0
        for obs in case["material"]["observations"]:
            v = _forecast(rule, obs["values"], outcomes)
            wrong += mismatch(v, obs["observed"]) is True
        diagnoses[rule["key"]] = wrong
    return diagnoses


def infer(project, arm, *, strict=False, unbounded=False, screen=False):
    """Build the decision using public records. Hidden truth is used only in grade."""
    arm = Arm(arm)
    subject = project["case"]
    menu = {q["id"]: q["values"] for q in subject["menu"]["checks"]}
    rows = project["control"]
    info = project["arms"][arm]
    usage = cost([project["runs"][k] for k in info["runs"]])
    if not info["delivered"]:
        return [None] * len(rows), usage
    key = "simple" if arm == Arm.SIMPLE else "plain"
    record = project["translations"][key]
    matrix = reconstruct(project, record)
    asked = []
    errors = []
    if arm == Arm.SIMPLE:
        for index, pick in enumerate(project["steps"]):
            q = select(arm, menu, asked, choice=pick["choice"])
            if q is None:
                require(index == 2 and pick["choice"] == "done", "missing final rule")
            else:
                require(pick["observed"] == project["truth"][q], "wrong direct answer")
                asked.append(q)
        require(len(project["steps"]) == 3, "incomplete direct cycle")
        votes = [matrix["H2"]]
    else:
        track = project["tracks"]["fixed" if arm == Arm.FIXED else "contrast"]
        stop = track.get("stop")
        n = len(track["pins"])
        if arm == Arm.CONTRAST and stop is not None:
            n = stop
        decisions = track["comparisons"]
        table = record["table"]
        checks = {q["id"]: q["predictions"] for q in table["checks"]}
        for j in range(n):
            advice = decisions[j]
            policy = Arm.FIXED if stop is not None and j >= stop else arm
            q = select(policy, menu, asked, decision=advice)
            pin = track["pins"][j]
            k = leader(table, advice)
            pred = checks[q][k].get("value") if k is not None else None
            require(
                pin["id"] == q
                and pin["digest"] == advice["treeDigest"]
                and pin["leader"] == k
                and mismatch(pred, pin["predicted"]) is not True
                and (pred is None) == (pin["predicted"] is None),
                "prediction not frozen",
            )
            answer = track["answers"][j]
            encoded = json.dumps(answer, sort_keys=True, separators=(",", ":")).encode()
            digest = "sha256:" + hashlib.sha256(encoded).hexdigest()
            require(
                answer["id"] == q
                and answer["treeDigest"] == pin["digest"]
                and answer["observed"] == project["truth"][q]
                and track["receipts"][j]["sourceDigest"] == digest
                and track["receipts"][j]["receiptId"],
                "unpaired receipt",
            )
            errors.append(mismatch(pred, answer["observed"]))
            asked.append(q)
        final = decisions[n]
        require(final["observations"] == n, "stale decision")
        errors_on_log = baseline_errors(project) if screen else {}
        votes = [matrix[k] for k in survivors(final) if not errors_on_log.get(k)]
        if arm == Arm.REOPEN:
            reason = "exhausted" if stop is not None else reopen(final, errors)
            require(reason == track["result"]["reason"], "incorrect trigger")
            if reason:
                repair = reconstruct(project, project["translations"]["reopen"])["H2"]
                predicted = [repair[list(menu).index(q)] for q in asked]
                actual = [track["answers"][i]["observed"] for i in range(n)]
                accepted = admit_repair(predicted, actual)
                require(accepted == track["admission"]["accepted"], "invalid admission")
                if accepted:
                    votes.append(repair)
    return [
        verdict(
            [x[len(menu) + j] for x in votes],
            strict=strict,
            tokens=0 if unbounded else usage["tokens"],
            delivered=usage["delivered"],
        )
        for j in range(len(rows))
    ], usage


def score(data, *, strict=False, unbounded=False, screen=False):
    panel = data["lock"]["panel"]
    require(len(set(panel)) == len(panel) == len(data["projects"]), "project coverage")
    results = {}
    for arm in Arm:
        projects = {}
        all_truth = []
        all_issued = []
        for name in panel:
            project = data["projects"][name]
            before, after = project["pair"]
            rows = project["case"]["material"]["observations"]
            labels = [r["observed"] for r in rows] + [
                project["truth"][q["id"]] for q in project["case"]["menu"]["checks"]
            ]
            control = [row["observed"] for row in project["control"]]
            expected = [
                x != y for x, y in zip(before["values"], after["values"], strict=True)
            ]
            require(len(control) == 8 and labels + control == expected, "wrong oracle")
            issued, usage = infer(
                project, arm, strict=strict, unbounded=unbounded, screen=screen
            )
            projects[name] = {**grade(control, issued), "usage": usage}
            all_truth.extend(control)
            all_issued.extend(issued)
        results[arm] = {
            "projects": projects,
            "tokens": sum(r["usage"]["tokens"] for r in projects.values()),
            "overall": grade(all_truth, all_issued),
            "without": {
                name: summarize([p["mask"] for k, p in projects.items() if k != name])
                for name in panel
            },
        }
    return results


def fixed_pairs(project):
    """Descriptive only. Reuse an existing GLM pool with every pair of exact facts."""
    if "plain" not in project["translations"]:
        return None
    record = project["translations"]["plain"]
    matrix = reconstruct(project, record)
    menu = record["table"]["checks"]
    require(len(menu) == 6 and all(q["channel"] == "fact" for q in menu), "menu")
    ids = [q["id"] for q in menu]
    expected = [r["observed"] for r in project["control"]]
    result = {}
    for pair in combinations(range(len(ids)), 2):
        eligible = [
            seq
            for seq in matrix.values()
            if any(x is not None for x in seq[: len(ids)])
            and all(
                mismatch(seq[i], project["truth"][ids[i]]) is not True for i in pair
            )
        ]
        issued = [
            verdict([s[len(ids) + j] for s in eligible], tokens=0)
            for j in range(len(expected))
        ]
        result["+".join(ids[i] for i in pair)] = grade(expected, issued)["mask"]
    return result


def matched(data):
    """Replace A with the full-policy diagnostic across every case, never best of two."""
    panel = {}
    for key, entry in data["projects"].items():
        copy = dict(entry)
        bindings = entry["translations"].copy()
        if "unified" in bindings:
            bindings["simple"] = bindings["unified"]
        else:
            bindings.pop("simple", None)
        copy["translations"] = bindings
        copy["steps"] = entry["unifiedSteps"]
        copy["arms"] = {**entry["arms"], Arm.SIMPLE: entry["unifiedArm"]}
        panel[key] = copy
    return score({**data, "projects": panel})[Arm.SIMPLE]


def verify_usage(data):
    """Preserve the unique physical Run denominator across shared arms."""
    groups = {
        "series": [],
        "supplement": [],
        "interrupted": [],
        "pilot": [r for p in data["calibration"].values() for r in p.values()],
    }
    for p in data["projects"].values():
        primary = {k for a in p["arms"].values() for k in a["runs"]}
        diagnostic = p["unifiedArm"]["runs"]
        early = p["preAllocationFailures"]
        require(set(p["runs"]) == primary.union(diagnostic, early), "unassigned Run")
        groups["series"].extend(p["runs"][k] for k in primary)
        groups["supplement"].extend(p["runs"][k] for k in diagnostic)
        groups["interrupted"].extend(p["runs"][k] for k in early)
    groups["physical"] = [run for runs in groups.values() for run in runs]
    for group, records in groups.items():
        key = group if group == "physical" else group + "Usage"
        for field, value in cost(records).items():
            require(data[key][field] == value, f"{key} mismatch in {field}")
    for run in groups["physical"]:
        calls = run.get("model", [])
        require(len(calls) == run["calls"], "missing model usage")
        for field in ("input", "output"):
            require(sum(c[field] for c in calls) == run[field], "usage mismatch")
        if calls:
            require(
                run["traceOK"]
                and run["coverage"] == "complete"
                and run["input"] + run["output"] == run["tokens"] == run["metrics"],
                "incomplete traces or costs",
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    evidence = json.loads(args.data.read_bytes())
    verify_usage(evidence)
    require(evidence["supplement"] == matched(evidence), "direct control mismatch")
    for name, project in evidence["projects"].items():
        pairs = fixed_pairs(project)
        require(pairs == evidence["pairReplay"][name], "order sensitivity mismatch")
        if not pairs:
            continue
        for arm in [Arm.FIXED, Arm.CONTRAST]:
            path = project["tracks"][arm]
            if (
                project["arms"][arm]["delivered"]
                and len(path["pins"]) == 2
                and path.get("stop") is None
            ):
                key = "+".join(sorted(p["id"] for p in path["pins"]))
                require(
                    pairs[key] == evidence["raw"][arm]["projects"][name]["mask"],
                    "server path mismatch",
                )
    for key, options in [
        ("primary", {}),
        ("strict", {"strict": True}),
        ("raw", {"unbounded": True}),
        ("screened", {"screen": True}),
    ]:
        result = score(evidence, **options)
        require(evidence[key] == result, "aggregate mismatch")
        print(key, {arm.value: row["overall"]["mask"] for arm, row in result.items()})


if __name__ == "__main__":
    main()
