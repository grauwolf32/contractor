"""Replay paired G32 translation choices. No model or deployment access."""

import argparse
import hashlib
import json
from pathlib import Path

from field_cycles import MAX_TOKENS, Arm, mismatch, verdict
from field_histories import CASES, MAIN, PANEL, ROWS, TRANSFER, build
from field_preflight import admit, extend, preflight, repair_input, triggers
from regression_replay import cost, grade, infer, require
from translation_fidelity import _forecast, reconstruct, summarize

POLICIES = ("original", "screen", "blind", "guided")


def digest(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(raw.encode()).hexdigest()


def measure_translation(project, source, tag):
    """Check all rule and menu bindings before reusing a measured row."""
    records = project["translations"]
    base = records[source]
    original = project["case"]
    case = original
    registry = base["registry"]
    observed = case["material"]["observations"]
    hidden = project["control"]
    if tag == "guided":
        case, registry = repair_input(original, registry, project["reports"][source])

        def derived(row):
            return {
                **row,
                "values": extend(row["values"], original["vocabulary"]["types"]),
            }

        observed = [derived(row) for row in observed]
        hidden = [derived(row) for row in hidden]
    record = records[source + tag]
    require(record["registry"] == registry, "changed claim")
    for slot in ("menu", "vocabulary"):
        require(
            record["table"][slot + "Digest"] == digest(case[slot]), "changed " + slot
        )
    report = preflight(
        record["rules"]["rules"], observed, case["vocabulary"]["outcomes"]
    )
    if not tag:
        require(project["reports"][source] == report, "signal differs")
    matrix = reconstruct({"case": case, "control": hidden}, record)
    return report, matrix


def update(before, original, after, proposed):
    """Keep immutable source rows. Substitute only eligible improved rows."""
    require(
        before.keys() == original.keys() == after.keys() == proposed.keys(),
        "unaligned versions",
    )
    accepted = [k for k in triggers(before) if admit(before[k], after[k])]
    return {
        k: proposed[k] if k in accepted else row for k, row in original.items()
    }, accepted


def policy(project, arm, mode):
    require(mode in POLICIES, "unknown mode")
    raw = project["arms"][arm]
    shared = project["translations"]
    replay = project
    if arm == Arm.SIMPLE and "unified" in shared:
        replay = {**project, "translations": {**shared, "simple": shared["unified"]}}
    original, usage = infer(replay, arm)
    keys = raw["runs"].copy()
    accepted = []
    removed = []
    source = "unified" if arm == Arm.SIMPLE else "plain"
    signal = triggers(project["reports"].get(source, {}))
    need = mode in ("blind", "guided") and bool(signal)
    if need:
        keys.extend(project["extras"][source + mode])
    total = cost([project["runs"][k] for k in keys])
    ok = raw["delivered"] and usage["delivered"] and total["delivered"]
    if need and source + mode not in project["translations"]:
        ok = False
    actual = [r["observed"] for r in project["control"]]
    issued = [None] * len(actual)
    if ok:
        before, matrix = measure_translation(project, source, "")
        if need:
            after, other = measure_translation(project, source, mode)
            matrix, accepted = update(before, matrix, after, other)
        if mode == "screen":
            removed = [k for k, row in before.items() if "wrong" in row]
        first = len(project["case"]["menu"]["checks"])
        if arm == Arm.SIMPLE:
            pool = [] if "H2" in removed else [matrix["H2"]]
        else:
            track = project["tracks"]["fixed" if arm == Arm.FIXED else "contrast"]
            n = (
                track.get("stop", len(track["answers"]))
                if arm == Arm.CONTRAST
                else len(track["answers"])
            )
            order = [q["id"] for q in project["case"]["menu"]["checks"]]
            probes = {order.index(q["id"]): q["observed"] for q in track["answers"][:n]}
            pool = [
                row
                for k, row in matrix.items()
                if k not in removed
                and any(x is not None for x in row[:first])
                and not any(mismatch(row[i], y) is True for i, y in probes.items())
            ]
            if arm == Arm.REOPEN and track.get("admission", {}).get("accepted"):
                pool.append(
                    reconstruct(project, project["translations"]["reopen"])["H2"]
                )
        issued = [
            verdict([r[first + j] for r in pool], tokens=0) for j in range(len(actual))
        ]
    if mode == "original":
        require(
            original
            == [verdict([x], tokens=total["tokens"], delivered=ok) for x in issued],
            "does not reproduce Server selection",
        )
    gated = issued if total["tokens"] <= MAX_TOKENS else [None] * len(actual)
    return {
        **grade(actual, gated),
        "uncapped": grade(actual, issued)["mask"],
        "over": total["tokens"] > MAX_TOKENS,
        "delivered": ok,
        "tokens": total["tokens"],
        "fee": total["tokens"] - usage["tokens"],
        "marked": signal,
        "accepted": accepted,
        "removed": removed,
    }


def aggregate(rows):
    totals = summarize([r["mask"] for r in rows])
    tp, fp, pos = [sum(r[key] for r in rows) for key in ("tp", "fp", "positive")]
    return {
        **totals,
        "tp": tp,
        "fp": fp,
        "fn": pos - tp,
        "solved": sum(r["correct"] == 8 for r in rows),
        "tokens": sum(r["tokens"] for r in rows),
        "excess": sum(r["over"] for r in rows),
    }


def paired(old, new):
    a = "".join(row["mask"] for row in old)
    b = "".join(row["mask"] for row in new)
    return {
        x + y: sum((u, v) == (x, y) for u, v in zip(a, b, strict=True))
        for x in "+x-"
        for y in "+x-"
    }


def score(data):
    projects = data["projects"]
    require(set(projects) == set(PANEL), "project mismatch")
    result = {}
    for arm in Arm:
        arms = {}
        for mode in POLICIES:
            rows = {n: policy(projects[n], arm, mode) for n in PANEL}
            previous = arms.get("original", {}).get("projects", rows)
            arms[mode] = {
                "projects": rows,
                "overall": aggregate(rows.values()),
                "main": aggregate([rows[n] for n in MAIN]),
                "transfer": aggregate([rows[n] for n in TRANSFER]),
                "without": {
                    k: aggregate([row for n, row in rows.items() if n != k])
                    for k in PANEL
                },
                "changes": paired(previous.values(), rows.values()),
            }
        result[arm] = arms
    return result


def direct_domain(projects, result):
    """Post hoc diagnostic of direct translation coverage, never used for selection."""
    records = {}
    for name in PANEL:
        project = projects[name]
        _, _, fields, _, _, expected = CASES[name]
        inputs = [dict(zip(fields, r, strict=True)) for r in ROWS[name]]
        answers = [expected(*r) for r in ROWS[name]]
        case = project["case"]
        vocabulary = case["vocabulary"]
        records[name] = {}
        for mode in ("original", "guided"):
            row = result[Arm.SIMPLE][mode]["projects"][name]
            use_new = "H2" in row["accepted"]
            tag = "unifiedguided" if use_new else "unified"
            rules = project["translations"][tag]["rules"]["rules"]
            (rule,) = (r for r in rules if r["key"] == "H2")
            values = [extend(x, vocabulary["types"]) if use_new else x for x in inputs]
            guesses = [_forecast(rule, x, vocabulary["outcomes"]) for x in values]
            mask = grade(answers, guesses)["mask"]
            records[name][mode] = summarize([mask])
    return records


def verify(data):
    require(data["lock"]["panel"] == list(PANEL), "panel changed")
    runs = []
    for name, p in data["projects"].items():
        oracle = build(name)
        for k in ("case", "truth", "pair", "holdout"):
            require(
                oracle[k] == p["control" if k == "holdout" else k], "oracle mismatch"
            )
        keys = {k for a in p["arms"].values() for k in a["runs"]}
        keys.update(k for extra in p["extras"].values() for k in extra)
        require(keys == set(p["runs"]), "unpriced Run")
        runs.extend(p["runs"].values())
    require(cost(runs) == data["series"], "series cost")
    runs.extend(
        r for part in data["calibration"].values() for r in part["runs"].values()
    )
    require(cost(runs) == data["physical"], "physical cost")
    for r in runs:
        if r["calls"]:
            require(
                r["traceOK"]
                and r["coverage"] == "complete"
                and r["tokens"] == r["metrics"]
                and r["calls"] == len(r["model"])
                and sum(t["input"] + t["output"] for t in r["model"]) == r["tokens"],
                "unverified model call",
            )
    result = score(data)
    require(result == data["results"], "replay mismatch")
    require(
        direct_domain(data["projects"], result) == data["directDomain"],
        "domain mismatch",
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    report = verify(json.loads(parser.parse_args().data.read_bytes()))
    for arm, methods in report.items():
        print(
            arm.value,
            {mode: spec["overall"]["correct"] for mode, spec in methods.items()},
        )
