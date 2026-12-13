"""Audit one bounded, closed series of paid original/summary handoffs. No network."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from research_context import count, decode, outcomes, require, shape, string, usage

MAX_CASES = 64
MAX_READS = 8
MAX_CALLS = 3 + 3 * MAX_READS
MAX_LINE = 64 << 10
ARMS = ("raw", "note", "rescue")


def validate_call(call):
    shape(call, ["kind", "limit", "finish", "usage"])
    require(call["kind"] in ("select", "create", "read", "restore"))
    require(count(call["limit"]) and call["limit"] > 0)
    require(call["finish"] in ("stop", "length"))
    stats = call["usage"]
    charge = usage({"expected_calls": 1, "calls": [stats]})
    if stats.get("output_tokens") is not None:
        require(stats["output_tokens"] <= call["limit"])
    complete = all(stats.get(k) is not None for k in ("input_tokens", "output_tokens"))
    return charge["observed_tokens"], complete


def charge(calls, ids, used, budget, totals):
    for key in ids:
        require(key in calls and key not in used)
        used.add(key)
        call = calls[key]
        cost, complete = validate_call(call)
        totals["incomplete"] += int(not complete)
        if cost is not None:
            totals["observed"] += cost
            totals[call["kind"]] += cost
            totals["measured"] += 1
        totals["calls"] += 1
        totals["truncated"] += int(call["finish"] == "length")
        if call["finish"] == "length":
            totals[call["kind"] + "_truncated"] += 1
        for k in ("input_tokens", "output_tokens"):
            if call["usage"].get(k) is not None:
                totals[k] += call["usage"][k]
        require(totals["observed"] <= budget)


def fact_scores(goal, answer):
    require(isinstance(answer, list) and len(answer) == 3)
    require(all(x is None or string(x) for x in answer))
    targets = {i: {"answer": value} for i, value in enumerate(goal[:2])}
    result = outcomes(targets, dict(enumerate(answer[:2])))
    result["solved"] = int(result["correct"] == 2 and goal[2] == answer[2])
    return result


def path(row, arm, calls, positions):
    steps = row[arm]
    require(isinstance(steps, list) and len(steps) == len(row["goals"]))
    totals = Counter()
    seen = set()
    prefix = [row["select"]]
    if arm != "raw" and row["create"] is not None:
        prefix.append(row["create"])
    charge(calls, prefix, seen, row["budget"], totals)
    stopped = calls[row["select"]]["finish"] == "length" or (
        arm != "raw" and (row["create"] is None or calls[row["create"]]["finish"] == "length")
    )
    restored = False
    history = []
    for i, (step, goal) in enumerate(zip(steps, row["goals"], strict=True)):
        shape(step, ["calls", "answer", "stop"])
        ids = step["calls"]
        require(isinstance(ids, list) and len(ids) <= 2)
        if ids:
            require(not stopped and step["stop"] is None)
            require(calls[ids[0]]["kind"] == "read")
            # An identical reading may be shared only by the two note paths at the same goal.
            mode = "raw" if arm == "raw" else "note"
            require(positions.setdefault(ids[0], (i, mode)) == (i, mode))
            if len(ids) == 2:
                require(arm == "rescue" and not restored and calls[ids[1]]["kind"] == "restore")
                restored = True
                totals["restorations"] += 1
            charge(calls, ids, seen, row["budget"], totals)
            if calls[ids[-1]]["finish"] == "length":
                require(step["answer"] == [None] * 3)
            totals["served"] += 1
        else:
            require(step["stop"] in ("budget", "selection", "creation"))
            require(step["answer"] == [None] * 3)
            stopped = True
            totals[step["stop"] + "_miss"] += 1
        scores = fact_scores(goal, step["answer"])
        if arm != "raw":
            before = fact_scores(goal, row["raw"][i]["answer"])["solved"]
            totals["lost"] += int(before and not scores["solved"])
            totals["gained"] += int(not before and scores["solved"])
            if arm == "rescue" and ids and row["note"][i]["calls"] == ids:
                require(step["answer"] == row["note"][i]["answer"])
        totals.update(scores)
        totals["questions"] += 1
        snapshot = totals.copy()
        remaining = row["budget"] - totals["observed"]
        if not totals["incomplete"]:
            snapshot["remaining"] = remaining
            snapshot["below_reserve"] = int(remaining < row["reserve"])
        history.append(snapshot)
    return history, seen


def case(row):
    shape(
        row,
        [
            "id",
            "budget",
            "reserve",
            "sources",
            "note_source",
            "calls",
            "select",
            "create",
            "goals",
            *ARMS,
        ],
    )
    require(string(row["id"]) and len(row["id"]) <= 128)
    require(count(row["budget"]) and count(row["reserve"]) and row["reserve"] < row["budget"])
    sources = row["sources"]
    require(isinstance(sources, list) and len(sources) == 2)
    for src in sources:
        shape(src, ["revision", "digest"])
        require(string(src["revision"]) and re.fullmatch("sha256:[0-9a-f]{64}", src["digest"]))
    goals = row["goals"]
    require(isinstance(goals, list) and 1 <= len(goals) <= MAX_READS)
    for goal in goals:
        require(isinstance(goal, list) and len(goal) == 3 and all(map(string, goal)))
    require(isinstance(row["calls"], list) and 1 <= len(row["calls"]) <= MAX_CALLS)
    calls = {}
    for c in row["calls"]:
        validate_call(c)
        key = c["usage"]["id"]
        require(key not in calls and len(key) <= 128)
        calls[key] = c
    require(calls[row["select"]]["kind"] == "select")
    if row["create"] is not None:
        require(calls[row["select"]]["finish"] == "stop")
        require(calls[row["create"]]["kind"] == "create")
        require(row["note_source"] == sources[0])
    else:
        require(row["note_source"] is None)
    used, positions, paths = set(), {}, {}
    for arm in ARMS:
        paths[arm], seen = path(row, arm, calls, positions)
        used.update(seen)
    require(used == set(calls))
    return paths, calls


def metrics(values):
    out = dict(values)
    good, published = values["correct"], values["correct"] + values["wrong"]
    out["recall"] = good / (2 * values["questions"])
    out["precision"] = good / published if published else None
    out["observed"] = values["observed"] if values["measured"] else None
    if values["incomplete"]:
        out.update(remaining=None, below_reserve=None)
    out["total"] = None if values["incomplete"] else values["observed"]
    return out


def evaluate(rows):
    totals, physical, cases = [], {}, set()
    for i, row in enumerate(rows, 1):
        try:
            require(i <= MAX_CASES)
            paths, calls = case(row)
            require(row["id"] not in cases)
            cases.add(row["id"])
            if i == 1:
                budget, reserve = row["budget"], row["reserve"]
                totals = [{a: Counter() for a in ARMS} for _ in row["goals"]]
            require((budget, reserve) == (row["budget"], row["reserve"]))
            require(len(totals) == len(row["goals"]))
            for key, c in calls.items():
                if key in physical:
                    require(c["kind"] == "select" and c == physical[key])
                physical[key] = c
            for arm, series in paths.items():
                for j, state in enumerate(series):
                    totals[j][arm].update(state)
        except (ValueError, KeyError, TypeError, IndexError, AttributeError):
            raise ValueError(f"invalid case {i}") from None
    require(bool(cases))
    first = {"note": None, "rescue": None}
    result = []
    for k, aggregate in enumerate(totals, 1):
        point = {name: metrics(x) for name, x in aggregate.items()}
        for name in first:
            baseline, other = point["raw"], point[name]
            b, c = baseline["total"], other["total"]
            delta = None if b is None or c is None else c - b
            other["delta"] = delta
            # A refusal to read cannot buy a cheaper crossover.
            other["qualifies"] = bool(
                delta is not None
                and delta < 0
                and other["recall"] > 0.8
                and other["precision"] is not None
                and other["precision"] > 0.93
                and baseline.get("served", 0) == other.get("served", 0) == k * len(cases)
            )
            if other["qualifies"] and first[name] is None:
                first[name] = k
        result.append(point)
    limits = {}
    for c in physical.values():
        limits.setdefault(c["kind"], Counter())[str(c["limit"])] += 1
    return {
        "limits": limits,
        "cases": len(cases),
        "budget": budget,
        "reserve": reserve,
        "first": first,
        "points": result,
        "physical": usage(
            {"expected_calls": len(physical), "calls": [c["usage"] for c in physical.values()]}
        ),
    }


def records(stream):
    for i in range(1, MAX_CASES + 2):
        line = stream.readline(MAX_LINE + 1)
        if not line:
            return
        try:
            require(i <= MAX_CASES and len(line) <= MAX_LINE)
            yield decode(line.decode("utf-8"))
        except (ValueError, RecursionError):
            raise ValueError(f"invalid case {i}") from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", type=Path)
    try:
        with parser.parse_args().series.open("rb") as stream:
            report = evaluate(records(stream))
        print(json.dumps(report, allow_nan=False))
    except OSError:
        parser.error("unreadable series")
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
