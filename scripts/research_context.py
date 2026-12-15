"""Score closed document replays. One bounded JSON pair per file, aggregates only."""

import argparse
import hashlib
import json
import re
from pathlib import Path

MAX_ROWS = 32
VIEW_BYTES = 64 << 10
RECORD_BYTES = 1 << 20
MAX_BYTES = RECORD_BYTES + 2 * VIEW_BYTES
FIELDS = ("limitations", "tested_conditions", "rationale")


def require(ok):
    if not ok:
        raise ValueError("invalid replay")


def unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result)
        result[key] = value
    return result


def decode(raw):
    def invalid(_):
        raise ValueError("invalid number")

    return json.loads(raw, object_pairs_hook=unique, parse_constant=invalid, parse_float=invalid)


def size(value):
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode())


def string(value):
    return isinstance(value, str) and bool(value.strip())


def count(value):
    return type(value) is int and 0 <= value < 2**53


def shape(obj, required, optional=()):
    require(isinstance(obj, dict) and set(required) <= obj.keys() <= set(required) | set(optional))


def usage(value):
    """Call IDs include preparation, retries and compaction within one closed scope."""
    expected, calls = None, []
    if value is not None:
        shape(value, ["expected_calls", "calls"])
        expected, calls = value["expected_calls"], value["calls"]
        require(count(expected) and isinstance(calls, list) and len(calls) <= expected)
    complete = measured = 0
    totals = ("input_tokens", "output_tokens")
    subsets = {"cached_input_tokens": 0, "repeated_input_tokens": 0}
    covered = dict.fromkeys(subsets, 0)
    seen = set()
    for call in calls:
        shape(call, ["id"], [*totals, *subsets, "total_tokens"])
        require(string(call["id"]) and call["id"] not in seen)
        seen.add(call["id"])
        for key in (*totals, *subsets, "total_tokens"):
            require(call.get(key) is None or count(call[key]))
        for key in subsets:
            if call.get(key) is not None:
                require(call.get("input_tokens") is not None and call[key] <= call["input_tokens"])
                covered[key] += 1
                subsets[key] += call[key]
        parts = [call[k] for k in totals if call.get(k) is not None]
        total = call.get("total_tokens")
        if total is not None:
            require(total >= sum(parts) and (len(parts) < 2 or total == sum(parts)))
        measured += total if total is not None else sum(parts)
        complete += int(total is not None or len(parts) == 2)
    return {
        "expected_calls": expected,
        "recorded_calls": len(seen),
        "complete_calls": complete,
        "observed_tokens": measured if measured or expected == complete else None,
        "total_tokens": measured if expected == complete else None,
        "input_subsets": {
            k: {"observed": v if v or covered[k] == expected else None, "calls": covered[k]}
            for k, v in subsets.items()
        },
    }


def outcomes(goals, records):
    require(isinstance(records, dict) and records.keys() <= goals.keys())
    result = dict.fromkeys(["correct", "wrong", "absent", "unknown"], 0)
    for key, goal in goals.items():
        if key not in records:
            result["unknown"] += 1
        elif records[key] is None:
            result["absent"] += 1
        else:
            require(string(records[key]))
            result["correct" if records[key] == goal["answer"] else "wrong"] += 1
    return result


def excerpts(item, field):
    values = item[field]
    if field == "rationale":
        values = [values]
    require(isinstance(values, list) and all(isinstance(s, str) for s in values))
    return values


def exact_members(reads, rows, sources):
    """Only credit a complete exact read to members of the cited batch."""
    require(isinstance(reads, dict) and reads.keys() <= rows.keys())
    members = {}
    for task, read in reads.items():
        source = sources[task]
        require(source and read["artifact"] == source["artifact"])
        require(
            read["truncated"] is False
            and read["nextOffset"] is None
            and read["nextLineOffset"] is None
        )
        data = read["text"].encode()
        require("sha256:" + hashlib.sha256(data).hexdigest() == source["digest"])
        document = decode(data)
        require(document["schema"] == "contractor.audit.result.v1")
        items = unique((i["origin"]["task_id"], i) for i in document["items"])
        require(task in items)
        for key in rows:
            if key in items and sources.get(key) == source:
                require(key not in members)
                members[key] = items[key]
    return members


def visibility(goal, sources, rows, exact):
    task, field, text = goal["task_id"], goal["field"], goal["text"]
    if task not in sources:
        return "unknown"
    source = sources[task]
    if source is None:
        return "missing_source"
    if source["artifact"]["revision"] != goal["revision"]:
        return "unknown"
    if task not in rows:
        return "unselected"
    result = rows[task]["result"]
    if result is None:
        return "gap" if "gap" in rows[task] else "unknown"
    if any(text in v for v in excerpts(result, field)):
        return "visible"
    if task in exact:
        return "visible" if any(text in v for v in excerpts(exact[task], field)) else "unknown"
    return "clipped" if field in result["truncated_fields"] else "unknown"


def arm(view, goals, selection, sources):
    shape(view, ["overview"], ["reads", "judgments", "publications", "usage"])
    overview = view["overview"]
    observations = overview["observations"]
    require(
        isinstance(observations, list)
        and count(overview["observation_count"])
        and len(observations) == overview["observation_count"]
    )
    require([row["task_id"] for row in observations] == selection)
    rows = {r["task_id"]: r for r in observations}
    for task, row in rows.items():
        source = sources.get(task)
        result = row["result"]
        if result is not None:
            markers = result["truncated_fields"]
            require(
                isinstance(markers, list)
                and all(f in FIELDS for f in markers)
                and len(set(markers)) == len(markers)
            )
            for field in FIELDS:
                excerpts(result, field)
        if source is not None:
            require(
                row["material_handle"] == source["material_handle"]
                and row["inputName"] == "material/" + source["material_handle"]
            )
        elif task in sources:
            require(row["result"] is None and "gap" in row)
    reads = view.get("reads", {})
    exact = exact_members(reads, rows, sources)
    visible = dict.fromkeys(
        ["missing_source", "unselected", "clipped", "visible", "gap", "unknown"], 0
    )
    for goal in goals.values():
        visible[visibility(goal, sources, rows, exact)] += 1
    judgments = outcomes(goals, view.get("judgments", {}))
    publications = outcomes(goals, view.get("publications", {}))
    published = publications["correct"] + publications["wrong"]
    complete = not publications["unknown"]
    return {
        "evidence": visible,
        "judgments": judgments,
        "publications": publications,
        "recall": publications["correct"] / len(goals) if complete and goals else None,
        "precision": publications["correct"] / published if complete and published else None,
        "overview_bytes": size(overview),
        "read_bytes": sum(map(size, reads.values())),
        "usage": usage(view.get("usage")),
    }


def compare(pair):
    # Both arms share the same hidden labels, source manifest, ordered TaskSource
    # and budget by construction. No text from the label side goes to a Worker.
    shape(pair, ["goals", "sources", "selection", "limits", "baseline", "candidate"])
    limits, sources, selection = pair["limits"], pair["sources"], pair["selection"]
    require(isinstance(limits, dict) and limits and all(count(v) for v in limits.values()))
    require(isinstance(sources, dict) and len(sources) <= 2 * MAX_ROWS)
    handles = {}
    for key, source in sources.items():
        require(string(key))
        if source is not None:
            shape(source, ["material_handle", "artifact", "digest"])
            shape(source["artifact"], ["namespace", "name", "revision"])
            handle = source["material_handle"]
            require(all(map(string, source["artifact"].values())) and string(handle))
            require(re.fullmatch("sha256:[a-f0-9]{64}", source["digest"]))
            require(handles.setdefault(handle, source) == source)
    require(isinstance(selection, list) and len(selection) <= MAX_ROWS)
    require(all(map(string, selection)) and len(set(selection)) == len(selection))
    require(isinstance(pair["goals"], list) and len(pair["goals"]) <= MAX_ROWS)
    goals = {}
    for goal in pair["goals"]:
        shape(goal, ["id", "task_id", "revision", "field", "text", "answer"])
        require(
            all(map(string, goal.values())) and goal["field"] in FIELDS and goal["id"] not in goals
        )
        goals[goal["id"]] = goal
    left, right = pair["baseline"]["overview"], pair["candidate"]["overview"]
    require(max(size(left), size(right)) <= VIEW_BYTES)
    require(size(pair) - size(left) - size(right) <= RECORD_BYTES)
    require(
        {k: v for k, v in left.items() if k != "observations"}
        == {k: v for k, v in right.items() if k != "observations"}
    )
    for a, b in zip(left["observations"], right["observations"], strict=True):
        require(
            {k: v for k, v in a.items() if k != "result"}
            == {k: v for k, v in b.items() if k != "result"}
        )
        require((a["result"] is None) == (b["result"] is None))
        if a["result"] is not None:

            def stable(result):
                return {k: v for k, v in result.items() if k not in (*FIELDS, "truncated_fields")}

            require(stable(a["result"]) == stable(b["result"]))
    scores = {key: arm(pair[key], goals, selection, sources) for key in ("baseline", "candidate")}
    before, after = (s["usage"]["total_tokens"] for s in scores.values())
    delta = after - before if before and after is not None else None
    return {
        "goals": len(goals),
        **scores,
        "token_delta": delta,
        "relative_overhead": delta / before if delta is not None else None,
    }


def score(path):
    with path.open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    require(len(raw) <= MAX_BYTES)
    return compare(decode(raw.decode("utf-8")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path, nargs="+")
    for number, path in enumerate(parser.parse_args().pairs, 1):
        try:
            print(json.dumps(score(path), allow_nan=False))
        except (OSError, ValueError, KeyError, TypeError, RecursionError, AttributeError):
            parser.error(f"invalid or oversized pair {number}")


if __name__ == "__main__":
    main()
