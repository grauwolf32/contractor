"""Reconcile the fixed stock comparisons from verbose Go logs or a CI report."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MARKER = "AGENT_SAMPLE "
SUITE = "TestAgentCompositionTransfer"
PATHS = ("stock", "checked")


def matrix():
    cases = json.loads((HERE / "matrix.json").read_text(encoding="utf-8"))
    by_id = {case["id"]: case for case in cases}
    if not 1 <= len(cases) <= 12 or len(by_id) != len(cases):
        raise ValueError("invalid or duplicate assignment")
    return by_id


def samples(paths, *, events=False):
    """Bound both ordinary lines and fragments from go test -json."""
    count = 0
    for path in paths:
        pending = ""
        with Path(path).open("rb") as stream:
            for _ in range(100_000):
                raw = stream.readline(65537)
                if not raw:
                    break
                if len(raw) > 65536:
                    raise ValueError("oversized log line")
                line = raw.decode("utf-8")
                if events:
                    event = json.loads(line)
                    if event.get("Action") != "output" or not event.get(
                        "Test", ""
                    ).startswith(SUITE + "/"):
                        continue
                    line = pending + event["Output"]
                    if len(line) > 16384:
                        raise ValueError("oversized result")
                    pending = "" if line.endswith("\n") else line
                    if pending:
                        continue
                if MARKER not in line:
                    continue
                count += 1
                body = line.split(MARKER, 1)[1].strip()
                if count > 24 or len(body.encode()) > 8192:
                    raise ValueError("comparison limit")
                yield json.loads(body)
            else:
                raise ValueError("log event limit")
        if pending:
            raise ValueError("incomplete event")


def require(ok, name):
    if not ok:
        raise ValueError(f"incomplete or inconsistent {name}")


def verify(case, row):
    reviewed = row["path"] == "checked"
    blocked = reviewed and case.get("omit", False)
    occupied = reviewed and case.get("edit", False)
    calls, slots, attempts = [], [], []
    outputs = set()
    if reviewed:
        slots.extend(["writer/source", "writer/correction"])
        calls.extend(["writer/read_input"] * 2)
        if not blocked:
            calls.append("writer/write_memory")
        calls.append("writer/write_text_artifact")
        outputs.add("draft")
        attempts.append("writer/1/succeeded")
        if blocked:
            attempts.append("snapshot/1/interrupted")
        else:
            outputs.add("snapshot")
            attempts.append("snapshot/1/succeeded")
    if not blocked:
        attempts.append("reader/1/succeeded")
        outputs.add("report")
        slots.extend(["reader/source", "reader/correction"])
        if reviewed:
            slots.extend(["reader/draft", "reader/snapshot"])
        calls.extend(["reader/read_input"] * (4 if reviewed else 2))
        calls.append("reader/write_text_artifact")

    require(row["attempts"] == attempts, "attempts")
    require(row["invoked"] == calls, "tool sequence")
    require(row["turns"] == len(calls) + int(reviewed) + int(not blocked), "turns")
    for call in calls:
        role, tool = call.split("/")
        require(tool in row["offered"].get(role, []), "grant")
    require(
        set(row["accepted"]) == outputs and all(row["accepted"].values()),
        "accepted result",
    )
    require([item["slot"] for item in row["reads"]] == slots, "reads")
    seen = {}
    repeated = duplicate = visible = 0
    for read in row["reads"]:
        name = read["slot"].split("/")[1]
        revision, size = read["revision"], read["bytes"]
        require(isinstance(revision, str) and revision, "revision")
        require(type(size) is int and 0 < size <= 4096, "read size")
        if name in outputs:
            require(revision == row["accepted"][name], "handoff pin")
        if name in seen:
            require(seen[name] == (revision, size), "repeat changed revision or size")
            repeated += 1
            duplicate += size
        seen[name] = revision, size
        visible += size
    require(row["answer"] == ("" if blocked else case["key"]), "answer")
    publication = (
        "blocked" if blocked else "already_present" if occupied else "published"
    )
    require(row["publication"] == publication, "publication")
    delivered = publication == "published"
    require(
        bool(row.get("target")) == delivered and row["reused"] is delivered,
        "exact delivery",
    )
    return {
        "turns": row["turns"],
        "tools": len(calls),
        "attempts": len(attempts),
        "failed_attempts": int(blocked),
        "reads": len(slots),
        "repeated_reads": repeated,
        "visible_read_bytes": visible,
        "repeated_bytes": duplicate,
        "publications": int(delivered),
        "blocked": int(blocked),
        "delivery_conflicts": int(occupied),
        "exact_consumer_copies": int(row["reused"]),
    }


def score(rows):
    cases = matrix()
    indexed = {}
    for row in rows:
        key = (row["id"], row["path"])
        require(
            key not in indexed and key[0] in cases and key[1] in PATHS, "assignment"
        )
        indexed[key] = row
    require(len(indexed) == len(cases) * len(PATHS), "denominator")
    totals = {path: {} for path in PATHS}
    comparison = {"corrected": 0, "lost": 0, "unchanged": 0, "unresolved": 0}
    for name, case in cases.items():
        for path in PATHS:
            counts = verify(case, indexed[name, path])
            for key, value in counts.items():
                totals[path][key] = totals[path].get(key, 0) + value
        base, review = (indexed[name, path]["answer"] for path in PATHS)
        if not review:
            comparison["lost"] += 1
        elif review == "unresolved":
            comparison["unresolved"] += 1
        elif base == review:
            comparison["unchanged"] += 1
        else:
            comparison["corrected"] += 1
    return {
        "assignments": len(indexed),
        "pairs": comparison,
        "paths": totals,
        "provider_cost_usd": None,
        "assignments_with_cost": 0,
        "transport_bytes": None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="*", type=Path)
    parser.add_argument("--go-report", type=Path)
    parser.add_argument("--roots")
    args = parser.parse_args()
    if args.go_report:
        if not args.roots or args.logs:
            parser.error("supply the process selection with the Go report")
        sys.path.insert(0, str(HERE.parents[3] / "scripts"))
        from release_test_reports import verify_go_report

        required = args.roots.split("|") + [f"{SUITE}/{path}" for path in PATHS]
        required.extend(
            f"TestAgentDisputedHandoff/resume-{value}" for value in ("false", "true")
        )
        verify_go_report(
            args.go_report, {"github.com/grauwolf32/contractor/tests/e2e": required}
        )
        rows = samples([args.go_report], events=True)
    else:
        if not 1 <= len(args.logs) <= 2 or args.roots:
            parser.error("supply one combined log or the two path logs")
        rows = samples(args.logs)
    print(json.dumps(score(rows), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
