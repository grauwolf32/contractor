#!/usr/bin/env python3
"""Verify the normalized V572 matrix envelope, not raw smoke reports.

Counters are mutually exclusive at the measurement cutoff; cleanup counters
are read after the separate cleanup deadline. This is a structural check only:
it does not certify observability, raw evidence, or statistical conclusions.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

LOADS = {10, 50, 100, 200}
WORKLOADS = {"independent", "source_identical", "source_distinct", "audit_children", "mixed_transfer"}
AXES = {"slots", "processes", "lanes", "backend", "reuse", "cache", "project_mix", "audit_deletion", "settings_update"}
COUNTS = {"rejected", "cancelled", "failed", "timed_out", "successful", "queued", "active"}
CLEANUP = {"allocations", "reservations", "processes", "databases", "work_roots"}
LIMIT = 16 << 20


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def uint(value: object) -> bool:
    return type(value) is int and value >= 0


def validate(report: dict) -> None:
    require(set(report) == {"schema", "environment", "revision", "frozen", "waves"}, "unexpected top-level fields")
    require(report["schema"] == "contractor.capacity.baseline.v1", "unknown report schema")
    require(report["environment"] == "synthetic-disposable", "unexpected environment")
    require(bool(re.fullmatch(r"[a-f0-9]{40}", report["revision"])), "invalid revision")
    require(isinstance(report["frozen"], dict) and all(report["frozen"].get(k) for k in
            ("machine", "fixture_digest", "pgx_pool", "deadline", "resource_stops", "drain")), "missing frozen measurement inputs")
    groups: dict[tuple, dict] = defaultdict(dict)
    for row in report["waves"]:
        workload, load, seed, variant = (row[k] for k in ("workload", "offered", "seed", "variant"))
        require(workload in WORKLOADS and type(load) is int and load in LOADS and uint(seed), "invalid wave identity")
        require(variant == "baseline" or variant in AXES, "invalid matched-control axis")
        group = groups[workload, load, variant]
        require(seed not in group, f"duplicate wave {workload}/{load}/{variant}/{seed}")
        group[seed] = row
        counts, cleanup, settings = (row[k] for k in ("counts", "cleanup", "settings"))
        require(set(counts) == COUNTS and all(map(uint, counts.values())), "invalid outcome counters")
        require(set(cleanup) == CLEANUP and all(uint(v) and v == 0 for v in cleanup.values()), "unverified or leaked owned resources")
        require(set(settings) == AXES and all(v is not None for v in settings.values()), "incomplete matched-control settings")
        attempted = row["attempted"]
        require(uint(attempted) and attempted <= load and sum(counts.values()) == attempted, "unreconciled attempted denominator")
        stop = row.get("stop")
        if stop is None:
            require(attempted == load and not counts["queued"] and not counts["active"], "complete wave did not drain")
        else:
            require(stop in report["frozen"]["resource_stops"], "undocumented stop")
        for key in ("queue_ms", "duration_ms"):
            distribution = row[key]
            require(set(distribution) == {"n", "p50", "p95", "p99"}, "invalid distribution shape")
            n = distribution["n"]
            maximum = attempted - counts["rejected"]
            if key == "duration_ms":
                maximum -= counts["queued"] + counts["active"]
            require(uint(n) and n <= maximum, "invalid distribution sample denominator")
            quantiles = [distribution[f"p{q}"] for q in (50, 95, 99)]
            require(all(map(uint, quantiles)) and sorted(quantiles) == quantiles if n else
                    quantiles == [None] * 3, "invalid quantiles")
        if workload == "source_identical" and load == 100 and stop is None:
            require(all(uint(row["source_counts"][k]) for k in ("download", "extract", "parse")), "missing measured source counters")

    for workload in WORKLOADS:
        for load in LOADS:
            require(len(groups.get((workload, load, "baseline"), {})) >= 3, f"missing repeats for {workload}/{load}")
    axes = set()
    for (workload, load, variant), group in groups.items():
        first = next(iter(group.values()))["settings"]
        require(all(row["settings"] == first for row in group.values()), "configuration varied within series")
        if variant == "baseline":
            continue
        baseline = groups[workload, load, "baseline"]
        require(set(group) == set(baseline), "unpaired control seeds")
        for seed, row in group.items():
            prior = baseline[seed]["settings"]
            require({k for k in AXES if prior[k] != row["settings"][k]} == {variant}, "control changes more or less than its named axis")
        axes.add(variant)
    require(axes == AXES, "missing required matched control")


def reject_duplicates(pairs: list) -> dict:
    obj = {}
    for key, value in pairs:
        require(key not in obj, f"duplicate JSON key {key}")
        obj[key] = value
    return obj


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    try:
        with args.report.open("rb") as f:
            data = f.read(LIMIT + 1)
        require(len(data) <= LIMIT, "oversized report")
        validate(json.loads(data, object_pairs_hook=reject_duplicates))
    except (OSError, ValueError, KeyError, TypeError, RecursionError, AttributeError) as error:
        parser.exit(1, f"capacity report invalid: {error}\n")
    print("capacity manifest reconciles")


if __name__ == "__main__":
    main()
