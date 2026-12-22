"""Run a bounded X39 search, or verify the stored reference trajectories."""

import argparse
import gzip
import json
import struct
import subprocess
import tempfile
import time
from pathlib import Path

from panels import (
    ENV,
    Panel,
    canonical,
    digest,
    read_json,
    replay,
    require,
    save_json,
    simulate,
)
from reports import leaderboard, summary
from selection import (
    CONTROLS,
    PRIMARY,
    add_counts,
    choose,
    describe,
    grid,
    independent,
    inspect,
    passing_thresholds,
)

HERE = Path(__file__).resolve().parent


def read_grid(path):
    def unique(pairs):
        require(len(dict(pairs)) == len(pairs), "duplicate grid key")
        return dict(pairs)

    require(path.stat().st_size <= 16384, "grid file too large")
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def identity(engine):
    backend = (
        subprocess.check_output([str(engine), "--backend"], timeout=5).decode().strip()
    )
    require(backend in ("cuda", "cpu"), "backend")
    return {
        "backend": backend,
        "executable": digest(engine.read_bytes()),
        "scripts": {
            n: digest((HERE / n).read_bytes())
            for n in ("study.py", "selection.py", "panels.py")
        },
    }


def measure(engine, panel, policies, pause, details=False, compact=None):
    start = time.monotonic()
    if compact is not None:
        require(not details, "compact development has no transfer details")
        raw = simulate(
            engine,
            panel,
            policies,
            lambda i, data, trace: compact.write(data),
            pause_ms=pause,
            min_right=passing_thresholds(),
        )
        rows = struct.iter_unpack("<4i", raw)
        totals = [[list(next(rows)) for _ in ENV] for _ in policies]
        return totals, [], round(time.monotonic() - start, 6)

    totals = [[[0] * 4 for _ in ENV] for _ in policies]
    projects = []

    def collect(i, raw, _):
        per_project = []
        for j, total in enumerate(totals):
            worlds = list(struct.iter_unpack("<3i", raw[j * 384 : (j + 1) * 384]))
            add_counts(total, worlds)
            if details:
                per_project.append(worlds)
        if details:
            p = panel.projects[i]
            projects.append(
                {"family": p["family"], "seed": p["seed"], "counts": per_project}
            )

    simulate(engine, panel, policies, collect, pause_ms=pause)
    return totals, projects, round(time.monotonic() - start, 6)


def make_plan(dev, other, spec, tool):
    independent(dev, other)
    policies = grid(spec)
    return {
        "version": 1,
        "engine": tool,
        "grid": spec,
        "development": dev.key,
        "transfer": other.key,
        "models": digest(dev.models),
        "primary": list(PRIMARY),
        "policy_count": len(policies),
        "paths": len({p[:4] for p in policies}),
        "controls": list(map(describe, CONTROLS)),
    }


def selection(plan, totals, worlds):
    policies = grid(plan["grid"])
    ordered, qualifying = choose(policies, totals, worlds)
    i = ordered[0]
    return {
        "plan": digest(canonical(plan)),
        "scores": digest(canonical(totals)),
        "worlds": worlds,
        "qualifying": qualifying,
        "status": "qualified" if qualifying else "exploratory",
        "candidate": describe(policies[i]),
        "development": inspect(totals[i], worlds),
        "controls": [inspect(totals[policies.index(p)], worlds) for p in CONTROLS],
        "order": ordered,
    }


def freeze(engine, dev, other, plan, out, pause):
    policies = grid(plan["grid"])
    out.mkdir(parents=True, exist_ok=False)
    save_json(out / "plan.json", plan)
    for name, panel in (("development", dev), ("transfer", other)):
        manifest = read_json(panel.path / "manifest.json")
        require(digest(canonical(manifest)) == plan[name], "panel changed")
        save_json(out / f"{name}-panel.json", manifest)
    with gzip.GzipFile(out / "development.gz", "xb", compresslevel=3, mtime=0) as data:
        totals, _, seconds = measure(engine, dev, policies, pause, compact=data)
    frozen = selection(plan, totals, 4 * len(dev.projects))
    save_json(out / "scores.json", totals)
    save_json(out / "selection.json", frozen)
    leaderboard(out / "ranking.csv", policies, totals, frozen)
    print(
        json.dumps(
            {
                "stage": "selection",
                "backend": plan["engine"]["backend"],
                "policies": len(policies),
                "paths": plan["paths"],
                "qualifying": frozen["qualifying"],
                "candidate": frozen["candidate"],
                "seconds": seconds,
            }
        ),
        flush=True,
    )


def validate(out, dev, other, tool):
    plan = read_json(out / "plan.json")
    require(
        plan == make_plan(dev, other, plan["grid"], tool), "panel or engine changed"
    )
    scores = read_json(out / "scores.json", 16 << 20)
    expected = selection(plan, scores, 4 * len(dev.projects))
    frozen = read_json(out / "selection.json")
    require(canonical(expected) == canonical(frozen), "selection or score drift")
    return grid(plan["grid"])[frozen["order"][0]], frozen


def transfer_report(candidate, frozen, fixed, totals, projects):
    records = [
        {"policy": describe(p), "metrics": inspect(row, 4 * len(projects))}
        for p, row in zip(fixed, totals, strict=True)
    ]
    chosen = records[fixed.index(candidate)]
    passed = all(chosen["metrics"][env]["passed"] for env in PRIMARY)
    return {
        "selection": digest(canonical(frozen)),
        "projects": projects,
        "records": records,
        "candidate_index": fixed.index(candidate),
        "passed": passed,
        "status": frozen["status"],
    }


def transfer(engine, dev, other, tool, out, pause):
    candidate, frozen = validate(out, dev, other, tool)
    path = out / "transfer.json"
    require(not path.exists(), "transfer already recorded")
    # Read no held-out cases until after the durable selection has been verified.
    fixed = sorted({candidate, *CONTROLS})
    totals, projects, seconds = measure(engine, other, fixed, pause, details=True)
    result = transfer_report(candidate, frozen, fixed, totals, projects)
    save_json(path, result)
    summary(out / "summary.md", frozen, result, fixed)
    print(
        json.dumps(
            {
                "stage": "transfer",
                "fixed": len(fixed),
                "passed": result["passed"],
                "status": frozen["status"],
                "seconds": seconds,
                "H80": result["records"][result["candidate_index"]]["metrics"]["H80"],
            }
        )
    )


def unpack_counts(stream, size, projects):
    totals = [[[0] * 4 for _ in ENV] for _ in range(size)]
    for _ in range(projects):
        data = stream.read(64 * size)
        require(len(data) == 64 * size, "truncated development counts")
        for j, rows in enumerate(totals):
            batch = data[j * 64 : (j + 1) * 64]
            add_counts(
                rows, [(t, w, 128 - t - w) for t, w in struct.iter_unpack("BB", batch)]
            )
    require(not stream.read(1), "trailing development counts")
    return totals


def recount(out):
    """Rebuild the two evaluations from compact counts, without cases or a device."""
    plan = read_json(out / "plan.json")
    policies = grid(plan["grid"])
    panels = []
    for name, source in (("development", "develop"), ("transfer", "transfer")):
        doc = read_json(out / f"{name}-panel.json")
        require(
            digest(canonical(doc)) == plan[name] and doc["source"] == source,
            "panel drift",
        )
        require(1 <= len(doc["projects"]) <= 4096, "project limit")
        panels.append(doc["projects"])
    dev, holdout = panels
    with gzip.open(out / "development.gz", "rb") as stream:
        scores = unpack_counts(stream, len(policies), len(dev))
    require(
        canonical(scores) == canonical(read_json(out / "scores.json", 16 << 20)),
        "counts drift",
    )
    frozen = selection(plan, scores, 4 * len(dev))
    require(
        canonical(frozen) == canonical(read_json(out / "selection.json")),
        "selection drift",
    )
    candidate = policies[frozen["order"][0]]
    fixed = sorted({candidate, *CONTROLS})
    result = read_json(out / "transfer.json", 16 << 20)
    totals = [[[0] * 4 for _ in ENV] for _ in fixed]
    for entry, reference in zip(result["projects"], holdout, strict=True):
        require(
            all(entry[k] == reference[k] for k in ("seed", "family")),
            "transfer identity",
        )
        for total, rows in zip(totals, entry["counts"], strict=True):
            add_counts(total, rows)
    expected = transfer_report(candidate, frozen, fixed, totals, result["projects"])
    require(canonical(result) == canonical(expected), "transfer drift")
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "ranking.csv"
        leaderboard(path, policies, scores, frozen)
        require(
            digest(path.read_bytes()) == digest((out / path.name).read_bytes()),
            "ranking drift",
        )
    return {
        "policies": len(policies),
        "development": len(dev),
        "transfer": len(holdout),
        "candidate": frozen["candidate"],
        "passed": result["passed"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, default=HERE / "cycles-cuda")
    parser.add_argument(
        "--pause-ms", type=int, default=0, help="delay between projects"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("replay").add_argument("panel", type=Path)
    sub.add_parser("recount").add_argument("out", type=Path)
    g = sub.add_parser("grid")
    g.add_argument("spec", type=Path)
    for name in ("search", "freeze", "transfer"):
        command = sub.add_parser(name)
        command.add_argument("development", type=Path)
        command.add_argument("holdout", type=Path)
        command.add_argument("out", type=Path)
        if name != "transfer":
            command.add_argument("--grid", type=Path, default=HERE / "small.json")
    args = parser.parse_args()
    require(0 <= args.pause_ms <= 60000, "pause limit")
    if args.command == "recount":
        print(json.dumps(recount(args.out)))
        return
    if args.command == "grid":
        policies = grid(read_grid(args.spec))
        print(
            json.dumps(
                {"policies": len(policies), "paths": len({p[:4] for p in policies})}
            )
        )
        return
    engine = args.engine.resolve(strict=True)
    tool = identity(engine)
    if args.command == "replay":
        print(
            json.dumps(
                dict(
                    backend=tool["backend"],
                    **replay(engine, Panel(args.panel), args.pause_ms),
                )
            )
        )
        return
    dev, other = Panel(args.development), Panel(args.holdout)
    if args.command in ("search", "freeze"):
        spec = read_grid(args.grid)
        plan = make_plan(dev, other, spec, tool)
        freeze(engine, dev, other, plan, args.out, args.pause_ms)
    if args.command in ("search", "transfer"):
        transfer(engine, dev, other, tool, args.out, args.pause_ms)


if __name__ == "__main__":
    main()
