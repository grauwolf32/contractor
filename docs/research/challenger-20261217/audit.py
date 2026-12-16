"""Cross-check G53 using the saved inputs, diagrams of votes and per-call costs."""

import json
from datetime import datetime
from decimal import Decimal
from itertools import product
from pathlib import Path

from check import parse, require
from replay import recount as replay
from score import recount
from worlds import pack, sha, worlds

ROOT = Path(__file__).parent


def read(name):
    return json.loads((ROOT / name).read_text())


def predictions(c, x, y):
    # Compare directly with each threshold. Avoid sharing the scoring formula.
    if c["kind"] == "product":
        return [int(x * y >= t * c["a"]) for t in c["cuts"]]
    if c["kind"] == "sum":
        return [int(x >= t - y) for t in c["cuts"]]
    if c["kind"] == "radius":
        dx, dy = x - c["a"], y - c["b"]
        value = max(dx + dy, dx - dy, dy - dx, -dx - dy)
    else:
        require(c["kind"] == "residue", "family")
        value = divmod(x * c["a"] + y * c["b"], 67)[1]
    return [int(value >= t) for t in c["cuts"]]


def ground_truth(w):
    c = w["public"]
    mask = {tuple(p) for p in w["mask"]}
    require(len(mask) == (0 if w["mode"] == "control" else 64), "rate")
    targets = {}
    for x, y in product(range(64), repeat=2):
        vs = predictions(c, x, y)
        z = vs[w["base"]] ^ int((x, y) in mask)
        targets[x, y] = (vs, z)
    diffs = [sum(v[i] != z for v, z in targets.values()) for i in range(3)]
    common = sum(z not in v for v, z in targets.values())
    require(diffs[w["base"]] == len(mask) and bool(common) == bool(mask), "exceptions")
    require(diffs.count(0) == int(not mask), "control")
    require(
        len(c["initial"]) == 12
        and all(targets[x, y] == ([z] * 3, z) for x, y, z in c["initial"]),
        "start",
    )
    return targets


def check_paths(cases, results, runs):
    paths = {(p["id"], p["arm"]): p for p in results["paths"]}
    by_key = {(r["id"], r["arm"], r["phase"]): r for r in runs}
    projects = set()
    for case in cases:
        k = case["id"]
        c = case["public"]
        truth = ground_truth(case)
        project = by_key[k, "A", "Q"]["project"]
        require(project not in projects, "independent project")
        projects.add(project)
        original = {tuple(p[:2]) for p in c["initial"]}
        for a in "AB":
            path = paths[k, a]
            q = by_key[k, a, "Q"]
            review = by_key.get((k, a, "R"))
            require(
                q["project"] == project and q["inputHash"] == sha(pack(c)), "shared"
            )
            require(q["phase"] == "Q" and "local/gw-home" in q["placement"], "design")
            if not path["available"]:
                require(
                    not review and not path["correct"] and not path["caught"], "missing"
                )
                continue
            lines = q["answer"].splitlines()
            coords = [tuple(map(int, line.split())) for line in lines[:8]]
            require(
                len(set(coords)) == 8 and original.isdisjoint(coords),
                "eight distinct fresh inputs",
            )
            require(
                [truth[p][0] for p in coords] in q["forecasts"]
                or not path["forecastChecked"],
                "lean",
            )
            observed = []
            failures = set()
            for point, entry in zip(sorted(coords), path["probes"], strict=True):
                vs, z = truth[point]
                require(
                    [entry["x"], entry["y"], entry["observed"]] == [*point, z]
                    and entry["predicted"] == vs,
                    "oracle",
                )
                failures.update(i for i, v in enumerate(vs) if v != z)
                observed.append([*point, z])
            expected = "OUTSIDE" if len(failures) == 3 else "OPEN"
            if len(failures) == 2:
                expected = "H" + str(1 + next(i for i in range(3) if i not in failures))
            require(
                expected == path["justified"]
                and (len(failures) == 3) == path["caught"],
                "evidence",
            )
            require(
                review
                and review["project"] == project
                and review["inputHash"] == sha(pack(dict(c, new=observed))),
                "review input",
            )
            if path["decision"] not in {"INVALID", "MISSING"}:
                require(review["answer"].splitlines()[0] == path["decision"], "reader")
    for grp in (
        ["p1", "p2"],
        ["p3", "p4"],
        [w["id"] for w in cases if w["id"].startswith("t")],
    ):
        start = [
            datetime.fromisoformat(r["created"])
            for r in runs
            if r["id"] in grp and r["phase"] == "R"
        ]
        end = [
            datetime.fromisoformat(r["finished"])
            for r in runs
            if r["id"] in grp and r["phase"] == "Q"
        ]
        require(not start or max(end) <= min(start), "review before freeze")
    for arm in "AB":
        rows = [p for (k, a), p in paths.items() if k.startswith("t") and arm == a]
        summary = results["groups"]["main"][arm]
        require(
            len(rows) == 24 and sum(p["mode"] != "control" for p in rows) == 16,
            "denominators",
        )
        require(sum(p["caught"] for p in rows) == summary["eliminated"], "detection")
        require(
            sum(p["decision"] == "OUTSIDE" and p["caught"] for p in rows)
            == summary["outsideCorrect"],
            "true positives",
        )


def check_costs(runs, costs):
    times = []
    n = 0
    for r in runs:
        k = r["id"] + r["arm"] + ("R" if r["phase"] == "R" else "")
        cap = 600000 if r["id"] in {"p1", "p2"} else 1200000
        require(r["cap"] == cap and r["overrun"] == (r["spent"] > cap), "budget")
        require(r["traceFiles"] >= 2 and r["attempts"] == 1, "trace")
        require(
            r["actualPlacement"]
            and all("local/gw-home" in labels for labels in r["actualPlacement"]),
            "gw-home",
        )
        bill = costs[k]
        require(
            r["coverage"] == "complete"
            # OBS-R122 counts physical attempts, including internal retries.
            and int(r["priced"]) == bill["transport"]
            and bill["transport"] >= r["calls"] == bill["total"],
            "billing",
        )
        calls = bill["matches"]
        faults = bill["unmetered"]
        failed = {e["call"] for e in faults}
        require(
            len(failed) == len(faults)
            and all(0 < k <= bill["total"] for k in failed)
            and all(e["reason"] for e in faults)
            and len(calls) + len(failed) == bill["total"]
            and all(z[4] == "success" for z in calls),
            "matched calls and explicit failures without usage",
        )
        require(
            sum(x[0] + x[1] for x in calls)
            == r["spent"]
            == r["inputTokens"] + r["outputTokens"],
            "tokens",
        )
        require(sum(Decimal(x[3]) for x in calls) == Decimal(r["costUSD"]), "USD")
        n += len(calls)
        times.extend(
            [
                (datetime.fromisoformat(r["created"]), 1),
                (datetime.fromisoformat(r["finished"]), -1),
            ]
        )
    active = 0
    peak = 0
    for _, step in sorted(times):
        active += step
        peak = max(peak, active)
    require(active == 0 and peak <= 8, "concurrency")
    print("Runs", len(runs), "matched calls", n, "peak", peak)


def negatives(case):
    initial = case["public"]["initial"][0][:2]
    control = ["0 0", "63 63", "0 63", "63 0", "40 43", "1 3", "15 15", "16 47"]

    def parse_batch(z):
        return parse(
            chr(10).join(z) + chr(10) * 2 + "One fixed batch for the calibration.",
            case["public"],
        )

    require(len(parse_batch(control)) == 8, "calibration")
    for invalid in [control[0], "64 0", "1 -1", " ".join(map(str, initial))]:
        try:
            parse_batch([*control[:-1], invalid])
        except ValueError:
            continue
        raise RuntimeError("invalid query accepted")


if __name__ == "__main__":
    raw = read("cases.json")
    require(raw == worlds(), "worlds")
    negatives(raw[0])
    cases = [*raw, dict(raw[0], id="p3"), dict(raw[1], id="p4")]
    runs = read("runs.json")
    results = read("results.json")
    require(results == recount(raw, runs), "recount")
    require(read("replay.json") == replay(raw, results), "exposure")
    check_paths(cases, results, runs)
    check_costs(runs, read("costs.json"))
    print("All checks passed")
