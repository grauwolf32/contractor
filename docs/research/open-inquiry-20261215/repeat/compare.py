"""Report latency, spend and menu diagnostics from the saved neutral runs."""

import statistics
from collections import Counter, defaultdict
from datetime import datetime
from decimal import Decimal

from verify import HERE, check, rank, read


def latency():
    data = read(HERE / "evidence.json")
    pilot = read(HERE / "calibration.json")
    study = read(HERE / "timing.json")
    rows = study["timing"]
    cells = {**data["panel"], "pilot": data["pilot"], **pilot["panel"]}
    measurements = defaultdict(list)
    by_run = {}
    for case, group in cells.items():
        for arm in "HL":
            v = group[arm]
            if "run" not in v:
                continue
            key = case + "-" + arm
            r = rows[key]
            check(v["run"] == r["run"] and r["run"] not in by_run, "unique execution")
            by_run[r["run"]] = key
            duration = datetime.fromisoformat(v["ended"]) - datetime.fromisoformat(
                v["created"]
            )
            check(round(duration.total_seconds() * 1000) == r["wallMs"], "wall")
            check(
                0
                <= r["maxToPlannerMs"]
                <= r["prePlannerMs"]
                <= r["wallMs"] + r["starts"],
                "admission",
            )
            model = [ms for s in v["stages"] for ms in s["modelMs"]]
            check(
                r["calls"] == v["calls"] == len(model) and sum(model) == r["modelMs"],
                "model",
            )
            check(r["usd"] == v["usd"] and r["tokens"] == v["tokens"], "spend")
            if case in data["panel"]:
                old = case in ("a1", "a2", "a3", "b1", "b2")
                check(r["route"] == ("auto" if old else "wafer/nvfp4"), "cut")
                cohort = r["route"]
            else:
                cohort = case
            measurements[cohort].append(r)
    check(set(rows) == set(by_run.values()), "membership")
    for cohort, group in measurements.items():

        def med(key, group=group):
            return round(statistics.median(r[key] for r in group) / 1000, 2)

        print(
            cohort,
            len(group),
            "median seconds, wall/model/before planner",
            med("wallMs"),
            med("modelMs"),
            med("prePlannerMs"),
            "USD",
            sum(Decimal(r["usd"]) for r in group),
            "tokens",
            sum(r["tokens"] for r in group),
        )
    by_call = defaultdict(list)
    for row in study["glmStudyRequests"]:
        key = by_run[row["run"]]
        by_call[key].append(row)
    for key, r in rows.items():
        if key.split("-")[0] in pilot["panel"]:
            continue
        entries = by_call[key]
        missing = {
            "c3-L": 1930,
            "c1-H": 1930,
            "c2-H": 1927,
            "c3-H": 1927,
            "b3-L": 1926,
            "c1-L": 1926,
        }
        unpaired = key in missing
        check(len(entries) + int(unpaired) == r["calls"], "unique joins")
        check(
            sum(m["input"] + m["output"] for m in entries)
            + (missing[key] + 23 if unpaired else 0)
            == r["tokens"],
            "gateway usage",
        )
        delta = r["modelMs"] - sum(m["runtimeMs"] for m in entries)
        check(0 < delta < 2000 if unpaired else delta == 0, "model elapsed")
    check(study["unmatched"] == 6, "ambiguous simultaneous calls")
    for route in ("auto", "wafer/nvfp4"):
        joined = [
            m
            for name, calls in by_call.items()
            if rows[name]["route"] == route
            for m in calls
        ]
        durations = [m["gatewayMs"] for m in joined]
        print(
            route,
            len(joined),
            "median/maximum ms",
            statistics.median(durations),
            max(durations),
            "over 120s",
            sum(t > 120000 for t in durations),
            "retries",
            sum(m["retries"] for m in joined),
            "tariff match",
            sum(m["possible"] == [route] for m in joined),
        )


def menus():
    data = read(HERE / "evidence.json")
    for arm in "HL":
        counts = Counter()
        for case in data["panel"].values():
            v = case[arm]
            for m in v.get("menus", []):
                if not m["actual"]:
                    continue
                qs = m["menu"]["questions"]
                scores = [rank(q) for q in qs]
                n = len(m["menu"]["hypotheses"])
                counts["menus"] += 1
                counts["permutations"] += m["orders"]
                counts["first-choice"] += m["actual"] == 1
                counts["top-tie"] += scores.count(max(scores)) > 1
                counts["all-tied"] += len(set(scores)) == 1
                counts["partial"] += any(v[1] < n for v in scores)
                counts["diff"] += m["actual"] != m["server"]
                counts["lower-rank"] += scores[m["actual"] - 1] < max(scores)
                counts["initial"] += m["turn"] == 1
                counts["initial-diff"] += m["turn"] == 1 and m["actual"] != m["server"]
                counts["discovery"] += n == 0
                counts["discovery-diff"] += n == 0 and m["actual"] != m["server"]
        print(arm, dict(counts))


if __name__ == "__main__":
    latency()
    menus()
