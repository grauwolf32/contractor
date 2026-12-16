"""Reproduce the two-round answers, qualified paths, usage and inputs offline."""

import json
from datetime import datetime
from decimal import Decimal

from check import require
from score import recount
from verify import verify
from worlds import ROOT, digest, initial, make, transition


def read(name):
    return json.loads((ROOT / (name + ".json")).read_bytes())


def sha(obj):
    return digest(
        json.dumps(
            obj,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    )


def label(r):
    return r["id"] + r["arm"] + ("R" if r["phase"] == "R" else "")


def inputs(runs, settings):
    commits = {}
    states = {w["id"]: w for w in make()}
    for r in runs:
        k = r["id"]
        role = r["phase"] if r["phase"] != "Q" else r["arm"]
        require(r["workflow"] == settings["workflows"][role]["ref"], "role")
        if role == "R" or not r.get("delivered"):
            continue
        w = states[k]
        state = initial(w) if role == "S" else states[k + "X"]
        offered = r["delivered"]["submission"]
        stage, record = transition(w, state, offered)
        if role == "S":
            states[k + "X"] = stage
        commits[label(r)] = {
            "archive": r["archive"],
            "commitment": sha(offered),
            "answers": sha(record),
        }
        require(
            r["formatChecks"] >= 1 and r["worker"] and r["output"], "check and publish"
        )
    require(commits == settings["rounds"], "all forecasts and answers")


def check_costs(runs, costs):
    times = []
    n = 0
    for r in runs:
        require(
            r["cap"] == 1200000 and r["overrun"] == (r["spent"] > 1200000),
            "worker budget",
        )
        require(r["traceFiles"] >= 2 and r["attempts"] == 1, "trace")
        require(
            r["actualPlacement"]
            and all("local/gw-home" in labels for labels in r["actualPlacement"]),
            "placement",
        )
        bill = costs[label(r)]
        require(
            r["coverage"] == "complete"
            # OBS-R122 counts physical attempts, including internal retries.
            and int(r["priced"]) == bill["transport"]
            and bill["transport"] >= r["calls"] == bill["total"],
            "metering",
        )
        calls = bill["matches"]
        faults = bill["unmetered"]
        require(
            len(calls) + len(faults) == r["calls"]
            and all(e["reason"] for e in faults)
            and all(z[4] == "success" for z in calls),
            "missing cost",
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
    active = peak = 0
    for _, step in sorted(times):
        active += step
        peak = max(peak, active)
    require(active == 0 and peak <= 8, "concurrency")
    print("Runs", len(runs), "matched calls", n, "peak", peak)


def main():
    verify()
    settings = read("settings")
    costs = read("costs")
    runs = read("runs")
    names = [label(r) for r in runs]
    require(
        set(names) == set(costs)
        and names == [k for order in settings["order"].values() for k in order],
        "panel",
    )
    inputs(runs, settings)
    check_costs(runs, costs)
    result = recount(make(), runs)
    require(result == read("results"), "replay")
    for group in ("pilot", "main"):
        trial = "pilot" if group == "pilot" else "test"
        paths = result["groups"][group]
        require(
            paths["A"]["spent"] + paths["B"]["spent"]
            == settings["actual"][trial]["all"]["tokens"]
            + settings["actual"][trial]["S"]["tokens"],
            "shared cost",
        )
        for arm in "AB":
            s = paths[arm]
            require(
                s["correct"] + s["errors"] + s["open"] + s["missing"] == s["n"]
                and s["initialTruth"] + s["recovered"] == s["present"]
                and s["initialTruth"] - s["lost"] + s["recoveredSelected"]
                == s["correct"],
                "denominators",
            )
    print("G54 checks passed")


if __name__ == "__main__":
    main()
