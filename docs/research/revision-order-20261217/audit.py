"""Validate paired projections, whole-grid scoring and metering without model calls."""

from datetime import datetime
from decimal import Decimal

from check import require
from score import label, read, recount
from verify import verify
from worlds import make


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
    settings, runs, results, costs = map(read, ("settings", "runs", "results", "costs"))
    require(recount(make(), runs) == results, "outcomes")
    require(settings["rounds"] == results["commitments"], "frozen rounds")
    require(
        len(settings["rounds"])
        == sum(r["phase"] != "R" and bool(r.get("delivered")) for r in runs),
        "all commitments",
    )
    for r in runs:
        k = label(r)
        require(r["workflow"] == settings["workflows"][r["role"]]["ref"], "workflow")
        if r.get("delivered"):
            require(
                r["formatChecks"] and r["worker"] and r["output"], "checked publication"
            )
            if k in settings["rounds"]:
                require(settings["rounds"][k]["archive"] == r["archive"], "frozen file")
    names = [label(r) for r in runs]
    require(
        set(names)
        == set(costs)
        == {z for t in settings["outcomes"].values() for z in t["finished"]},
        "membership",
    )
    check_costs(runs, costs)
    # Independent comparisons of the selected column and all historical labels.
    index = {label(r): r for r in runs}
    cases = {w["id"]: w for w in make()}
    for p in results["paths"]:
        k = p["id"]
        w = cases[k]
        seen = {(x, y): z for x, y, z in w["initial"]}
        rules = []
        for i, b in enumerate([p["seed"]] + p["batches"]):
            if not b:
                continue
            r = index[k + ("S" if i == 0 else p["arm"] + str(i))]
            proposal = r["delivered"]["submission"]
            require(r["role"] != "Q" or not proposal["rules"], "no early addition")
            rules.extend(proposal["rules"])
            require(
                sorted(proposal["questions"]) == [row[:2] for row in b["observed"]],
                "question set",
            )
            for (x, y, z), pred in zip(b["observed"], b["forecasts"], strict=True):
                require(
                    (x, y) not in seen and z == int(w["truth"][16 * x + y]),
                    "fresh answer",
                )
                require(
                    [int(rule["bits"][16 * x + y]) for rule in rules] == pred,
                    "forecasts",
                )
                seen[x, y] = z
            fits = [
                r
                for r in rules
                if all(int(r["bits"][16 * x + y]) == z for (x, y), z in seen.items())
            ]
            require(len(fits) == b["after"], "survivors")
        if p["decision"] == "MISSING":
            continue
        require(
            len(seen) == 40
            and p["available"] == any(r["bits"] == w["truth"] for r in rules),
            "final inventory",
        )
        if p["decision"] != "OPEN":
            import hashlib

            rules.sort(key=lambda r: hashlib.sha256(r["bits"].encode()).digest())
            pick = rules[int(p["decision"][1:]) - 1]
            require(
                (pick["bits"] == w["truth"]) == p["correct"]
                and (pick not in fits) == p["contradiction"],
                "exact decision",
            )
    for group in ("pilot", "main"):
        report = results["groups"][group]
        sample = [
            r for r in runs if r["id"].startswith("p" if group == "pilot" else "n")
        ]
        require(
            report["A"]["spent"] + report["B"]["spent"]
            == sum(r["spent"] * (1 + (r["role"] == "S")) for r in sample),
            "shared cost",
        )
        for arm in "ABD":
            s = report[arm]
            require(
                s["correct"] + s["wrong"] + s["open"] + s["missing"]
                == s["n"]
                == (2 if group == "pilot" else 12),
                "denominator",
            )
    print("G55 checks passed")


if __name__ == "__main__":
    main()
