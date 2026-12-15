"""Recount the GLM decision denominator from the recorded per-member evidence."""

import json
from collections import Counter
from datetime import datetime
from decimal import Decimal
from pathlib import Path


def check(ok, label):
    if not ok:
        raise ValueError(label)


def verify():
    data = json.loads(Path(__file__).with_name("evidence.json").read_text())
    rows = data["rows"]
    setup = data["setup"]
    grid = Counter(
        (arm["id"], case, sample)
        for arm in setup["variants"]
        for case in setup["caseIds"]
        for sample in range(1, setup["repetitions"] + 1)
    )
    check(len(grid) == 48, "expected matrix")
    check(
        Counter((r["variant"], r["case"], r["sample"]) for r in rows) == grid, "members"
    )
    runs = [r["runId"] for r in rows if "runId" in r]
    check(len(set(runs)) == len(runs), "repeated Run")
    check(
        not set(runs).intersection(p["runId"] for p in data["pilots"]),
        "pilot in matrix",
    )
    check(data["sourceCohort"] != data["cohort"], "P3 and P4 groups")
    recovery = data["recoveryChecks"]
    beats = [datetime.fromisoformat(x["heartbeat"]) for x in recovery]
    leases = [datetime.fromisoformat(x["lease"]) for x in recovery]
    check(
        all(
            x["state"] == "idle" and x["available"] == 4 and x["fleetSlots"] == 13
            for x in recovery
        ),
        "recovered capacity",
    )
    check(
        all(
            isinstance(x["checks"][service], (int, float))
            for x in recovery
            for service in ("allocationRpc", "heartbeat", "trace")
        ),
        "restored connections",
    )
    check(beats == sorted(set(beats)) and beats[-1] >= leases[0], "heartbeat renewal")
    stats = data["stats"]
    observed = triggered = accepted = after = main_calls = 0
    inputs = {}
    rejected = Counter()
    retries = 0
    failed_focus = 0
    actions = Counter()
    for r in rows:
        if "inputSHA256" in r:
            check(
                inputs.setdefault(r["case"], r["inputSHA256"]) == r["inputSHA256"],
                "case",
            )
        if "items" in r:
            check(len(r["items"]) == 8, "answer count")
            correct = all(
                item in ("correct", "rejected") for item in r["items"].values()
            )
            check(r["exact"] == correct, "answer key")
        if "workerTokens" in r:
            total = sum(sum(s["phaseTokens"].values()) for s in r["stages"])
            check(total == r["workerTokens"] == r["nativeTokens"], "measured usage")
            check(r["exactUnderWorkerCut"] == (r["exact"] and total <= 65536), "cutoff")
        for s in r["stages"]:
            if s["telemetryComplete"]:
                check(
                    s["models"] == sum(s["callsByPhase"].values()) == s["metricsCalls"],
                    "trace",
                )
                check(s["modelVerified"], "model")
            if s["role"] != "router":
                continue
            check(r["variant"] == "handoff", "unexpected route")
            rejected.update(s["failures"])
            retries += int(bool(s["failures"]))
            failed_focus += sum(not 1 <= size <= 256 for size in s["focusLengths"])
            if "finalizer" in s:
                check(s["telemetryComplete"], "incomplete decision")
                observed += 1
                main_calls += s["callsByPhase"]["main"]
                calls = s["callsByPhase"]["finalization"]
                check(
                    calls == int(s["finalizer"]) and calls in (0, 1), "structured turn"
                )
                if s["telemetryComplete"]:
                    check(s["finalPromptCount"] == calls, "finalization trace")
                triggered += calls
            if "action" in s:
                name = s["action"]
                actions[(r["case"], name)] += 1
                check(name in data["actions"] and s.get("revision"), "decision")
                if s["successes"]:
                    check(
                        s["successes"] == ["call_" + name] and not s["finalizer"],
                        "direct",
                    )
                    accepted += 1
                    after += s["postActionModels"]
                if r["state"] == "succeeded":
                    check(
                        [t["stage"] for t in r["stages"] if t["role"] == "solver"]
                        == [data["actions"][name]["nextStage"]],
                        "selected solver",
                    )
    router = stats["router"]
    check(set(inputs) == set(setup["caseIds"]), "input coverage")
    check(router["n"] == stats["handoff"]["n"], "router denominator")
    check(observed == router["n"] - router["unobserved"], "observed decisions")
    check(rejected == router["failures"], "tool rejections")
    check(retries == router["retryRuns"], "retries")
    check(failed_focus == router["invalidFocus"], "focus length")
    check(
        triggered == router["finalized"] and accepted == router["direct"],
        "decision type",
    )
    check(after == router["post"], "calls after acceptance")
    check(main_calls == router["observedMain"], "observed requests")
    check(
        sum(
            s["callsByPhase"].get("main", 0)
            for r in rows
            for s in r["stages"]
            if s["role"] == "router"
        )
        == router["main"],
        "all recorded router requests",
    )
    check(
        len(runs) == 48 and len({r["memberId"] for r in rows}) == 48,
        "unique members",
    )
    check(len(data["leaderboard"]) == 2, "leaderboard groups")
    check(data["efficiency"]["count"] == 24, "pairs")
    check(
        sum(r.get("nativeTokens", 0) for r in rows) == data["observedTokens"],
        "panel usage",
    )
    check(
        {f"{k}-{v}": n for (k, v), n in actions.items()} == router["matrix"], "actions"
    )
    for arm in ("direct", "handoff"):
        group = [r for r in rows if r["variant"] == arm]
        check(
            len(group) == data["native"]["counts"][arm]["expected"], "arm denominator"
        )
        check(
            sum(r["state"] == "succeeded" for r in group)
            == stats[arm]["success"]
            == data["native"]["counts"][arm]["executionSucceeded"],
            "delivery",
        )
        check(
            sum(r.get("exact", False) for r in group) == stats[arm]["all"]["exact"],
            "exact",
        )
        check(
            sum(Decimal(r.get("usd", "0")) for r in group)
            == Decimal(stats[arm]["amount"])
            == Decimal(data["cost"][arm]["amount"]),
            "cost",
        )
    print(
        f"{len(rows)} members, {triggered}/{observed} finalizations, {accepted} direct decisions"
    )


if __name__ == "__main__":
    verify()
