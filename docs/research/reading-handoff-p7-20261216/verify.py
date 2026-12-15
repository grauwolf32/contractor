"""Reconcile P7 correction depth, handoff validation and report quality against P6."""

import json
from collections import Counter
from decimal import Decimal
from pathlib import Path
from statistics import median

ROOT = Path(__file__).parent


def check(ok, label):
    if not ok:
        raise ValueError(label)


def setup(data, old):
    check(data["anchor"] == old["experimentId"], "reference experiment")
    check(data["sourceCohort"] == data["cohort"] == old["cohort"], "cohort")
    check(data["model"] == old["model"], "model")
    check(data["actions"] == old["actions"], "dispatch table")
    check(data["order"] == old["order"], "order")
    for key in (
        "projectId",
        "controlMode",
        "executionKind",
        "serverRevision",
        "objective",
        "setup",
        "manifestSHA256",
        "localEncoding",
    ):
        check(data[key] == old[key], key)
    expected = old["setup"]
    transport = data["localEncoding"]["json_schema"]
    check(transport["strict"], "strict encoding")
    options = transport["schema"]["properties"]["decision"]["anyOf"]
    check({"type": "null"} in options, "abstention")
    lengths = {}
    for c in options:
        if c.get("type") == "object":
            fields = c["properties"]
            focus = fields["arguments"]["properties"]["focus"]
            lengths[fields["action"]["enum"][0]] = (
                focus["minLength"],
                focus["maxLength"],
            )
    check(lengths == dict.fromkeys(data["actions"], (1, 256)), "argument constraints")
    return Counter(
        (arm["id"], case, sample)
        for arm in expected["variants"]
        for case in expected["caseIds"]
        for sample in range(1, expected["repetitions"] + 1)
    )


def check_turn(s):
    check(s["telemetryComplete"] and s["modelVerified"], "incomplete turn")
    turns = s["turns"]
    check(1 <= len(turns) <= 4, "up to three correction calls")
    check(
        s["callsByPhase"]["finalization"] == len(turns) and s["finalPromptCount"] == 1,
        "initial decision and actual calls",
    )
    check(
        sum(t["tokens"] for t in turns) == s["phaseTokens"]["finalization"],
        "turn usage",
    )
    for n, turn in enumerate(turns):
        check(
            turn["index"] == n
            and not turn["tools"]
            and not turn["toolCall"]
            and not turn["truncated"],
            "closed structured turn",
        )
        if n:
            check(
                turn["feedback"] and turn["retained"],
                "length feedback and retained history",
            )
            check(
                turns[n - 1]["structure"] == "bad_length"
                and turns[n - 1]["focusLength"] > 256,
                "eligible correction",
            )
        if turn["structure"] in ("valid", "bad_length"):
            check(
                (1 <= turn["focusLength"] <= 256) == (turn["structure"] == "valid"),
                "length classification",
            )
    check(
        turns[-1]["structure"] == s["structure"]
        and turns[-1]["answerHash"] == s["answerHash"],
        "final result",
    )
    check(
        s["mainToolsOffered"] and not s["finalTools"] and not s["finalToolCall"],
        "capabilities",
    )
    check(s["mainText"] and not s["previousHadCall"], "terminal prose")
    check(
        s["retainedAssignment"] and s["retainedHistory"] and s["retainedText"],
        "history",
    )
    check(
        s["callsAfterFinal"] == 0 and s["finalPosition"] == s["models"],
        "last model call",
    )
    check(
        s["finalInputTokens"] + s["finalOutputTokens"]
        == s["phaseTokens"]["finalization"],
        "cost",
    )
    if s["structure"] == "valid":
        check(s["localReplay"] == "accepted", "accepted by local replay")
        check(s["action"] == s["selected"] and s["revision"], "receipt")
        check(1 <= s["acceptedLength"] == s["focusLength"] <= 256, "length")
        check(
            s["acceptedFocusHash"] == s["selectedFocusHash"] == turns[-1]["focusHash"],
            "value",
        )
    else:
        check("revision" not in s and "action" not in s, "rejected publication")
        if s["structure"] == "invalid_json":
            check(s["localReplay"] == "rejected", "syntax")
        if s["structure"] == "bad_length":
            check(s["localReplay"] == "rejected", "field constraint")
            check(
                not 1 <= s["focusLength"] <= 256
                and s["error"] == "worker_result_invalid",
                "bounds",
            )


def verify():
    data = json.loads((ROOT / "evidence.json").read_bytes())
    old = json.loads(
        (ROOT.parent / "reading-handoff-p6-20261216" / "evidence.json").read_bytes()
    )
    grid = setup(data, old)
    check(
        len(data["pilots"]) == 2
        and all(p["state"] == "succeeded" for p in data["pilots"]),
        "pilots",
    )
    check(
        data["efficiency"]["count"] == 24 and data["efficiency"]["unresolved"] == 0,
        "efficiency",
    )
    rows = data["rows"]
    check(
        len(grid) == 48
        and Counter((r["variant"], r["case"], r["sample"]) for r in rows) == grid,
        "matrix",
    )
    check(len({r["memberId"] for r in rows}) == 48, "members")
    ids = {r["runId"] for r in rows if "runId" in r}
    check(len(ids) == sum("runId" in r for r in rows), "unique Runs")
    check(
        not ids.intersection(p["runId"] for p in data["pilots"] + old["rows"]),
        "independent Runs",
    )
    check_turn(data["pilots"][1]["stages"][0])
    inputs = {r["case"]: r["inputSHA256"] for r in old["rows"]}
    observed = []
    accepted = 0
    for r in rows:
        if "inputSHA256" in r:
            check(r["inputSHA256"] == inputs[r["case"]], "input bytes")
        if "ratesQ1" in r:
            # One shipment per ID at its last effective tariff.
            reference = 25 + 37 + 26 + 25 + 40 + 55
            check(
                r["case"] == "rates"
                and (r["ratesQ1"] == reference) == (r["items"]["q1"] == "correct"),
                "rates q1",
            )
        if "items" in r:
            check(
                len(r["items"]) == 8
                and r["exact"]
                == all(x in {"correct", "rejected"} for x in r["items"].values()),
                "score",
            )
        if "workerTokens" in r:
            check(
                r["workerTokens"]
                == r["nativeTokens"]
                == sum(sum(s["phaseTokens"].values()) for s in r["stages"]),
                "usage",
            )
        for s in r["stages"]:
            if s["telemetryComplete"]:
                check(
                    s["models"] == s["metricsCalls"] == sum(s["callsByPhase"].values())
                    and s["modelVerified"],
                    "trace",
                )
            for reader in ("read_input", "read_artifact"):
                reads = [i for i in s["reads"] if i["tool"] == reader]
                check(len(reads) == s["calls"].get(reader, 0), "tool count")
                check(
                    sum(not i["ok"] for i in reads) == s["failures"].get(reader, 0),
                    "tool errors",
                )
                for i in reads:
                    if not i["ok"]:
                        continue
                    if i["assignedRef"]:
                        expected = r["inputSHA256"]
                    else:
                        check(
                            reader == "read_artifact"
                            and s["role"] == "solver"
                            and i["otherRef"]["name"] == "report"
                            and i["otherRef"]["revision"],
                            "solver reread",
                        )
                        expected = i["otherSHA256"]
                    check(i["whole"] and i["contentSHA256"] == expected, "read bytes")
            if s["role"] != "router":
                continue
            check(r["variant"] == "handoff", "candidate")
            if s.get("finalizer"):
                observed.append(s)
                check_turn(s)
            solvers = [a["stage"] for a in r["stages"] if a["role"] == "solver"]
            if "revision" in s:
                accepted += 1
                check(solvers == [data["actions"][s["action"]]["nextStage"]], "solver")
            else:
                check(not solvers and "outputRevision" not in r, "no dispatch")
    rt = data["stats"]["router"]
    check(accepted == rt["accepted"], "accepted")
    levels = []
    for n in range(4):
        reaching = [s for s in observed if len(s["turns"]) > n]
        levels.append(
            {
                "attempt": n,
                "requests": len(reaching),
                "accepted": sum(
                    bool(s.get("revision")) and len(s["turns"]) == n + 1
                    for s in reaching
                ),
                "tokens": sum(s["turns"][n]["tokens"] for s in reaching),
            }
        )
    check(rt["byDepth"] == levels, "outcome by attempt")
    check(sum(x["accepted"] for x in levels) == accepted, "one acceptance per router")
    routers = [s for r in rows for s in r["stages"] if s["role"] == "router"]
    check(len(routers) == rt["n"], "router count")
    check(all(s["readInputOffered"] for s in routers), "named reader offered")
    check(
        sum(s["firstReadProbe"] and s["firstReadSuccessful"] for s in routers)
        == rt["firstNamedSuccess"],
        "first read",
    )
    for field in ("calls", "failures"):
        check(sum((Counter(s[field]) for s in routers), Counter()) == rt[field], field)
    check(
        all(s["focusInSolver"] for s in observed if s.get("revision")),
        "solver arguments",
    )
    check(
        sum(s["retainedResults"] for s in observed)
        == sum(sum(s["calls"].values()) for s in observed),
        "retained tool responses",
    )
    check(
        sum((Counter(s["readShapes"]) for s in observed), Counter())
        == rt["readShapes"],
        "reader shapes",
    )
    check(len(observed) == rt["finalized"], "structured count")
    check(Counter(s["structure"] for s in observed) == rt["forms"], "outcomes")
    check(median(s["finalMs"] for s in observed) == rt["medianFinalMs"], "duration")
    check(
        sum(s["phaseTokens"]["finalization"] for s in observed) == rt["finalTokens"],
        "final tokens",
    )
    pairs = {}
    for r in rows:
        pairs.setdefault((r["case"], r["sample"]), {})[r["variant"]] = r
    for mode in ("native", "all"):

        def result(r, mode=mode):
            ok = (
                r["assessment"] == "pass" if mode == "native" else r.get("exact", False)
            )
            return "pass" if ok else "miss"

        counts = Counter(
            result(p["direct"]) + "-" + result(p["handoff"]) for p in pairs.values()
        )
        check(counts == data["stats"]["pairs"][mode], mode)
    for arm in ("direct", "handoff"):
        group = [r for r in rows if r["variant"] == arm]
        stats = data["stats"][arm]
        check(
            len(group) == stats["n"] == data["native"]["counts"][arm]["expected"],
            "denominator",
        )
        check(
            sum(r["state"] == "succeeded" for r in group)
            == stats["success"]
            == data["native"]["counts"][arm]["executionSucceeded"],
            "published",
        )
        check(
            sum(r.get("exact", False) for r in group) == stats["all"]["exact"], "exact"
        )
        check(
            sum(Decimal(r.get("usd", "0")) for r in group)
            == Decimal(stats["amount"])
            == Decimal(data["cost"][arm]["amount"]),
            "amount",
        )
    print(
        f"{len(rows)} members, {len(observed)} finalizers, {accepted} decisions published, {sum(x['requests'] for x in levels[1:])} corrections"
    )


if __name__ == "__main__":
    verify()
