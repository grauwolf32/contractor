"""Reconcile P5's GLM text-to-action results with its frozen P4 reference."""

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
    expected = old["setup"]
    candidate = expected["variants"][1]
    family, version = candidate["selector"].split("@")
    check(version == "7", "P4 selector")
    candidate["selector"] = family + "@8"
    check(data["setup"] == expected, "only the candidate version changed")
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
    check(
        s["callsByPhase"]["finalization"] == s["finalPromptCount"] == 1,
        "one continuation",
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
        check(s["acceptedFocusHash"] == s["selectedFocusHash"], "value")
    else:
        check("revision" not in s and "action" not in s, "rejected publication")
        if s["structure"] == "invalid_json":
            check(s["localReplay"] == "decode_rejected", "syntax")
        if s["structure"] == "bad_length":
            check(s["localReplay"] == "field_rejected", "field constraint")
            check(
                not 1 <= s["focusLength"] <= 256
                and s["error"] == "worker_result_invalid",
                "bounds",
            )


def verify():
    data = json.loads((ROOT / "evidence.json").read_bytes())
    old = json.loads(
        (ROOT.parent / "reading-handoff-20261215" / "evidence.json").read_bytes()
    )
    grid = setup(data, old)
    corrections = [s for r in old["rows"] for s in r["stages"] if s.get("invalidFocus")]
    check(len(corrections) == 12, "P4 overlong cases")
    for s in corrections:
        bad, good = s["focusLengths"]
        tool = "call_" + s["action"]
        check(
            bad > 256 >= good >= 1
            and s["failures"][tool] == 1
            and s["successes"] == [tool],
            "P4 corrected the same action",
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
    stalls = [
        r
        for r in rows
        if any(s.get("longestIdenticalReadFailure", 0) >= 3 for s in r["stages"])
    ]
    check(
        len(stalls) == 4 and sum(r["exact"] for r in stalls) == 3,
        "repeated read failures",
    )
    check(
        all(s["focusInSolver"] for s in observed if s.get("revision")),
        "solver arguments",
    )
    check(
        sum(s["failures"].get("read_artifact", 0) for s in observed)
        == rt["failures"]["read_artifact"],
        "read failures",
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
        f"{len(rows)} members, {len(observed)} structured turns, {accepted} decisions published"
    )


if __name__ == "__main__":
    verify()
