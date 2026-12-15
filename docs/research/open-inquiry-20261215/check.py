"""Offline G41 receipt reconciliation and production selector replay, with no gateway."""

import hashlib
import itertools
import json
import subprocess
from collections import Counter
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def check(test, why):
    if not test:
        raise ValueError(why)


def packed(obj):
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()


def receipts(data):
    counts = Counter()
    usd = Decimal(0)
    writes = {
        "ask_question",
        "request_review",
        "propose_questions",
        "choose_question",
        "assess_evidence",
        "record_observation",
        "finish_inquiry",
    }
    for arm in "DHL":
        run = data["runs"][arm]
        costs = run["callsByStage"]
        check(
            run["traceok"] and not run["uncertain"] and run["coverage"] == "complete",
            arm,
        )
        check(
            run["tokens"] == run["meter"] == run["traceTokens"] <= data["budget"], arm
        )
        check(run["calls"] == run["traceCalls"] == run["priced"], arm)
        check(sum(s["calls"] for s in run["stages"]) == run["calls"], arm)
        check(sum(s["tokens"] for s in run["stages"]) == run["tokens"], arm)
        check(
            (run["native"] == "succeeded")
            == (run["output"] is not None)
            == (arm == "D"),
            arm,
        )
        if arm != "D":
            check(run["error"]["code"] == "worker_result_finalizer_mismatch", arm)
        usd += Decimal(run["usd"])
        counts.update({k: run[k] for k in ("tokens", "calls", "traceFiles")})
        records = {r["stage"]: r for r in data["delivery"][arm]}
        check(set(records) == set(costs), arm)
        for stage in run["stages"]:
            name = stage["name"]
            calls = costs.get(name, [])
            check(len(calls) == stage["calls"], name)
            tokens = [c["input"] + c["output"] for c in calls]
            check(sum(tokens) == stage["tokens"], name)
            if not calls:
                continue
            row = records[name]
            check(row["historicalCopyTokens"] == tokens[-1], name)
            check(row["historicalMatch"] == (stage["status"] == "succeeded"), name)
            check(row["localExact"] and row["localFinalizerCalls"] == 0, name)
            check(not calls[-1]["tools"] and not calls[-2]["tools"], name)
            check(any(writes.intersection(c["tools"]) for c in calls[:-2]), name)
            counts.update(
                {
                    "copy": tokens[-1],
                    "terminal": tokens[-2],
                    "stages": 1,
                    "matched": int(row["historicalMatch"]),
                    "adjacent": int(bool(writes.intersection(calls[-3]["tools"]))),
                }
            )
    check(
        dict(counts)
        == {
            "tokens": 204795,
            "calls": 86,
            "traceFiles": 38,
            "copy": 20735,
            "terminal": 52126,
            "stages": 19,
            "matched": 17,
            "adjacent": 18,
        },
        counts,
    )
    check(usd == Decimal("0.035449767"), usd)
    print(dict(counts), "USD", usd)


def replay(data):
    stream, expected = [], []
    for arm in "HL":
        for row in data["menus"][arm]:
            menu = row["menu"]
            q = menu["questions"][row["server"] - 1]
            forecasts = {i: g["expected"] for g in q["groups"] for i in g["members"]}
            selected = {
                "kind": "ask",
                "state": menu["state"],
                "question": q["question"],
                "predictions": [
                    {"hypothesis": h, "expected": forecasts[i]}
                    for i, h in enumerate(menu["hypotheses"], 1)
                    if i in forecasts
                ],
            }
            orders = list(itertools.permutations(menu["questions"]))
            check(len(orders) == row["orders"], "order count")
            if arm == "H":
                check(row["server"] == row["actual"], "historical server")
            for questions in orders:
                stream.append(packed(dict(menu, questions=questions)))
                expected.append(selected)
    result = subprocess.run(
        ["go", "run", str(HERE / "replay.go")],
        cwd=ROOT,
        check=True,
        input=b"\n".join(stream) + b"\n",
        stdout=subprocess.PIPE,
    )
    check(
        [json.loads(line) for line in result.stdout.splitlines()] == expected, "replay"
    )
    check(len(expected) == 24, "permutations")
    print(
        "Server preserved the expected question, state and predictions in all 24 permutations."
    )


# Only the fixed evidence files in this snapshot. Report paths, project names
# and individual stage failures must not multiply one Run into several cases.
HISTORY = [
    "document-scope-20261215/runs.json",
    "evals-map/evidence/glm-hierarchy-diversity-20261214.json",
    "evals-map/evidence/glm-hint-schedules-20261214.json",
    "evals-map/evidence/glm-sibling-forecasts-20261214.json",
    "glm-evidence-20261215/review.json",
    "question-design-20261215/evidence.json",
    "question-design-20261215/high/evidence.json",
    "typed-readings-20261215/observe.json",
    "typed-readings-20261215/review.json",
    "worker-feedback-20261215/evidence.json",
    "open-inquiry-20261215/results.json",
]


def mismatches(value, run=None, workflow=None, role=None):
    if isinstance(value, dict):
        for key in ("run", "id"):
            ident = value.get(key)
            if isinstance(ident, str) and ident.startswith(("run_", "run-eval-")):
                run, workflow = ident, value.get("workflow")
                role = value.get("role")
                break
        for child in value.values():
            yield from mismatches(child, run, workflow, role)
    elif isinstance(value, list):
        for child in value:
            yield from mismatches(child, run, workflow, role)
    elif value == "worker_result_finalizer_mismatch":
        check(run is not None, "unbound failure code")
        yield run, (workflow, role)


def history():
    lost = {}
    for src in HISTORY:
        records = dict(mismatches(json.loads((HERE.parent / src).read_bytes())))
        check(records, src)
        lost.update(records)
    reviews = sum(str(w).startswith("research-review@") for w, _ in lost.values())
    embedded = sum(
        w == "question-g40b@3" and role == "review" for w, role in lost.values()
    )
    adaptive = json.loads(
        (HERE.parent / "worker-feedback-20261215/evidence.json").read_bytes()
    )
    # The source report explicitly identifies the failed stage as the final review.
    example = adaptive["experiments"]["adaptive"]["runs"][4]
    check(
        example["run"] in lost
        and example["trace"]["tools"]["record_research_review"] == 1,
        "Adaptive review receipt",
    )
    check(embedded == 2, "G40B review losses")
    check((len(lost), reviews) == (17, 5), "failure inventory")
    print(
        len(lost),
        "distinct Runs with copy mismatches, including",
        reviews + embedded + 1,
        "reviews",
    )


if __name__ == "__main__":
    panel = json.loads((HERE / "holdout.json").read_bytes())
    check(
        hashlib.sha256(packed(panel)).hexdigest()
        == "7a8414602180c6487d0e81d71eb2f68cbce1455b11912e885ab4e9fa67208a30",
        "panel",
    )
    data = json.loads((HERE / "results.json").read_bytes())
    receipts(data)
    history()
    replay(data)
