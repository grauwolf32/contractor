"""Offline checks for the G41E schema ablation, assignments and cost ledger."""

import json
import re
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).parent


def read(name):
    return json.loads((HERE / name).read_bytes())


def check(condition, label):
    if not condition:
        raise ValueError(label)


def schemas():
    old = read("before-menu.json")
    new = read("after-menu.json")
    params = old[0]["function"]["parameters"]
    check(params["additionalProperties"] is False, "closed function")
    check(
        params["properties"]["hypotheses"]["items"] == {"type": "string"},
        "free hypotheses",
    )
    for record, field in (("MenuQuestion", "question"), ("AnswerGroup", "expected")):
        spec = params["$defs"][record]["properties"][field]
        check(spec.pop("pattern") == r"\S", "previous pattern")
        check((spec["minLength"], spec["maxLength"]) == (1, 1024), "bounds")
    check(new == old, "unrelated declaration change")
    cases = [
        "A",
        "A longer question?",
        "換行\nПеренос",
        " \t\n",
        "",
        "文" * 1024,
        "文" * 1025,
    ]
    for s in cases:
        search = re.search(r"\S", s) is not None
        whole = re.fullmatch(r"[\s\S]*\S[\s\S]*", s) is not None
        check(search == whole, "whole-string regex")
        check(bool(re.fullmatch(r"\S", s)) == (len(s) == 1 and search), "full match")


def verify_arm(arm, v, prior, trace, task):
    check(
        prior["native"] == "succeeded"
        and prior["output"]["decision"] == "insufficient",
        "control",
    )
    check(prior["run"] == v["previous"]["run"] == trace["before"]["run"], "old run")
    check(v["run"] == trace["after"]["run"] and v["run"] != prior["run"], "new run")
    check(
        trace["before"]["initialRequest"] == trace["after"]["initialRequest"],
        "initial prompt",
    )
    for key in (
        "project",
        "workflow",
        "projectInputs",
        "copiedSHA256",
        "bindingDigest",
    ):
        check(prior[key] == v[key], key)
    check(v["native"] == "succeeded" and v["traceok"], "delivery")
    calls = v["calls"]
    check(v["matched"] == v["priced"] == v["traceCalls"] == calls, "coverage")
    check(
        v["routeMatches"] == {"relace/fp4": calls} and v["coverage"] == "complete",
        "route",
    )
    budget = v["budget"]
    check(
        budget["maxTotalTokens"] == 983040 and budget["verificationReserve"] == 98304,
        "budget",
    )
    check(not budget["overrun"] and not budget["uncertain"], "settlement")
    check(
        v["meter"] == int(budget["spent"]) == v["tokens"] == v["traceTokens"], "charges"
    )
    check(v["inputTokens"] + v["outputTokens"] == v["tokens"], "token split")
    stages = {s["name"]: s for s in v["stages"]}
    check(len(stages) == len(v["stages"]) == 13, "stages")
    for field in ("tokens", "calls"):
        check(sum(s[field] for s in v["stages"]) == v[field], field)
    for s in v["stages"]:
        check(s["status"] == "succeeded", "stage status")
        if arm == "H" and s["name"].endswith("_select"):
            check(s["calls"] == s["tokens"] == 0, "server selection")
        else:
            check(s["tokens"] <= s["grant"] and s["writes"] == 1, "role")
    check(stages["r3_last"]["reviewConfirmed"], "review receipt")
    check(
        len(v["menus"]) == len(v["history"]) == len(trace["after"]["steps"]) == 3,
        "turns",
    )
    forecasts = []
    for i, (row, t, shape) in enumerate(
        zip(v["menus"], v["history"], trace["after"]["steps"], strict=True), 1
    ):
        step = stages[f"r{i}_ask"]
        check(
            step["decisionConfirmed"]
            and step["decisionRevision"] == row["revision"]["revision"],
            "decision",
        )
        check(step["afterCalls"] == step["afterTokens"] == 0, "terminal write")
        check(
            shape["stage"] == step["name"] and shape["modelCalls"] == step["calls"],
            "span",
        )
        check(
            shape["sameArguments"]
            and shape["exactSavedMenu"]
            and shape["proposals"] == 1,
            "arguments",
        )
        m = row["menu"]
        check(m["state"] == t["plan"]["state"], "state")
        qs = m["questions"]
        check(len(qs) == shape["questions"]["count"] == 3, "questions")
        check(all(len(q["question"]) > 1 for q in qs), "labels")
        check(len(m["hypotheses"]) == (0 if i == 1 else 3), "pool")
        step_forecasts = [g["expected"] for q in qs for g in q["groups"]]
        check(len(step_forecasts) == shape["expected"]["count"], "number of forecasts")
        check(all(len(x) > 1 for x in step_forecasts), "forecast labels")
        forecasts.extend(step_forecasts)
        for q in qs:
            groups = q["groups"]
            check(len(groups) == (0 if i == 1 else 3 if arm == "H" else 2), "groups")
            members = [pos for g in groups for pos in g["members"]]
            check(
                len(set(members)) == len(members)
                and all(1 <= n <= len(m["hypotheses"]) for n in members),
                "positions",
            )
        check(1 <= row["actual"] <= 3 and row["orders"] == 6, "choice")
        scores = []
        for q in qs:
            sizes = [len(g["members"]) for g in q["groups"]]
            pairs = (sum(sizes) ** 2 - sum(size**2 for size in sizes)) // 2
            scores.append((pairs, sum(sizes)))
        check(len(set(scores)) == 1, "tie on both selection criteria")
        check(
            row["server"]
            == 1 + min(range(len(qs)), key=lambda j: qs[j]["question"].encode("utf-8")),
            "byte order",
        )
        if arm == "H":
            check(row["actual"] == row["server"], "server replay")
        selected = qs[row["actual"] - 1]
        check(t["plan"]["question"] == selected["question"], "question")
        expected = {
            m["hypotheses"][n - 1]: g["expected"]
            for g in selected["groups"]
            for n in g["members"]
        }
        check(
            {p["hypothesis"]: p["expected"] for p in t["plan"]["predictions"]}
            == expected,
            "forecast transfer",
        )
        obs = t["observation"]
        check(obs["source"] == v["inputs"]["material"], "pinned source")
        check(obs["quote"] is None or obs["quote"] in task["material"], "excerpt")
    out = v["output"]
    check(out["goal"] == task["goal"] and out["decision"] == "sufficient", "verdict")
    check("East Gallery" in out["conclusion"] and out["winner"] == "H1", "keyed venue")
    check(out["citations"] == [e["turn"] for e in out["evidence"]], "references")
    eligible = []
    for e in out["evidence"]:
        turn = v["history"][e["turn"] - 1]
        check(
            e["quote"] == turn["observation"]["quote"]
            and e["source"] == v["inputs"]["material"],
            "quote",
        )
        check(
            [{k: p[k] for k in ("hypothesis", "expected")} for p in e["predictions"]]
            == turn["plan"]["predictions"],
            "recorded predictions",
        )
        if e["quote"] and any(
            p["id"] == out["winner"] and p["hypothesis"] == out["conclusion"]
            for p in e["predictions"]
        ):
            eligible.append(e["turn"])
    check(eligible == ([2] if arm == "H" else [2, 3]), "eligibility")
    return len(forecasts)


def main():
    schemas()
    data = read("results.json")
    control = read("../designer/results.json")
    traces = read("trace-check.json")
    task = read("../repeat/calibration.json")["cases"]["relace"]
    check(set(data["arms"]) == set(traces) == {"H", "L"}, "assignment")
    for key in ("model", "workflows", "project"):
        check(data[key] == control[key], key)
    arms = data["arms"]
    counts = [verify_arm(k, arms[k], control["arms"][k], traces[k], task) for k in "HL"]
    check(counts == [18, 12], "forecasts")
    check(sum(v["calls"] for v in arms.values()) == 63, "total calls")
    check(sum(v["tokens"] for v in arms.values()) == 141637, "total tokens")
    check(
        sum(Decimal(v["usd"]) for v in arms.values()) == Decimal("0.009438648"),
        "total cost",
    )
    print(
        "G41E: 2/2 settled, 6 menus, 18 questions, 30 grouped forecasts, 63 calls, 141637 tokens"
    )


if __name__ == "__main__":
    main()
