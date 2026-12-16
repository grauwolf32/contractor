"""Reconcile the published G41D pilot summaries without accessing the stand."""

import json
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).parent


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def check(ok, label):
    if not ok:
        raise ValueError(label)


def main():
    data = read("results.json")
    shape = read("shape.json")
    prior = read("../repeat/calibration.json")["panel"]
    check(set(data["arms"]) == {"H", "L"}, "assignment")
    total = calls = before = questions = charge_after = 0
    cost = Decimal(0)
    for arm, run in data["arms"].items():
        old = prior["relace"][arm]
        check(old["native"] == "cancelled" and old["uncertain"], "censored control")
        for field in ("projectInputs", "copiedSHA256", "project"):
            check(run[field] == old[field], field)
        check(run["previous"]["writes"] == old["writes"], "old writes")
        check(
            old["alias"] == data["model"] and run["project"] == data["project"], "route"
        )
        check(run["native"] == "succeeded" and run["traceok"], "delivery")
        check(run["coverage"] == "complete" and not run["uncertain"], "coverage")
        budget = run["budget"]
        check(not budget["overrun"] and not budget["uncertain"], "budget")
        check(
            budget["maxTotalTokens"] == 983040
            and budget["verificationReserve"] == 98304,
            "cap",
        )
        stages = {s["name"]: s for s in run["stages"]}
        check(len(stages) == len(run["stages"]) == 13, "stages")
        for stage in stages.values():
            check(stage["status"] == "succeeded", stage["name"])
            if stage["name"].endswith("_select") and arm == "H":
                check(stage["tokens"] == stage["calls"] == 0, "server selection")
                continue
            check(stage["tokens"] <= stage["grant"] and stage["writes"] == 1, "role")
            check(
                stage["tokens"] == stage["throughWriteTokens"] + stage["afterTokens"],
                "time",
            )
            charge_after += stage["afterTokens"]
        check(
            stages["r3_last"]["reviewConfirmed"]
            and not stages["r3_last"]["afterCalls"],
            "review",
        )
        n = run["calls"]
        check(
            sum(s["calls"] for s in stages.values()) == n == run["traceCalls"], "model"
        )
        check(
            run["matched"] == run["priced"] == n
            and run["routeMatches"] == {"relace/fp4": n},
            "prices",
        )
        t = run["tokens"]
        check(t == run["meter"] == int(budget["spent"]) == run["traceTokens"], "traces")
        check(
            t
            == sum(s["tokens"] for s in stages.values())
            == run["inputTokens"] + run["outputTokens"],
            "tokens",
        )
        check(len(run["menus"]) == len(run["history"]) == 3, "turns")
        for i, (row, turn) in enumerate(
            zip(run["menus"], run["history"], strict=True), 1
        ):
            step = stages[f"r{i}_ask"]
            check(step["decisionConfirmed"] and step["grant"] == 65536, "design")
            check(step["afterCalls"] == step["afterTokens"] == 0, "extra request")
            check(
                row["turn"] == i
                and step["decisionRevision"] == row["revision"]["revision"],
                "pin",
            )
            menu = row["menu"]
            check(menu["state"] == turn["plan"]["state"], "state")
            qs = menu["questions"]
            questions += len(qs)
            check(all(len(q["question"]) == 1 and not q["groups"] for q in qs), "menu")
            check(1 <= row["actual"] <= len(qs) and row["server"] == 1, "choice")
            check(
                qs[row["actual"] - 1]["question"] == turn["plan"]["question"], "handoff"
            )
            check(
                not turn["plan"]["predictions"]
                and turn["observation"]["source"] == run["inputs"]["material"],
                "forecast",
            )
        out = run["output"]
        check(
            out["decision"] == "insufficient"
            and out["winner"] is None
            and out["conclusion"] is None,
            "verdict",
        )
        check(
            "East Gallery" in out["reason"]
            and "East Gallery" in out["evidence"][0]["quote"],
            "reading",
        )
        total += t
        calls += n
        cost += Decimal(run["usd"])
        before += old["tokens"]
    for key, record in shape.items():
        series, route, arm = key.split("-")
        base = prior[route][arm] if series == "g41c" else data["arms"][arm]
        check(record["run"] == base["run"], "shape run")
        for step in record["steps"]:
            check(
                step["sameArgumentMultiset"]
                and step["toolInvocations"] == step["modelProposals"],
                "tool arguments",
            )
            for name in ("questions", "expected"):
                values = step[name]
                check(
                    values["oneChar"] == (values["count"] if route == "relace" else 0),
                    "shape",
                )
    check(
        (questions, charge_after, before, total, calls)
        == (17, 28881, 1535110, 178947, 75),
        "totals",
    )
    print(f"2 Runs, 6 designer decisions, {calls} calls, {total} tokens, USD {cost}")


if __name__ == "__main__":
    main()
