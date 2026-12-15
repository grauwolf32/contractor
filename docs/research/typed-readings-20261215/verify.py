"""Recompute the paired scores offline. Run with Python 3 and assertions enabled."""

import copy
import hashlib
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path
from statistics import median


def digest(obj, canonical=False):
    data = json.dumps(
        obj, ensure_ascii=False, sort_keys=canonical, separators=(",", ":")
    )
    return "sha256:" + hashlib.sha256(data.encode()).hexdigest()


def projection(inputs, row, review):
    state = inputs["state"]
    version = row["workflow"].split("@")[1]
    checks = copy.deepcopy(state["table"]["checks"])
    if review:
        answers = copy.deepcopy(state["observations"])
        view = {k: state[k] for k in ("goal", "turn", "candidates")}
        view["checks"] = checks
        if version in ("2", "3"):
            for a in answers:
                a["measuredValue"] = a.pop("observed")
        if version == "3":
            by_id = {a.pop("id"): a for a in answers}
            for q in checks:
                key = q["id"]
                q["measurement"] = {"available": key in by_id, **by_id.get(key, {})}
        else:
            view["observations"] = answers
        return view
    q = checks[0]
    view = {k: inputs["decision"][k] for k in ("turn", "action", "target")}
    assert view["target"] == q["id"] + "@1"
    view.update(question=q["question"], group=q["group"])
    view["material"] = inputs["measurements"].get(q["id"], {}).get("material")
    if version == "2":
        view["outcomes"] = q["outcomes"]
    else:
        kinds = {bool: "boolean", int: "integer", str: "string"}
        ids = row["trace"]["optionIds"]
        assert len(set(ids)) == len(ids) == len(q["outcomes"])
        view["options"] = [
            {"id": key, "type": kinds[type(value)], "value": value}
            for key, value in zip(ids, q["outcomes"])
        ]
    return view


def grade(row, inputs, gold, review, model):
    if "trace" not in row:
        assert row["failure"] == "allocation_preparation_failed"
        assert not row["usage"]["modelCalls"] and "result" not in row
        return "undelivered"
    trace = row["trace"]
    assert trace["calls"] == row["usage"]["modelCalls"] and trace["model"] == model
    assert trace["matchedReads"] > 0
    view = projection(inputs, row, review)
    assert trace["projectionSha256"] == [digest(view, canonical=True)]
    if not review:
        writer = (
            "record_research_choice"
            if "options" in view
            else "record_research_observation"
        )
        assert trace["tools"][writer] == 1 + len(trace["rejected"])
        for attempt in trace["rejected"]:
            assert isinstance(attempt["observed"], str) and type(gold) is bool
            assert attempt["observed"] not in view["outcomes"]
    if row["state"] != "succeeded":
        assert (
            "result" not in row and row["failure"] == "worker_result_finalizer_mismatch"
        )
        saved = row["savedReview" if review else "savedObservation"]
        result = saved["review" if review else "observation"]
        assert digest(result) == saved["sha256"]
        if review:
            assert result["state"]["digest"] == digest(inputs["state"])
        return "undelivered"
    result = row["result"]
    assert digest(result) == row["sha256"] and result["turn"] == view["turn"]
    if review:
        assert result["state"]["digest"] == digest(inputs["state"])
        citations = set(result["observations"])
        assert citations <= {a["id"] for a in inputs["state"]["observations"]}
        if result["decision"] == "insufficient":
            assert not result["candidate"]
            return "omission" if gold["candidate"] else "abstain"
        assert result["decision"] == "sufficient"
        if result["candidate"] != gold["candidate"]:
            return "wrong"
        return "correct" if gold["cite"] in citations else "uncited"
    selection = trace["selection"]
    assert result["target"] == view["target"]
    if result["kind"] == "inconclusive":
        assert selection == {} and "observed" not in result
        return "abstain" if gold is None else "omission"
    assert result["kind"] == "reading" and view["material"]
    if "options" in view:
        selected = {o["id"]: o["value"] for o in view["options"]}[
            selection["option_id"]
        ]
    else:
        selected = selection["observed"]
    assert digest(selected) == digest(result["observed"])
    return "correct" if digest(selected) == digest(gold) else "wrong"


def summary(group, arm, rows):
    delivered = [r for r in rows if r["state"] == "succeeded"]
    status = Counter(r["status"] for r in rows)
    missing = sum(r.get("falseMissing", False) for r in rows)
    usage = [r["usage"] for r in rows]
    tokens = sum(u["totalTokens"] for u in usage)
    failures = sum(u["toolFailures"] for u in usage)
    repeated = sum(
        max(0, v - 1)
        for r in rows
        if "trace" in r
        for v in r["trace"]["tools"].values()
    )
    calls = sum(u["modelCalls"] for u in usage)
    price = sum(Decimal(r["cost"]["amount"] or 0) for r in rows)
    print(
        group,
        arm,
        dict(status),
        f"false_missing={missing}",
        f"tokens={tokens}",
        f"model_calls={calls}",
        f"tool_failures={failures}",
        f"repeats={repeated}",
        f"price_usd={price}",
        "delivered_median_ms",
        median(r["ms"] for r in delivered),
    )


def verify(path):
    doc = json.loads(path.read_text())
    plan = doc["plan"]
    review = "reviewer" in plan
    gold = plan["reviewer" if review else "observer"]
    for case, inputs in doc["inputs"].items():
        for key, obj in inputs.items():
            assert digest(obj) == doc["bindings"][case][key]["sha256"]
    pilot = {"candidate": "right@1", "cite": "q2"} if review else False
    for row in doc["calibration"]:
        assert (
            grade(row, doc["pilotInputs"], pilot, review, plan["model"])
            == row["status"]
        )
    seen = set()
    assert len({exp["board"]["seriesId"] for exp in doc["experiments"].values()}) == 1
    for name, exp in doc["experiments"].items():
        board = exp["board"]
        assert [board["a"], board["b"]] == plan["comparisons"][name]
        assert all(p["status"] == "equal" for p in exp["pins"] if p["requiredEqual"])
        rows = exp["runs"]
        pairs = {(k, n): {} for k in gold for n in range(1, plan["repetitions"] + 1)}
        assert len(rows) == 2 * len(pairs) == exp["cost"]["executions"]
        for row in rows:
            key, arm = row["case"], row["arm"]
            assert row["workflow"] == board[arm] and row["run"] not in seen
            seen.add(row["run"])
            status = grade(row, doc["inputs"][key], gold[key], review, plan["model"])
            assert status == row["status"]
            assert row["correct"] == (status in ("correct", "abstain"))
            pairs[key, row["sample"]][arm] = row
        assert (
            sum(r["cost"]["amount"] is not None for r in rows) == exp["cost"]["priced"]
        )
        assert sum(Decimal(r["cost"]["amount"] or 0) for r in rows) == Decimal(
            exp["cost"]["amount"]
        )
        for arm in "ab":
            samples = [r for r in rows if r["arm"] == arm]
            passed = sum(r["assessment"] == "pass" for r in samples)
            assert passed == exp["native"]["counts"][arm]["endToEndPassed"]
            assert passed == board["total"][arm]["passed"]
            summary(name, arm, samples)
            if name == "repeat":
                other = [r for r in samples if (r["case"], r["sample"]) != ("rate", 2)]
                print(
                    "Excluding rate 2",
                    arm,
                    sum(r["usage"]["totalTokens"] for r in other),
                    "tokens",
                    sum(Decimal(r["cost"]["amount"]) for r in other),
                    "USD",
                )
        changes = Counter()
        for pair in pairs.values():
            a, b = pair["a"], pair["b"]
            assert a["pair"] == b["pair"]
            if "undelivered" in (a["status"], b["status"]):
                changes["gap"] += 1
            else:
                result = (
                    "tie"
                    if a["correct"] == b["correct"]
                    else "win"
                    if b["correct"]
                    else "loss"
                )
                changes[result] += 1
        print("B relative to A", dict(changes), exp["native"]["conclusion"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions to verify the evidence")
    verify(Path(__file__).with_name("observe.json"))
    verify(Path(__file__).with_name("review.json"))
