"""Read-only comparison of two L06–L16 ledger paths. No model or network access."""

import argparse
import hashlib
import json
from pathlib import Path

SIZE = 8
BUDGET = 16_384
OUTCOMES = ("correct", "wrong", "absent")
TOTALS = (*OUTCOMES, "solved", "sent", "calls", "tokens")
STATES = ("budget", "schema", "length", "format")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_panel(path):
    panel = json.loads(path.read_bytes())
    encoded = json.dumps(panel, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    digest = "sha256:" + hashlib.sha256(encoded.encode()).hexdigest()
    reference = path.with_name("measured.json")
    verified = reference.is_file()
    if verified:
        require(json.loads(reference.read_bytes())["ledger"] == digest, "ledger digest mismatch")
    require(isinstance(panel, list) and len(panel) == SIZE, "expected eight pairs")
    ids, left, right = set(), set(), set()
    for case in panel:
        pair = case["id"]
        require(isinstance(pair, str) and pair and pair not in ids, "invalid or repeated pair")
        ids.add(pair)
        require(case["selected"] is True, f"{pair}: unsupported selection outcome")
        a, b = case["topics"]
        require(
            all(isinstance(t, str) and t.strip() for t in (a, b)) and a != b,
            f"{pair}: invalid topics",
        )
        left.add(a)
        right.add(b)
        require(
            isinstance(case["steps"], list) and len(case["steps"]) == SIZE,
            f"{pair}: expected eight questions",
        )
    require(left == right and len(left) == SIZE, "each source must appear once in each role")
    return panel, digest, verified


def check_path(case, arm):
    paid = 0
    for i, step in enumerate(case["steps"]):
        where = f"{case['id']}/{i + 1}/{arm}"
        require(arm in step, f"{where}: missing arm")
        item = step[arm]
        score, states, calls = item["score"], item["states"], item["calls"]
        require(all(type(n) is int and n >= 0 for n in score.values()), f"{where}: counts")
        require(
            isinstance(calls, list) and all(isinstance(c, str) and c for c in calls),
            f"{where}: invalid reading calls",
        )
        require(
            isinstance(states, list)
            and 1 <= len(states) <= 2
            and all(s in (*STATES, "ok") for s in states)
            and all(states.count(s) == score[s] for s in STATES)
            and len(states) == len(calls) + score["budget"],
            f"{where}: states",
        )
        # A selection call is charged once on question one, outside reading calls.
        require(
            score["calls"] == len(calls) + int(i == 0) and score["sent"] == int(bool(calls)),
            f"{where}: admission",
        )
        require(score["n"] == 1 and score["solved"] in (0, 1), f"{where}: task counts")
        for role in "AB":
            require(sum(score.get(role + k, 0) for k in OUTCOMES) == 1, f"{where}: {role}")
        for k in OUTCOMES:
            require(
                score.get(k, 0) == sum(score.get(role + k, 0) for role in "AB"),
                f"{where}: inconsistent {k}",
            )
        require(not score["solved"] or score.get("correct") == 2, f"{where}: solved")
        require(score["sent"] or score.get("absent") == 2, f"{where}: unsent answer")
        require(
            score["tokens"] == score["inputs"] + score["outputs"]
            and bool(score["tokens"]) == bool(score["calls"]),
            f"{where}: tokens",
        )
        paid += score["tokens"]
        require(type(item["paid"]) is int and paid == item["paid"] <= BUDGET, f"{where}: paid")


def metrics(rows):
    out = {k: sum(row.get(k, 0) for row in rows) for k in TOTALS}
    t, w, m = (out[k] for k in OUTCOMES)
    n = t + w + m
    out.update(
        assigned=n,
        recall=t / n,
        precision=t / (t + w) if t + w else None,
        passed=100 * t > 80 * n and 100 * t > 93 * (t + w),
    )
    return out


def summarize(panel, arm, prefix):
    def excluding(topic):
        return metrics(
            [
                step[arm]["score"]
                for case in panel
                if topic not in case["topics"]
                for step in case["steps"][:prefix]
            ]
        )

    result = excluding(None)
    result["arm"] = arm
    result["leave_one_out_passes"] = sum(excluding(c["topics"][0])["passed"] for c in panel)
    return result


def compare(path, baseline, candidate, prefix):
    require(baseline != candidate, "choose two different arms")
    require(1 <= prefix <= SIZE, "prefix must be 1..8")
    panel, digest, verified = load_panel(path)
    groups = {
        key: {"questions": 0, "delta_correct": 0}
        for key in ("common", "candidate_only", "baseline_only", "neither")
    }
    gains = losses = 0
    for case in panel:
        for arm in (baseline, candidate):
            check_path(case, arm)
        for step in case["steps"][:prefix]:
            b, c = step[baseline]["score"], step[candidate]["score"]
            key = ("neither", "candidate_only", "baseline_only", "common")[
                2 * b["sent"] + c["sent"]
            ]
            groups[key]["questions"] += 1
            groups[key]["delta_correct"] += c.get("correct", 0) - b.get("correct", 0)
            gains += c["solved"] > b["solved"]
            losses += c["solved"] < b["solved"]
    base, test = (summarize(panel, arm, prefix) for arm in (baseline, candidate))
    delta = {k: test[k] - base[k] for k in TOTALS}
    require(
        sum(g["delta_correct"] for g in groups.values()) == delta["correct"]
        and gains - losses == delta["solved"],
        "paired totals mismatch",
    )
    return {
        "ledger": digest,
        "digest_checked": verified,
        "prefix": prefix,
        "budget_per_pair": BUDGET,
        "baseline": base,
        "candidate": test,
        "delta": delta,
        "paired": groups,
        "solved_gained": gains,
        "solved_lost": losses,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--prefix", type=int, choices=range(1, SIZE + 1), default=SIZE)
    args = parser.parse_args()
    try:
        result = compare(args.ledger, args.baseline, args.candidate, args.prefix)
    except (OSError, KeyError, ValueError, TypeError, AttributeError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
