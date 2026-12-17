"""Run portable hand cases, verify a private journal or drive the real synthetic test."""

import argparse
import copy
import json
import sys
import tempfile
from pathlib import Path

from jump.control import Hand, files, fixtures, run_process, sample, scripted
from jump.cycle import Cycle, check_actions, packet
from jump.recount import recount
from jump.runner import accept, decode, encode, sha, validate_matrix
from jump.score import compare, select, validate_probabilities
from kit.contract import require


def rejects(fn, *args):
    try:
        fn(*args)
    except (ValueError, RuntimeError, FileExistsError):
        return
    raise ValueError("invalid input accepted")


def budget_and_failure_cases(base, panel):
    def six(role, key, data):
        if role == "author" and key in ("V4", "V5", "V6"):
            answer = packet(files("V4"))
        elif role == "analyst":
            latest = int(key[-1])
            proposal = fixtures()["positive"]["actions"][0]
            actions = [
                dict(proposal, candidate=v, row=f"B{latest}-{v}-1")
                for v in ("V1", "V2")
            ]
            answer = encode({"actions": actions})
        else:
            return scripted(role, key, data)
        return {
            "runId": "fixture-" + key,
            "state": "succeeded",
            "inputDigest": sha(data),
            "outputDigest": sha(answer),
            "output": {"revision": "test-" + key},
        }, answer

    root = base / "max"
    result = Cycle(panel, Hand(), six, root).run()
    require(
        result["versions"] == 6
        and result["runs"] == 9
        and result["chosen"] == "V3"
        and result == recount(root),
        "last attempt lost",
    )
    scores = decode((root / "observed-3.json").read_bytes())["scores"]
    require(scores["V6"]["duplicateOf"] == "V3", "duplicate counted as independent")

    class Inconsistent(Hand):
        def estimate(self, packet):
            p = super().estimate(packet)
            if (drift / "selected.json").exists():
                p["full"][0] = 0.2
            return p

    drift = base / "replay-mismatch"
    rejects(Cycle(panel, Inconsistent(), scripted, drift).run)
    require(
        (drift / "failed.json").exists() and not (drift / "pool-4.json").exists(),
        "replay release",
    )

    bad = files("V1")
    bad["proposal.json"] = '{"components":[]}'
    rejects(accept, packet(bad))
    rejects(accept, packet({**files("V1"), "answers.json": "{}"}))
    failed = base / "invalid-source"

    def invalid(role, key, data):
        answer = packet(bad)
        return {
            "runId": "broken",
            "state": "succeeded",
            "inputDigest": sha(data),
            "outputDigest": sha(answer),
            "output": {"revision": "broken"},
        }, answer

    rejects(Cycle(panel, Hand(), invalid, failed).run)
    require(
        (failed / "V1.bin").exists() and not (failed / "forecast-1.json").exists(),
        "rejected code",
    )

    loss = copy.deepcopy(panel)
    for i in loss.dates(4):
        for bar in loss.bars[loss.days[i + 1]].values():
            bar["close"] = 100 if bar["close"] == 105 else 105
    observed = Cycle(loss, Hand(), scripted, base / "loss").run()
    require(
        observed["status"] == "not_supported"
        and observed["holdoutOpened"]
        and observed == recount(base / "loss"),
        "measured loss confused with abstention",
    )


def synthetic():
    panel = sample()
    i = panel.dates(1)[0]
    day = panel.days[i + 1]
    require(
        panel.outcome(i, "AA") == 1 and panel.outcome(i, "BB") == 0,
        "inclusive boundary",
    )
    changed = copy.deepcopy(panel)
    changed.bars[day]["AA"].update(close=104.999)
    require(
        changed.outcome(i, "AA") == 0
        and panel.window(i) == changed.window(i)
        and panel.visible(1) == changed.visible(1),
        "future change leaked",
    )
    split = copy.deepcopy(panel)
    split.splits[day, "BB"] = 10
    for d in split.days[i + 1 : i + 6]:
        split.bars[d]["BB"]["close"] = 10
    require(
        split.outcome(i, "BB") == 0
        and split.window(i + 1)["BB"][-2]["close"] == 10
        and split.window(i)["BB"][-1]["close"] == 100,
        "split scale",
    )
    del split.bars[day]["BB"]
    require(
        split.outcome(i, "BB") is None
        and "BB" in split.window(i)
        and "BB" not in split.window(i + 1),
        "gap",
    )

    def row(d, p, y):
        return {
            "day": d,
            "y": y,
            "p": {"frequency": 0.5, "single1": 0.5, "joint": p, "full": p},
        }

    hand = compare([row("a", 0, 1), row("b", 0, 0), row("b", 0, 0), row("b", 1, None)])
    require(hand["brier"]["full"] == 0.5 and hand["known"] == 3, "equal date weight")
    p = {"proposal": {"components": ["a", "b"], "joint": []}}
    q = {"proposal": {"components": ["a", "b"], "joint": ["c"]}}
    score = {"passes": True, "brier": {"full": 0.2}}
    require(
        select({"a": score, "b": score}, {"a": q, "b": p}) == "b"
        and select({"a": score, "b": score}, {"a": p, "b": p}) == "a",
        "tie break",
    )
    for bad in [{}, {"AA": [0, True]}, {"AA": [1, float("nan")]}, {"AA": [0, 1, 2]}]:
        rejects(validate_matrix, {"AA": []}, bad, 2)
    rejects(validate_probabilities, {"full": []}, 2, 1)
    rejects(decode, b'{"AA":[],"AA":[]}')
    rejects(check_actions, fixtures()["positive"], {"B1-V1-1": {"candidate": "V1"}}, 0)
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        budget_and_failure_cases(base, panel)
        for k, market, status in [
            ("fixture", panel, "stable"),
            ("counterexample", changed, "abstained"),
        ]:
            root = base / k
            cycle = Cycle(market, Hand(), scripted, root)
            r = cycle.run()
            require(
                r == recount(root) and r["status"] == status and not r["claim"],
                "wrong exit",
            )
            rejects(cycle.run)
        a, b = base / "fixture", base / "counterexample"
        require(
            (a / "forecast-1.json").read_bytes() == (b / "forecast-1.json").read_bytes()
            and (a / "decision-1.bin").read_bytes()
            != (b / "decision-1.bin").read_bytes(),
            "no evidence response",
        )
        for name, field, wrong in (
            ("locked", "candidate", "V1"),
            ("locked", "rules", "wrong"),
            ("locked", "model", "wrong"),
            ("locked", "receipt", {}),
            ("selected", "pool", ["V3"]),
            ("observation", "status", "abstained"),
            ("result", "halves", []),
        ):
            entry = a / (name + ".json")
            original = entry.read_bytes()
            entry.write_bytes(encode({**decode(original), field: wrong}))
            rejects(recount, a)
            entry.write_bytes(original)
        drift = a / "observed-3.json"
        doc = decode(drift.read_bytes())
        doc["rows"]["V3"][0]["p"]["full"] = 0.99
        drift.write_bytes(encode(doc))
        rejects(recount, a)

        def interrupted(*args):
            raise RuntimeError("interrupted publication")

        failed = base / "failed"
        rejects(Cycle(panel, Hand(), interrupted, failed).run)
        require(
            (failed / "failed.json").exists() and not (failed / "result.json").exists(),
            "fabricated result",
        )
    return {
        "handCases": "passed",
        "exits": ["stable with reviewer veto", "abstained", "interrupted"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--synthetic", action="store_true")
    modes.add_argument("--fixtures", action="store_true")
    modes.add_argument("--process", type=Path)
    modes.add_argument("--recount", type=Path)
    args = parser.parse_args()
    if args.process:
        options = decode(sys.stdin.buffer.read(8193))
        result = run_process(root=args.process, **options)
        require(result == recount(args.process / "synthetic"), "native recount")
    elif args.recount:
        result = recount(args.recount)
    elif args.fixtures:
        result = fixtures()
    else:
        result = synthetic()
    print(json.dumps(result, allow_nan=False))
