"""Cross-check the pinned Go Audit fixtures with a Python simulation caller."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from strategy_replay import MAX_LINE, StrategyReplay, canonical, digest, request

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "internal/auditstrategy/testdata/table.json"
HEADER = {"hasNew": True, "remainingTasks": 2, "remainingRuns": 2}


def row(i):
    name = f"table-{i:02d}"
    return {
        "taskID": name,
        "ordinal": i,
        "result": {
            "scope_kind": "audit",
            "scope_id": "review",
            "ref": {"namespace": "sheet", "name": name, "revision": "opaque"},
            "digest": digest(b"equal"),
            "media_type": "text/plain",
            "size_bytes": 5,
        },
    }


def snapshot(start=0, results=True):
    return {
        "select": {
            "header": dict(HEADER),
            "wantsResults": results,
            "previous": [row(i) for i in range(1, start + 1)],
            "new": [row(i) for i in range(start + 1, min(33, start + 32) + 1)],
            "occupied": {"materials": [row(0)["result"]], "documents": []},
        }
    }


class StrategyReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.binary = Path(temp.name) / "strategyreplay"
        subprocess.run(
            ["go", "build", "-o", cls.binary, "./tools/strategyreplay"],
            cwd=ROOT,
            check=True,
            timeout=180,
        )

    def test_full_decisions_across_order_and_restart(self):
        cases = json.loads(TABLE.read_text())
        self.assertEqual(
            [x["name"] for x in cases], ["first", "recent", "without-results"]
        )
        for order in [cases, cases[::-1]]:
            with StrategyReplay(self.binary) as replay:
                for case in order:
                    view = snapshot(case["start"], case["wantsResults"])
                    self.assertEqual(
                        digest(canonical(request(view))), case["requestDigest"]
                    )
                    decision = replay.decide(view)
                    self.assertEqual(
                        digest(canonical(decision)), case["decisionDigest"]
                    )
                    self.assertEqual(decision["through"], case["last"])
                    self.assertEqual(
                        decision["ids"],
                        [
                            row(i)["taskID"]
                            for i in range(case["first"], case["last"] + 1)
                        ],
                    )

    def test_simulated_acceptance_and_idle(self):
        # The world keeps the cursor. Replay does not advance it, even when
        # the answer was delivered and only acceptance is still uncertain.
        with StrategyReplay(self.binary) as replay:
            through = 0
            for accepted in [31, 33]:
                self.assertEqual(replay.decide({"gate": HEADER}), {"kind": "prepare"})
                result = replay.decide(snapshot(through))
                self.assertEqual(result, replay.decide(snapshot(through)))
                self.assertEqual(result["through"], accepted)
                through = result["through"]
            empty = {"hasNew": False, "remainingTasks": 0, "remainingRuns": 0}
            self.assertEqual(
                replay.decide({"gate": empty}),
                {"kind": "stop", "reason": "no-new-work"},
            )
            self.assertEqual(
                replay.decide({"gate": dict(empty, hasNew=True)}),
                {"kind": "stop", "reason": "task-budget-exhausted"},
            )

    def test_gap_shared_result_and_distinct_source(self):
        view = snapshot()
        s = view["select"]
        gap = {"ordinal": 4, "taskID": "gap", "gapCode": "нет данных"}
        s["new"] = [row(1), dict(row(2), result=row(1)["result"]), row(3), gap]
        with StrategyReplay(self.binary) as replay:
            self.assertEqual(
                replay.decide(view),
                {
                    "kind": "continue",
                    "ids": ["table-01", "table-02", "table-03", "gap"],
                    "results": [row(1)["result"], row(3)["result"]],
                    "through": 4,
                },
            )
            s["occupied"]["documents"] = [
                dict(
                    row(0)["result"], size_bytes=1 << 20, media_type="application/json"
                )
            ]
            self.assertEqual(
                replay.decide(view),
                {"kind": "stop", "reason": "material-budget-exhausted"},
            )

    def test_reject_inconsistent_or_unbounded_input(self):
        inconsistent = snapshot()
        inconsistent["select"]["header"]["hasNew"] = False
        for bad in [
            {},
            inconsistent,
            {"gate": HEADER, "world": 3},
            {"gate": "x" * MAX_LINE},
        ]:
            with StrategyReplay(self.binary) as replay:
                child = replay._process
                with self.assertRaises(ValueError):
                    replay.decide(bad)
                self.assertIsNotNone(child.poll())

    def test_full_windows_fit_the_transport(self):
        view = snapshot()
        s = view["select"]
        s["previous"] = [row(i) for i in range(1, 33)]
        s["new"] = [dict(row(i), gapCode="partial") for i in range(33, 65)]
        s["occupied"]["materials"] = [r["result"] for r in s["new"]]
        s["occupied"]["documents"] = [
            dict(row(i)["result"], media_type="application/json") for i in range(65, 97)
        ]
        with StrategyReplay(self.binary) as replay:
            self.assertEqual(replay.decide(view)["through"], 64)
        s["new"].append(row(65))
        with StrategyReplay(self.binary) as replay, self.assertRaises(ValueError):
            replay.decide(view)

    def test_corrupt_prefix_or_material_order_is_not_applied(self):
        sent = snapshot()
        for ids, results in [
            ([1, 3], [1, 3]),
            ([1, 2, 3], [2, 1, 3]),
        ]:
            response = canonical(
                {
                    "requestDigest": digest(canonical(request(sent))),
                    "decision": {
                        "kind": "continue",
                        "ids": [row(i)["taskID"] for i in ids],
                        "through": 3,
                        "results": [row(i)["result"] for i in results],
                    },
                }
            )
            with (
                StrategyReplay(self.binary) as replay,
                patch.object(replay, "_exchange", return_value=response),
                self.assertRaises(ValueError),
            ):
                replay.decide(sent)

    def test_no_fallback_on_transport_failure(self):
        with StrategyReplay(self.binary) as replay:
            child = replay._process
            child.kill()
            child.wait()
            with self.assertRaises((BrokenPipeError, RuntimeError)):
                replay.decide({"gate": HEADER})
        with StrategyReplay(self.binary) as replay:
            child = replay._process
            with (
                patch("strategy_replay.time.monotonic", side_effect=[0, 20]),
                self.assertRaises(TimeoutError),
            ):
                replay.decide({"gate": HEADER})
            self.assertIsNotNone(child.poll())

    def test_foreign_and_malformed_replies_end_series(self):
        sent = {"gate": HEADER}
        valid_digest = digest(canonical(request(sent)))
        for response in [
            b'{"decision":{},"decision":{}}',
            canonical(
                {"requestDigest": digest(b"other"), "decision": {"kind": "prepare"}}
            ),
            canonical(
                {"requestDigest": valid_digest, "decision": {"kind": "continue"}}
            ),
            canonical(
                {
                    "requestDigest": valid_digest,
                    "decision": {"kind": "stop", "reason": "unknown"},
                }
            ),
        ]:
            with StrategyReplay(self.binary) as replay:
                child = replay._process
                with (
                    patch.object(replay, "_exchange", return_value=response),
                    self.assertRaises(ValueError),
                ):
                    replay.decide(sent)
                self.assertIsNotNone(child.poll())


if __name__ == "__main__":
    unittest.main()
