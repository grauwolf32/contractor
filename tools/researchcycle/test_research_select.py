"""Parity on the same visible proposals, without future observations."""

import json
import unittest
from pathlib import Path

from field_replay import compare
from policy import Fact, Question, State, decide
from propose import build
from strategies import STRATEGIES, Turn, select_action


class ResearchSelectionTest(unittest.TestCase):
    def test_worker_submission(self):
        doc = build(["short-long-empty", "ATT:001", "ETL:102"])
        self.assertEqual(doc["observations"], [])
        self.assertEqual(doc["checks"][1], {"id": "ETL", "predictions": [1, 0, 2]})
        for bad in [
            [],
            ["a-a-c", "ATT:001", "ETL:102"],
            ["a-b-c", "ATT:001", "ATT:102"],
            ["a-b-c", "ATT:001", "BAD:000"],
            ["a-b-c", "ATT:000", "ETL:111"],
        ]:
            with self.assertRaises(ValueError):
                build(bad)

    def test_order_effect_and_blind_replay(self):
        forecast = build(
            ["extra_join-tail_drop-head_drop", "ALN:201", "ETL:210", "ILL:311"]
        )
        calls = []

        def old(op, left, right):
            calls.append("old")
            return "\n" * {"A": 1, "E": 2, "I": 3}[op]

        def fixed(op, left, right):
            calls.append("fixed")
            return "\n" * {"A": 1, "E": 1, "I": 3}[op]

        result = compare(forecast, old, fixed)
        self.assertEqual(calls[:72], ["old"] * (4 * 6 * 3))
        self.assertEqual(calls.count("fixed"), 3)
        for policy, expected in {
            "adaptive": [1, 1, 1, 2, 2, 2],
            "discrimination": [1, 1, 1, 2, 2, 2],
            "falsification": [2, 2, 2, 3, 3, 3],
            "explore_verify": [1, 1, 2, 2, 3, 3],
        }.items():
            positions = result["policies"][policy]["firstDifferenceByPermutation"]
            self.assertEqual(sorted(positions), expected)

    def test_server_turn(self):
        path = (
            Path(__file__).resolve().parents[2] / "api/testdata/research-selection.json"
        )
        cases = json.loads(path.read_text())
        self.assertGreaterEqual(len(cases), 8)
        for case in cases:
            with self.subTest(case=case["name"]):
                doc = case["input"]
                names = tuple(doc["hypotheses"])
                facts = tuple(
                    Fact(row["id"], row["observed"], tuple(row["predictions"]))
                    for row in doc["observations"]
                )
                checks = tuple(
                    Question(row["id"], row["id"], tuple(row["predictions"]))
                    for row in doc["checks"]
                )
                rank = decide(State(names, facts, checks, 0, False)).rank
                self.assertEqual([list(pair) for pair in rank], case["rank"])
                turn = Turn(names, facts, checks, rank, (), 1)
                self.assertEqual(set(case["expected"]), set(STRATEGIES) - {"naive"})
                for strategy, expected in case["expected"].items():
                    self.assertEqual(
                        select_action(strategy, turn, None), tuple(expected)
                    )
