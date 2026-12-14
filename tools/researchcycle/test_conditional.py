"""Neutral policy fixtures with withheld answers."""

import unittest

from conditional import assess, decide, state
from hierarchy import vector


class TestConditional(unittest.TestCase):
    def setUp(self):
        self.target = vector("a")
        self.facts = {j: 0 for j in range(8)}
        self.menu = [8, 9, 10, 11, 12, 13]

    def test_move_before_observation(self):
        history = []

        def record(step, decision):
            self.assertEqual(step, len(history))
            history.append(decision["q"])

        def answer(q):
            self.assertEqual(history[-1], q)
            return 1

        alt = vector("a and not b")
        a = assess(
            [self.target, alt],
            self.facts,
            self.menu,
            answer,
            expanded=True,
            record=record,
        )
        self.assertEqual(history[0], 12)
        self.assertEqual(len(history), 4)
        self.assertEqual(a["winner"], self.target)
        self.assertEqual(a["steps"][0]["reason"], "split")
        b = assess(
            [self.target, alt], self.facts, self.menu, lambda _: 1, expanded=False
        )
        self.assertIsNone(b["winner"])
        self.assertEqual(state(b["remaining"]), "tie")

    def test_contradiction_can_end_search(self):
        a = assess([self.target], self.facts, self.menu, lambda _: 0, expanded=True)
        self.assertEqual(a["remaining"], [])
        self.assertEqual(len(a["steps"]), 1)
        self.assertEqual(a["steps"][0]["reason"], "challenge")
        self.assertEqual(state(a["pool"]), "single")
        self.assertEqual(state(a["remaining"]), "empty")

    def test_challenge_seeks_new_region(self):
        self.assertEqual(
            decide([self.target], {8: 1}, [9, 15], 2, expanded=True), (15, "challenge")
        )
        self.assertEqual(
            decide([self.target], {8: 1}, [9, 15], 2, expanded=False), (9, "ordered")
        )
        self.assertEqual(
            decide([self.target], {8: 1}, [9, 15], 0, expanded=True), (None, "stop")
        )

    def test_no_truth_or_question_leakage(self):
        def never(_):
            self.fail("no question available")

        a = assess([vector("not a"), None], self.facts, self.menu, never, expanded=True)
        self.assertEqual(a["steps"], [])
        calls = []
        b = assess(
            [self.target, self.target],
            self.facts,
            self.menu,
            lambda q: calls.append(q) or 1,
            expanded=True,
        )
        self.assertTrue(set(calls) <= set(self.menu))
        self.assertEqual(len(set(calls)), 4)
        self.assertEqual(b["winner"], self.target)

    def test_reject_bad_inputs_and_answers(self):
        for menu in [[8] * 6, [0, 9, 10, 11, 12, 13], [8, 9, 10, 11, 12, 19]]:
            with self.assertRaises(ValueError):
                assess([self.target], self.facts, menu, lambda _: 1, expanded=True)
        with self.assertRaises(ValueError):
            assess([self.target], self.facts, self.menu, lambda _: None, expanded=True)
