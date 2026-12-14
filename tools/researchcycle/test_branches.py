"""Transparent controls for early commitment and semantic duplicates."""

import unittest
from itertools import product

from branches import LIBRARY, agreements, route, seed
from conditional import assess
from hierarchy import vector
from reservoir import layers, play, winner


class TestBranches(unittest.TestCase):
    def test_seed_uses_only_five_known_facts_and_has_fixed_ties(self):
        self.assertEqual(len({v for _, v in LIBRARY}), 68)
        self.assertEqual(seed(dict.fromkeys(range(5), 0)), ("a", vector("a")))
        with self.assertRaises(ValueError):
            seed({0: 1})
        self.assertEqual([route(i) for i in range(3)], ["blind", "repair", "blind"])
        with self.assertRaises(ValueError):
            route(9)

    def test_missing_and_incompatible_candidates_preserve_the_old_rule(self):
        facts = dict.fromkeys(range(8), 0)
        anchor = vector("a")
        menu = [8, 9, 10, 11, 12, 13]
        self.assertEqual(agreements([None, vector("not a"), anchor], facts), [anchor])
        for extra in ([], [None], [vector("not a")], [vector("a or a")]):
            a = assess([anchor] + extra, facts, menu, lambda _: 1, expanded=False)
            self.assertEqual(a["winner"], anchor)
        b = assess(
            [anchor, vector("a and not b")], facts, menu, lambda _: 1, expanded=False
        )
        self.assertIsNone(b["winner"])
        self.assertEqual(len(b["remaining"]), 2)

    def test_empty_and_outside_catalog(self):
        self.assertIsNone(winner([], {}))
        self.assertIsNone(winner([2, 4], {2: 1, 4: 1}))
        self.assertEqual(winner([2, 4], {2: 1, 4: 2}), 2)
        self.assertIsNone(winner([2, 4], {2: 1, 4: 2}, strict=True))
        space = layers(4, 4)
        self.assertEqual(list(map(len, space)), [0, 8, 60, 456, 2474])
        self.assertEqual(len(set().union(*space)), sum(map(len, space)))
        self.assertNotIn(0, set().union(*space))
        self.assertNotIn(65535, set().union(*space))
        with self.assertRaises(ValueError):
            layers(6, 4)

    def test_refill_can_recover_a_rule_outside_the_initial_three(self):
        c = {1: 1, 3: 2, 5: 2, 7: 2, 6: 3}
        steps = []

        def observe(q):
            self.assertEqual(steps[-1][0], q)
            return (6 >> q) & 1

        def run(kind):
            return play(
                list(c),
                1,
                c,
                [0, 1],
                2,
                observe,
                kind=kind,
                query="fixed",
                record=lambda q, p: steps.append((q, p)),
            )

        self.assertEqual(run("simple")[1], ())
        initial, end, qs, _ = run("refill")
        self.assertNotIn(6, initial)
        self.assertEqual(qs, (0, 1))
        self.assertEqual(end, (6,))
        self.assertIn(6, steps[-1][1])

    def test_fixed_questions_match_full_reserve_for_simplest_unique(self):
        c = {v: 1 + v // 5 for v in range(1, 15)}
        for labels in product(range(2), repeat=3):
            results = []
            for kind in ("refill", "all"):
                _, end, _, _ = play(
                    list(c),
                    10,
                    c,
                    [0, 1, 2],
                    3,
                    labels.__getitem__,
                    kind=kind,
                    query="fixed",
                )
                results.append(winner(end, c))
            self.assertEqual(results[0], results[1])

    def test_a_challenge_does_not_invent_an_answer(self):
        with self.assertRaises(ValueError):
            play([1], 1, {1: 1}, [2], 1, lambda _: None, kind="local", query="split")
        with self.assertRaises(ValueError):
            play([], 0, {}, [1, 1], 2, lambda _: 1, kind="all", query="weighted")
