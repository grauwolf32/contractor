import unittest
from dataclasses import replace

from branch_budget import (
    Record,
    branches,
    conflict,
    evaluate,
    forecast,
    initial,
    play,
    priors,
    project,
    split,
)
from linked_tree import Pool, fits, replay, summary, table, truth, worlds


class BranchBudgetTest(unittest.TestCase):
    def test_equal_forks_and_limited_evidence(self):
        shifts = 0
        for n in range(64):
            p = project(n, "fit", 0.55, 0.12)
            all_moves = play(p, tuple(range(8)), 7)
            for ids in branches(p.shuffled).values():
                moves = play(p, ids, 7)
                for cost in [1, 2]:
                    for budget in [5, 7]:
                        history = moves[budget][2]
                        other = all_moves[budget - cost][2]
                        self.assertEqual(len(history), len(other) + cost)
                        self.assertEqual(history[:2], other[:2])
                        shifts += moves[budget][0] != all_moves[budget - cost][0]
        self.assertGreater(shifts, 0)

    def test_invisible_truth_and_closed_columns(self):
        w = project(3, "main", 0.9, 0.02)
        ids = (0, 1, 2, 3)
        visible = play(w, ids, 7)
        switched = tuple(Record(r.origin, r.vector[:4] + (0,) * 4) for r in w.rows)
        self.assertEqual(visible, play(replace(w, target=-1, rows=switched), ids, 7))
        q = visible[3][2][-1][0]
        altered = tuple(int(not v) if j == q else v for j, v in enumerate(w.readings))
        self.assertEqual(q, play(replace(w, readings=altered), ids, 3)[3][2][-1][0])

    def test_no_extra_vote_for_copies(self):
        rows = [Record(1, (0, 1)), Record(1, (0, 1)), Record(2, (0, 0))]
        self.assertEqual(split(rows, {1}, (1, 1)), 2)
        self.assertIsNone(split(rows, {1, 2}, (1, 1)))
        for n in range(16):
            p = project(n, "copies", 0.55, 0.12)
            q = project(n, "transfer", 0.55, 0.12)
            self.assertEqual(p.target, q.target)
            self.assertEqual(p.readings[:10], q.readings[:10])
            self.assertEqual(p.rows[:2], p.rows[-2:])
            history = play(p, (0, 1, 4, 5), 7)[7][2]
            self.assertEqual(len({p.rows[j].origin for j, _ in history}), 7)

    def test_ties_and_absent_truth(self):
        self.assertIsNone(forecast([0, 1], [1, 1], 0, 0)[0])
        self.assertEqual(evaluate((0, 0.75, ()), -1, 0.75), -1)
        self.assertEqual(evaluate((0, 0.74, ()), 0, 0.75), 0)
        self.assertEqual(evaluate((None, 0.9, ()), -1, 0.5), 0)
        self.assertEqual(evaluate((3, 0.9, ()), 3, 0.75), 1)
        self.assertAlmostEqual(sum(priors(0.9)), 0.9)
        a, b, out = initial([0, 1], 0.9, 0.12, [0, 0])
        self.assertGreater(b, 0)
        self.assertGreater(out, 0)
        self.assertEqual(a[0], a[1])
        self.assertTrue(conflict([0, 1, 2, 3], (1, 0)))
        self.assertFalse(conflict([0, 1, 4, 5], (1, 0)))


class LinkedTreeTest(unittest.TestCase):
    def setUp(self):
        self.points = [(x, m) for x in range(9, 12) for m in [0, 1]]
        self.d = {
            "points": self.points,
            "k": 10,
            "examples": [(9, 0, 0), (11, 1, 1)],
            "questions": [(10, 0), (10, 1), (9, 1), (11, 0)],
        }

    def test_duplicate_and_unknown_are_not_votes(self):
        p = Pool(
            self.d, {"a": "amount > 10", "b": "amount >= 11", "c": None, "d": "no"}
        )
        self.assertEqual(list(p), ["a"])
        self.assertEqual(p["a"], (0, 0, 0, 0, 1, 1))
        self.assertTrue(replay(p, p["a"], "split", 0)["abstain"])
        self.assertTrue(replay(p, p["a"], "split", 1)["hit"])
        self.assertTrue(replay(Pool(self.d, {}), p["a"], "split", 2)["abstain"])

    def test_all_known_truths_and_single_observation(self):
        targets = [truth(self.points, 10, r) for r in worlds(10)]
        self.assertEqual(len(set(targets)), 5)
        for t in targets:
            self.assertTrue(fits(self.points, self.d["examples"], t))
        p = Pool(self.d, {"a": "amount >= 10", "b": "member", "c": "and >= 10"})
        self.assertEqual(
            set(table(self.points, p, self.d["questions"])),
            {"schema", "hypotheses", "observations", "checks"},
        )
        rows = [replay(p, t, "split", 2) for t in targets]
        for r, t in zip(rows, targets, strict=True):
            self.assertLessEqual(len(r["log"]), 2)
            self.assertTrue(
                all(obs["observed"] == t[int(obs["id"][1:])] for obs in r["log"])
            )
        self.assertEqual(summary(rows)["covered"], 3)
        self.assertEqual(summary(rows)["hit"], 3)
        self.assertFalse(summary(rows)["passes"])
        with self.assertRaises(ValueError):
            table(self.points, dict(enumerate(targets)), self.d["questions"])


class DeferredSplitTest(unittest.TestCase):
    def test_defer_until_the_other_rules_have_been_excluded(self):
        from deferred_split import design, execute

        pts = [(x, m) for x in range(9, 12) for m in (0, 1)]
        rules = {r: truth(pts, 10, r) for r in worlds(10)}
        pending = worlds(10)[3:]
        self.assertEqual(design(rules, pending, [4, 1, 2, 3], 3)[0], 3)
        count, cost, tree = design(rules, pending, [4, 1, 2, 3], 4)
        self.assertEqual((count, cost), (5, 14))
        for name, vector in rules.items():
            label, history = execute(tree, vector)
            self.assertEqual(label, name)
            self.assertEqual("expand" in history, name in pending)
            self.assertLessEqual(len(history), 4)
        with self.assertRaises(ValueError):
            design(rules, [], [4, 1, 2, 3], 3)

    def test_unresolved_threshold_does_not_vote(self):
        from deferred_split import design, execute

        rules = {"a": (1,), "b": (0,)}
        one = design(rules, ["a", "b"], [0], 1)
        self.assertEqual(execute(one[2], (1,)), (None, []))
        both = design(rules, ["a", "b"], [0], 2)
        self.assertEqual(both[0], 2)
        self.assertEqual(execute(both[2], (1,)), ("a", ["expand", (0, 1)]))
