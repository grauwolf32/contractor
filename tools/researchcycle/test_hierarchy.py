"""Regression tests for the G25 evaluator."""

import unittest

from hierarchy import POINTS, eligible, normalize, project, select, vector


class TestHierarchy(unittest.TestCase):
    def test_domain_and_orientation(self):
        self.assertEqual(len(set(POINTS)), 16)
        for k, point in enumerate(POINTS):
            self.assertEqual(point, f"{k:04b}")
            a, b, c, d = map(int, point)
            self.assertEqual(
                int(vector("not (a == b) or (c and d)")[k]), int((a != b) or (c and d))
            )
            self.assertEqual(
                int(vector("a != (b or not c)")[k]), int(a != (b or not c))
            )

    def test_reject_grammar(self):
        bad = [
            None,
            1,
            True,
            "",
            " ",
            "a == b == c",
            "a[0]",
            "a or exec('x')",
            "a #ok",
            "a + b",
            "a == 0",
            "x",
            "a and b.c",
            "a" + " " * 160,
            "(а)",
            "a or (",
        ]
        self.assertEqual(normalize(bad), [None] * len(bad))
        self.assertFalse(eligible(None, []))

    def test_duplicates_and_loss(self):
        xs = normalize(["a", "not not a", "a and b", "d", "other"])
        p = project(xs, [[1, 0]])
        self.assertEqual(
            (p["valid"], p["different"], p["consistent"], p["classes"], p["distance"]),
            (4, 3, 3, 2, 4.0),
        )
        self.assertEqual(project(xs, [[1, 0], [8, 0]])["pool"], [vector("a and b")])
        self.assertIsNone(project([], [])["distance"])

    def test_query_order_and_unseen(self):
        pool = normalize(["a", "b"])
        target = vector("b")
        winner, hist = select(pool, [0, 8, 4, 15], target)
        self.assertEqual(winner, target)
        self.assertEqual(hist, [[8, 0], [0, 0], [4, 1], [15, 1]])
        other = target[:7] + str(1 - int(target[7])) + target[8:]
        self.assertEqual(select(pool, [0, 8, 4, 15], other), (winner, hist))

    def test_no_forced_decision(self):
        pool = normalize(["a", "b"])
        self.assertEqual(select(pool, [15], vector("b")), (None, [[15, 1]]))
        self.assertEqual(select(pool, [0, 15], vector("not b")), (None, [[0, 1]]))
        self.assertEqual(select([], [1], vector("d")), (None, []))
        self.assertEqual(select(pool[:1], [8, 4], vector("a and b")), (None, [[8, 0]]))
