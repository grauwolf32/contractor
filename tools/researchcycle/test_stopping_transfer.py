import unittest

from panels import grid, world
from stopping_transfer import confirm, trajectory


class Qualification(unittest.TestCase):
    def test_examples(self):
        row = ("a", (0, 1, 1), 0)
        self.assertIsNone(confirm([row, row], 2))
        self.assertIsNone(confirm([row, ("b", (0, 1, 0), 0)], 2))
        self.assertEqual(confirm([row, ("b", (0, 1, 1), 0)], 2), 0)
        self.assertIsNone(confirm([row, ("b", (0, 1, 1), 1)], 2))
        with self.assertRaises(ValueError):
            confirm([row] * 9, 2)
        with self.assertRaises(ValueError):
            confirm([("a", (0, None), 0)], 2)

    def test_future(self):
        for cell, flags in grid():
            rows, groups, tape, _ = world(("stop", "pilot", cell, 9), flags)
            fixed, _ = trajectory(rows, groups, tape, "fixed")
            for arm, (step, h) in fixed.items():
                changed = tape[:step] + [1 - v for v in tape[step:]]
                other, _ = trajectory(rows, groups, changed, "fixed")
                self.assertEqual(other[arm], (step, h))
