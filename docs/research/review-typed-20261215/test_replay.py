"""Small independent checks on the mechanism, never the held-out families."""

import json
import unittest
from collections import Counter
from copy import deepcopy
from fractions import Fraction as F

from model import distribution, metrics
from views import HERE, claims, project, restore


class TestProjection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = HERE.parents[2] / "api/testdata/research-cycle"
        original, cls.view, actual = next(
            project(
                [
                    (
                        {"namespace": "inputs", "name": "state", "revision": "revision-1"},
                        (base / "review-state.json").read_bytes(),
                    )
                ]
            )
        )
        cls.original = original
        cls.actual = actual
        cls.expected = json.loads((base / "review-comparison.json").read_bytes())

    def test_exact_revisions_and_types(self):
        self.assertEqual(self.actual, self.expected)
        self.assertEqual(restore(self.view), self.original)
        first = self.view["rows"][0]
        self.assertEqual(first["reading"]["observed"], {"boolean": False})
        self.assertEqual(first["forecasts"]["b@2"], {"integer": 0, "status": "conflict"})
        changed = deepcopy(self.view)
        changed["rows"][0]["reading"]["observed"] = {"integer": False}
        with self.assertRaises(ValueError):
            restore(changed)

    def test_no_invented_support(self):
        bad = claims(self.view, "b@2", [(f"q{i}", "match") for i in range(5)])
        self.assertEqual(
            [e["actual"] for e in bad["errors"]],
            ["conflict", "conflict", "unknown", "outside", "unmeasured"],
        )
        self.assertTrue(claims(self.view, "b@2", [])["empty"])
        right = claims(self.view, "b@2", [("q0", "conflict")])
        self.assertEqual(right["errors"], [])
        self.assertEqual(right["omittedConflicts"], ["q1"])
        for version, refs in [
            ("b@1", []),
            ("b@2", [("q5", "conflict")]),
            ("b@2", [("q0", "match")] * 2),
        ]:
            with self.assertRaises(ValueError):
                claims(self.view, version, refs)


class TestAction(unittest.TestCase):
    def test_exact_enumeration(self):
        # Exhaust the six-bit output alphabet. Use strings for the independent implementation.
        words = ["001111", "000000", "110011", "111100"]
        columns = tuple(int(x[::-1], 2) for x in words)
        cases = Counter({(columns, (0, 1, 1, 0), 0, 1): 1})
        expected = Counter()
        for truth, weight in [(words[0], 3), ("011111", 1)]:
            for i in range(64):
                obs = f"{i:06b}"
                changed = sum(x != y for x, y in zip(obs, truth, strict=True))
                mass = F(weight * 9 ** (6 - changed), 10**6)
                exact = obs in words
                matches = [
                    x for x in words if sum(u != v for u, v in zip(x, obs, strict=True)) == 1
                ]
                if exact:
                    expected["correct" if obs == truth else "wrong"] += mass
                elif len(matches) == 1:
                    expected["checks"] += mass
                    best = matches[0]
                    j = next(k for k in range(6) if obs[k] != best[k])
                    for new in "01":
                        value = obs[:j] + new + obs[j + 1 :]
                        if value == best:
                            chance = F(9 if new == truth[j] else 1, 10)
                            expected["correct" if value == truth else "wrong"] += mass * chance
        result = metrics(distribution(cases, F(1, 10)))["target"]
        self.assertEqual({key: result[key] for key in expected}, expected)

    def test_strict_precision_and_copy(self):
        events = {
            (False, True, "clean", None, None): 2,
            (False, True, 0, True, True): 1,
            (True, False, 0, False, True): 1,
        }
        self.assertFalse(metrics(events, p=F(21, 100))["target"]["passes"])
        self.assertEqual(metrics(events, copy=1)["target"]["gained"], 0)
        self.assertEqual(metrics(events, extends=0)["next"]["wrong"], F(9, 10))


if __name__ == "__main__":
    unittest.main()
