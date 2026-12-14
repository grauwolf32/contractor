"""Test transition ordering independently of GLM delivery."""

import unittest

from longitudinal import feedback, pool, predictions, propose, resolve


class LongitudinalTest(unittest.TestCase):
    def test_bits_and_exceptions(self):
        for j in range(32):
            a, b, _, d, e = map(int, f"{j:05b}")
            expr = "(a or b) != (d and not e)"
            self.assertEqual(int(predictions(expr)[j]), (a or b) != (d and not e))
        self.assertEqual(pool(["a()", "f", "a[0]", "a == b == c", "1", "ab"]), {})
        self.assertEqual(len(pool(["a", "a or a", "not not a"])), 1)
        with self.assertRaises(ValueError):
            pool(["a"] * 13)

    def test_repair_uses_matching_seed_and_only_known_rows(self):
        self.assertIsNone(feedback([], {0: "0"}))
        self.assertEqual(
            feedback(["b", "a"], {16: "1", 0: "0", 8: "1"}),
            {"seed": "b", "misses": ["10000=1"]},
        )
        self.assertEqual(feedback(["b", "a"], {16: "1"}), {"seed": "a", "misses": []})

    def test_fresh_triple_is_sealed(self):
        with self.assertRaises(ValueError):
            propose([], {1: "0"}, [1, 2, 3])
        with self.assertRaises(ValueError):
            propose([], {}, [1, 1, 2])
        with self.assertRaises(ValueError):
            propose([], {}, [-1, 1, 2])
        p = propose(["a", "b"], {0: "0"}, [16, 8, 24])
        self.assertEqual(p["forecasts"], ["101", "011"])
        self.assertEqual(resolve(p, "011")["chosen"], predictions("b"))
        self.assertEqual(resolve(p, "000")["live"], [])
        with self.assertRaises(ValueError):
            resolve(p, "0")

    def test_new_rules_can_reopen_a_correct_answer(self):
        p = propose(["a"], {0: "0"}, [1, 2, 3])
        self.assertEqual(resolve(p, "000")["chosen"], predictions("a"))
        q = propose(["a", "a and b"], dict.fromkeys(range(4), "0"), [4, 5, 6])
        self.assertEqual(len(resolve(q, "000")["live"]), 2)
        r = propose(["a", "a and b"], dict.fromkeys(range(7), "0"), [16, 17, 18])
        self.assertEqual(resolve(r, "111")["chosen"], predictions("a"))
