import unittest
from itertools import combinations
from math import comb

from depth_choice import BOOK, INDEX, RULES, choose, distribution, mask, narrow


class DepthTest(unittest.TestCase):
    def test_radius_one_and_unique_parity(self):
        self.assertEqual(len(INDEX), 704)
        self.assertEqual(min((a ^ b).bit_count() for a, b in combinations(BOOK, 2)), 3)
        for rule, word in enumerate(BOOK):
            self.assertEqual(choose(word, 6, 1).raw, rule)
            for k in range(10):
                self.assertEqual(choose(word ^ (1 << k), 6, 1).recovered, rule)

    def test_hidden_questions_cannot_select_prefix(self):
        for d in (2, 3, 6):
            for j in range(1, d):
                for reverse in (True, False):
                    for width in (1, 4):
                        k = mask(j, d, reverse)
                        self.assertEqual(k.bit_count(), 6 + 4 * j // d)
                        for observed in (0, 67, 327, 1023):
                            self.assertEqual(
                                narrow(observed, RULES, j, d, width, reverse),
                                narrow(
                                    observed ^ (1023 ^ k), RULES, j, d, width, reverse
                                ),
                            )

    def test_marginal_match_and_systematic_shift(self):
        common = distribution(6, "shared")
        separate = distribution(6, "separate")
        for k in range(10):
            a, b = (
                sum(v for i, v in enumerate(d) if i & (1 << k))
                for d in (common, separate)
            )
            self.assertEqual(a * sum(separate), b * sum(common))
        self.assertEqual(choose(BOOK[0] ^ BOOK[32], 6, 1).recovered, 32)
        self.assertNotEqual(
            common[BOOK[32]] * sum(separate), separate[BOOK[32]] * sum(common)
        )

    def test_flat_and_index_agree_all_signals_including_ties(self):
        refused = 0
        for signal in range(1024):
            scores = [
                sum(
                    x != y
                    for x, y in zip(f"{signal:010b}", f"{word:010b}", strict=True)
                )
                for word in BOOK
            ]
            best = min(scores)
            expected = scores.index(best) if scores.count(best) == 1 else None
            self.assertEqual(choose(signal, 1, 1).raw, expected)
            refused += int(expected is None)
            for w in (1, 4):
                for reverse in (True, False):
                    result = choose(signal, 6, w, reverse)
                    self.assertEqual(result.recovered, expected)
                    self.assertEqual(result.trigger, expected not in result.survivors)
                    self.assertEqual(result.comparisons, 126 if w == 1 else 248)
        self.assertEqual(refused, 320)

    def test_binomial_and_invalid_limits(self):
        weights = distribution(6, "base")
        count = sum(v for i, v in enumerate(weights) if i.bit_count() <= 1)
        self.assertEqual(
            count, sum(comb(10, j) * 6**j * 94 ** (10 - j) for j in (0, 1))
        )
        self.assertEqual(sum(weights), 100**10)
        for d, w in ((4, 1), (3, 0)):
            with self.assertRaises(ValueError):
                choose(0, d, w)
