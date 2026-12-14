import unittest

from depth_choice import BOOK, RULES, distribution, mask
from evidence_choice import rank, relation, search


class EvidenceTest(unittest.TestCase):
    def test_duplicates_and_hidden_answers(self):
        for level in range(1, 6):
            for rev in (False, True):
                for signal in (0, 167, 1023):
                    a = rank(signal, RULES, level, rev, "shared", 0)
                    self.assertEqual(
                        a, rank(signal, [*RULES, 4, 4, 4, 6], level, rev, "shared", 0)
                    )
                    self.assertEqual(
                        a,
                        rank(
                            signal ^ (1023 ^ mask(level, 6, rev)),
                            RULES,
                            level,
                            rev,
                            "shared",
                            0,
                        ),
                    )

    def test_joint_likelihood(self):
        d = distribution(6, "shared")
        for level in range(1, 6):
            visible = mask(level, 6, False)
            expected = {}
            for r, code in enumerate(BOOK):
                item = r >> (6 - level)
                terms = sum(
                    weight
                    for noise, weight in enumerate(d)
                    if (noise ^ code ^ 47) & visible == 0
                )
                expected[item] = expected.get(item, 0) + terms * (
                    9 if relation(r) else 1
                )
            self.assertEqual(dict(rank(47, RULES, level, False, "shared", 1)), expected)

    def test_pinned_fact_cannot_be_overwritten(self):
        for width in (0, 1, 4):
            for signal in (0, 346, 1023):
                for bit in (0, 1):
                    _, live, _, active, _ = search(
                        signal, True, width, "shared", bit, restore=True
                    )
                    self.assertTrue(live)
                    self.assertTrue(all(relation(r) == bit for r in live))
                    self.assertLessEqual(active, 5 * (width or 4))
        with self.assertRaises(ValueError):
            search(10, True, 1, "shared", 0, 1)
