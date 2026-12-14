import unittest

from sufficiency import extend, leader, proposal, rank, stop


class EvidenceTests(unittest.TestCase):
    def test_equal_fits_dont_certify_leader(self):
        facts = [(i, (1, 1), 1) for i in range(10)]
        query = proposal(facts, [(0, 1)], 2)
        self.assertEqual(query["observations"], [])
        self.assertEqual(query["checks"], [{"id": "q0", "predictions": [0, 1]}])
        self.assertIsNone(leader(rank(facts, 2)))
        self.assertEqual(leader(rank([*facts, (11, (0, 1), 0)], 2)), 0)
        with self.assertRaises(ValueError):
            proposal([(i, (0, 1), 0) for i in range(9)], [], 2)

    def test_fresh_must_precede_answer(self):
        row = (0, (0, 1), 0)
        a = extend([row, row], 2, 10, False, None, 0)
        self.assertFalse(a.accepts("fresh", False))
        self.assertTrue(a.accepts("stable", False))
        self.assertFalse(a.accepts("stable", True))
        self.assertFalse(a.accepts("groups", False))
        b = extend([row, row, (1, (0, 1), 0)], 2, 12, False, 0, 0)
        self.assertTrue(b.accepts("fresh", False))
        self.assertTrue(b.accepts("stable", True))
        self.assertEqual(stop([a, b], "fresh"), (b, 0))
        self.assertEqual(stop([a, b], "fresh", True), (b, None))

    def test_no_discriminator_can_hide_missing_truth(self):
        facts = [(1, (0, 0), 1), (2, (1, 1), 0)]
        a = extend(facts, 2, 20, False, None, 0)
        self.assertEqual(proposal(facts, [], 2)["checks"], [])
        self.assertEqual(stop([a], "end"), (a, None))
        self.assertEqual(stop([a], "fit"), (a, None))
        self.assertEqual(a.errors, 2)
