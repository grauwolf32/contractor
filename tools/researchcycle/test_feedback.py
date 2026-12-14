import unittest

from feedback import disputed, packet, transition


class FeedbackTest(unittest.TestCase):
    def setUp(self):
        self.rows = [(i, i % 2) for i in range(10)]
        self.formulas = ["E", "D"]

    def show(self, marked):
        return packet(self.formulas, self.rows[:6], self.rows[6:], marked=marked)

    def test_information_parity(self):
        raw = self.show(False).splitlines()
        annotated = self.show(True).splitlines()
        self.assertEqual(raw, [v.split(" | ")[0] for v in annotated])
        self.assertEqual(len(raw), 5)
        for (i, y), line in zip(self.rows[6:], annotated[1:], strict=True):
            self.assertIn(f"{i:05b} -> {y}", line)
            self.assertIn(f"old 1 predicts {y} (match)", line)
            self.assertIn(f"old 2 predicts {(i // 2) % 2}", line)
            self.assertEqual("MISMATCH" in line, (i // 2) % 2 != y)

    def test_private_bits_do_not_change_feedback_or_gate(self):
        original = self.show(True)
        self.formulas[1] = "D or A"
        self.assertEqual(self.show(True), original)
        bits = ["01" * 16, "0011" * 8]
        self.assertFalse(disputed(bits, self.rows))
        self.assertFalse(disputed([x[:10] + "1" * 22 for x in bits], self.rows))
        self.rows[7] = (7, 0)
        self.assertTrue(disputed(bits, self.rows))

    def test_bounds_and_outcomes(self):
        self.rows[8] = self.rows[0]
        with self.assertRaises(ValueError):
            self.show(True)
        with self.assertRaises(ValueError):
            disputed(["0" * 32, "1" * 32], self.rows)
        self.assertEqual(
            [transition(a, b) for a in (False, True) for b in (True, False, None)],
            ["recovered", "unresolved", "missing", "retained", "lost", "missing"],
        )
