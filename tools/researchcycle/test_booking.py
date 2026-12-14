import unittest

from booking import bits, parse


class BookingTest(unittest.TestCase):
    def test_domain_and_boundaries(self):
        for i, bit in enumerate(bits("(A or B) and (C or not H)")):
            expected = bool(i & 192) and (bool(i & 32) or not i & 1)
            self.assertEqual(int(bit), expected)

    def test_bad_expressions(self):
        for formula in (
            "A()",
            "A if B else C",
            "A or not A",
            "AA",
            "A " * 140,
            "(",
            "A#",
        ):
            with self.subTest(formula=formula), self.assertRaises(ValueError):
                bits(formula)

    def test_freeze_and_revision(self):
        text = "first = A\nsecond = A and C\nquestion = 6\nfinal = "
        self.assertIsNone(parse(text + "PENDING", initial=True)["final"])
        self.assertIsNone(parse(text + "SKIP")["final"])
        self.assertEqual(parse(text + "D")["final"]["bits"], bits("D"))
        for bad in ("PENDING", "A\nextra", "0"):
            with self.assertRaises(ValueError):
                parse(text + bad)
        with self.assertRaises(ValueError):
            parse(text.replace("A and C", "A and A") + "D")
        with self.assertRaises(ValueError):
            parse(text.replace("6", "0") + "D")
