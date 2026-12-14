import unittest
from dataclasses import replace
from origin_panel import Reading, reconcile, score


class Reconcile(unittest.TestCase):
    def test_copies(self):
        a = Reading("a", "first", 1, (0, 1), 0, "summary")
        b = replace(a, key="b", group="other")
        rows = (a, replace(a, via="fact"), replace(a, via="evidence"), b)
        self.assertEqual(reconcile(rows)[0], (a, b))
        self.assertEqual(score(rows, "identity"), (0, 2))
        corrected = replace(a, via="original", replaces=1, revision=2, value=1)
        self.assertEqual(reconcile((*rows, corrected))[0], (corrected, b))
        self.assertEqual(score((*rows, corrected), "group"), (None, 0))
        for bad in (replace(a, value=1), replace(a, group="other"), replace(corrected, replaces=2),
                    replace(a, revision=3, replaces=1)):
            with self.assertRaises(ValueError):
                reconcile((a, bad))
        with self.assertRaises(ValueError):
            reconcile((a, corrected, a))
        with self.assertRaises(ValueError):
            reconcile((a,) * 17)

    def test_absence(self):
        planned = Reading("x", "first", 1, (0, 1), None, "planned")
        self.assertEqual(reconcile((planned, replace(planned, via="inconclusive"))),
                         ((), (("x", "planned"), ("x", "inconclusive"))))
        with self.assertRaises(FileNotFoundError):
            reconcile((replace(planned, via="required"),))
