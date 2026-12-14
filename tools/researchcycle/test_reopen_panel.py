import unittest

from reopen_panel import archive, challenge, old_menu, prefix, run


class Reopening(unittest.TestCase):
    def test_controls(self):
        rows = [(0, 1, 1, 1)] * 8
        self.assertEqual(prefix(rows, list(range(8)), [0] * 8), (0, False))
        self.assertEqual(challenge(rows, range(8), [0] * 8, 0, None), (0, None))
        self.assertEqual(challenge(rows, range(8), [1] * 8, 0, None)[0], 0)
        with self.assertRaises(ValueError):
            old_menu({"training": [(0, 1)] * 10, "checks": [], "hidden": [0] * 8})
        self.assertEqual(archive()["tokens"], 1942470)

    def test_frequency(self):
        for c in run("pilot").values():
            self.assertEqual(len(c["matched"]), len(c["triggers"]))
            self.assertTrue(all(x[2] <= 6 for arm in c["arms"].values() for x in arm))
