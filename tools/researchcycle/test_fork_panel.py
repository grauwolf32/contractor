from dataclasses import replace
import unittest

from fork_panel import CAP, COST, Prefix, project, run


class ForkTests(unittest.TestCase):
    def test_projection(self):
        p, rows, tape, _ = project("pilot", "100", (1, 0, 0), 0)
        pick = p.choose("adaptive")
        rows.reverse()
        tape.reverse()
        self.assertEqual(pick, p.choose("adaptive"))
        with self.assertRaises(ValueError):
            replace(p, columns=tuple(rows))
        with self.assertRaises(ValueError):
            replace(p, observed=tuple(tape))
        with self.assertRaises(ValueError):
            replace(p, origins=(0,) * 8)

    def test_reserve_and_prices(self):
        p = Prefix(((0, 1),) * 8, (0, 1, 0, 1), tuple(range(8)))
        self.assertEqual(p.choose("first"), "expand")
        self.assertNotIn("expand", p.options(slots=1))
        self.assertNotIn("expand", p.options(credits=CAP - 1))
        self.assertEqual(p.choose("fixed", costs=dict(COST, split=(0, 0, 0, 0, 0, 0, 200))), "other")
        self.assertEqual(p.choose("first", credits=sum(COST["prefix"])), "stop")

    def test_paired(self):
        data = run()
        for name in ("test", "transfer"):
            d = data["panels"][name]
            self.assertEqual(d["arms"]["matched"]["actions"], d["arms"]["fit"]["actions"])
            for values in d["cells"].values():
                self.assertEqual(len(values), 32)
                for r in values:
                    self.assertFalse(set(r["unavailable"]) & set(r["actions"].values()))
                    self.assertLessEqual(len(r["targets"]) - 1, 4)
            self.assertLessEqual(max(r["cost"] for r in d["arms"].values()), 256 * CAP)
