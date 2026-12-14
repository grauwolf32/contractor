import unittest

from booking import bits
from hint_selection import CAP, aggregate, score, survivors


class SelectionTest(unittest.TestCase):
    def setUp(self):
        self.target = bits("A")
        self.other = bits("H")
        self.doc = {
            "truth": self.target,
            "train": list(range(12)),
            "probe": [12, 13],
            "held": list(range(14, 256)),
        }
        self.case = {"pair": [self.other, self.target], "decision": 2, "issues": []}
        self.run = {
            "stages": [
                {"stage": s, "issues": [], "tokens": c}
                for s, c in zip(
                    ("first", "second", "choose"), (20, 30, CAP - 50), strict=True
                )
            ],
            "tokens": CAP,
            "issues": [],
        }

    def measure(self, cap=CAP):
        return score(self.doc, self.case, self.run, cap)

    def test_second_proposal_and_cap(self):
        a, b = self.measure(), self.measure(CAP - 1)
        self.assertEqual((a["right"], a["new"], a["filterRight"]), (1, 1, 1))
        self.assertEqual((b["miss"], b["covered"], b["prefixTrue"]), (1, 0, 1))
        self.assertEqual(aggregate([a, b])["Recall"], 0.5)

    def test_ordered_choice_and_abstention(self):
        self.case["decision"] = 1
        self.assertEqual(self.measure()["wrongPresent"], 1)
        self.case["decision"] = 0
        r = self.measure()
        self.assertEqual((r["lost"], r["miss"], r["explicitSkip"]), (1, 1, 1))
        self.assertIsNone(aggregate([r])["Precision"])

    def test_duplicate_and_ambiguous(self):
        self.case["pair"] = [self.target] * 2
        a = self.measure()
        self.assertEqual((a["duplicate"], a["new"], a["filterRight"]), (1, 0, 1))
        self.case["pair"] = [self.target, bits("B")]
        self.assertEqual(self.measure()["filterMiss"], 1)
        self.assertEqual(survivors([self.other], [(1, "0")]), set())

    def test_absence_and_failed_judge(self):
        self.case["pair"] = [self.other] * 2
        self.assertEqual(self.measure()["wrongAbsent"], 1)
        self.case["pair"] = [self.target] * 2
        self.run["issues"] = ["missing decision"]
        r = self.measure()
        self.assertEqual((r["covered"], r["right"], r["miss"]), (1, 0, 1))
        self.run["stages"][0]["issues"] = ["invalid read"]
        self.assertEqual(self.measure()["covered"], 0)

    def test_bad_charge_and_holdout(self):
        self.run["tokens"] -= 1
        with self.assertRaises(ValueError):
            self.measure()
        self.doc["held"][0] = 0
        self.run["tokens"] += 1
        with self.assertRaises(ValueError):
            self.measure()
