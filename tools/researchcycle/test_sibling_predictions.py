import unittest

from sibling_predictions import parent_labels, score, select, split_positions, totals


class TestForecasts(unittest.TestCase):
    def test_g17_fails_false_membership_claim(self):
        # 150 ordinary, 60 member, 100 member, then three ordinary orders
        truth = ("00?000", "011000")
        self.assertEqual(split_positions(*truth), [2])
        self.assertEqual(select(*truth), 2)
        q = score(truth, ("001000", "111000"), 1)
        self.assertEqual((q["false"], q["invented"], q["lostChoice"]), (1, 1, 1))
        self.assertEqual(score(truth, truth, 3)["uncertainPick"], 1)
        self.assertEqual(select("??0011", "100011"), 0)

    def test_local_repeated_names_and_missing_root(self):
        x = parent_labels(
            {
                "one": {"leaf": "family", "family": "root"},
                "two": {"family": "root", "leaf": "family"},
                "three": {"family": None},
            }
        )
        self.assertEqual(x["two", "leaf"], ("two", "family"))
        self.assertNotEqual(x["two", "leaf"], x["one", "leaf"])
        self.assertIsNone(x["three", "family"])
        with self.assertRaises(ValueError):
            parent_labels({"one": {"family": "root"}, "two": {"leaf": "family"}})

    def test_missed_and_abstained(self):
        data = ("000000", "100000")
        none = ("000000", "00000?")
        entry = totals(
            [
                score(data),
                score(data, data),
                score(none, none),
                score(data, data, 0),
                score(none, none, 2),
            ]
        )
        self.assertEqual(
            (
                entry["n"],
                entry["eligible"],
                entry["correct"],
                entry["correctStop"],
                entry["missed"],
                entry["false"],
            ),
            (5, 3, 1, 1, 1, 1),
        )
        self.assertEqual(entry["recall"], 1 / 3)
        self.assertEqual(entry["precision"], 1 / 2)

    def test_directions_and_limits(self):
        data = ("000000", "111111")
        x = score(data, data[::-1])
        self.assertEqual((x["correct"], x["exact"]), (1, 0))
        for bad in [7, True, -1, "1"]:
            with self.assertRaises(ValueError):
                score(data, data, bad)
        with self.assertRaises(ValueError):
            select("11111", "111111")
