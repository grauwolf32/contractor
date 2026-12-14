"""Synthetic counterexamples to scoring the interpreter against world truth."""

import unittest

from translation_fidelity import (
    classify,
    consensus,
    fidelity,
    paired_recall,
    replay,
    summarize,
)


class TranslationFidelity(unittest.TestCase):
    def test_correct_translation_of_wrong_claim(self):
        self.assertEqual(classify(False, False), "preserved")
        votes = [{"members": ["A"]}]
        masks = replay(
            [{"observed": True}],
            [{"observations": 0, "classes": votes}],
            {"A": [False]},
            require_all=True,
        )
        self.assertEqual(masks, ["x"] * 3)

    def test_correct_world_answer_does_not_certify_translation(self):
        self.assertEqual(classify(1, 2), "contradicted")
        self.assertEqual(summarize(["+"])["precision"], 1.0)
        pairs = fidelity({"A": [1], "B": [2]}, {"A": [2], "B": [2]})
        self.assertEqual(pairs, {"contradicted": 1, "preserved": 1, "lost_split": 1})

    def test_type_and_abstention(self):
        self.assertEqual(classify(None, None), "open")
        self.assertEqual(classify(None, 0), "invented")
        self.assertEqual(classify(False, None), "omitted")
        for a, b in [(0, "0"), ("0", False), (False, 0)]:
            self.assertEqual(classify(a, b), "contradicted")
            self.assertIsNone(
                consensus({"A": a, "B": b}, ["A", "B"], require_all=False)
            )

    def test_no_concrete_votes_and_disagreement(self):
        rows = [{"observed": "up"}, {"observed": "down"}, {"observed": "up"}]
        state = [
            {"observations": 0, "kind": "clarify", "classes": [{"members": ["A", "B"]}]}
        ]
        values = {"A": ["up", None, "down"], "B": [None, None, "up"]}
        self.assertEqual(replay(rows, state, values, require_all=True), ["---"] * 3)
        self.assertEqual(replay(rows, state, values, require_all=False), ["+--"] * 3)
        self.assertIsNone(
            summarize(replay(rows, [], {}, require_all=True))["precision"]
        )

    def test_frozen_prefixes_and_missing_delivery(self):
        a = {"classes": [{"members": ["c"]}, {"members": ["d"]}], "observations": 0}
        b = {"classes": [{"members": ["c"]}], "observations": 1}
        grades = replay(
            [{"observed": 0}], [a, b], {"c": [0], "d": [False]}, require_all=True
        )
        self.assertEqual(grades, ["-", "+", "+"])
        with self.assertRaises(ValueError):
            replay([], [b], {}, require_all=True)
        with self.assertRaises(ValueError):
            fidelity({"A": [1]}, {"B": [1]})

    def test_remove_whole_family(self):
        result = paired_recall(
            {
                "one": ("x", "-", "+"),
                "two": ("x", "--", "++"),
                "three": ("y", "++", "xx"),
            }
        )
        self.assertEqual(result["mean"], 1 / 3)
        self.assertEqual(result["minus_family"], {"x": -1, "y": 1})

    def test_guarded_rules_and_conflicting_consequences(self):
        from translation_fidelity import _forecast

        gate = {"field": "size", "op": "ge", "value": 4}
        rule = {"appliesIf": [gate], "cases": [{"when": [], "expect": "yes"}]}
        outcomes = {"yes": False, "no": "0"}
        self.assertIsNone(_forecast(rule, {"size": 3}, outcomes))
        self.assertIs(_forecast(rule, {"size": 4}, outcomes), False)
        rule["cases"].append({"when": [gate], "expect": "no"})
        self.assertIsNone(_forecast(rule, {"size": 5}, outcomes))
        with self.assertRaises(ValueError):
            _forecast(rule, {"size": True}, outcomes)
