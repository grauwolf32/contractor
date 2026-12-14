"""Targeted fixtures for the translation gate. No live configuration reads."""

import unittest
from copy import deepcopy

from field_histories import PANEL, ROWS, build
from field_preflight import (
    admit,
    extend,
    preflight,
    relations,
    repair_input,
    state,
    triggers,
)
from field_preflight_replay import paired, update


def literal_rule():
    return {
        "key": "H2",
        "appliesIf": [],
        "cases": [
            {"expect": "yes", "when": [{"field": "a", "op": "eq", "value": "b"}]},
            {"expect": "no", "when": [{"field": "a", "op": "ne", "value": "b"}]},
        ],
    }


class Preflight(unittest.TestCase):
    def setUp(self):
        self.rule = literal_rule()
        self.outcomes = {"yes": True, "no": False}
        self.fields = {"a": "x", "b": "x"}

    def test_literal_and_reference_can_disagree_in_both_directions(self):
        self.assertEqual(state(self.rule, self.fields, self.outcomes), {"value": False})
        actual = {"a": "b", "b": "x"}
        self.assertEqual(state(self.rule, actual, self.outcomes), {"value": True})
        self.assertEqual(
            extend(actual, {"a": "string", "b": "string"})["cmp_a_b"], "different"
        )
        self.assertEqual(
            extend(self.fields, {"a": "string", "b": "string"})["cmp_a_b"], "equal"
        )

    def test_silence_scope_and_type(self):
        self.rule["cases"] = []
        self.assertEqual(
            state(self.rule, self.fields, self.outcomes), {"unknown": True}
        )
        self.rule["appliesIf"] = [{"field": "a", "op": "eq", "value": "b"}]
        self.assertEqual(
            state(self.rule, self.fields, self.outcomes), {"outside": True}
        )
        rule = literal_rule()
        example = {"values": self.fields, "observed": False}
        self.assertEqual(preflight([rule], [example], self.outcomes), {"H2": ["right"]})
        self.assertEqual(
            preflight([rule], [example], {"yes": 1, "no": 0}), {"H2": ["wrong"]}
        )
        self.assertEqual(state(rule, self.fields, {"yes": 1, "no": 0}), {"value": 0})

    def test_faithfully_wrong_claim_and_noisy_evidence(self):
        # If the claim really tests literal "b", its correct encoding can be
        # contradicted by an exact example. The signal cannot identify why.
        fact = {"values": self.fields, "observed": True}
        noisy = {**fact, "channel": "evidence"}
        report = preflight([self.rule], [fact, noisy], self.outcomes)
        self.assertEqual(report, {"H2": ["wrong", "evidence"]})
        self.assertEqual(triggers(report), ["H2"])
        self.assertEqual(triggers(preflight([self.rule], [noisy], self.outcomes)), [])
        self.assertFalse(admit(report["H2"], ["wrong", "evidence"]))

    def test_repair_never_replaces_unmarked_or_protected_rows(self):
        before = {"H1": ["unknown"], "H2": ["wrong"], "H3": ["right"]}
        original = {"H1": [None], "H2": [False], "H3": [True]}
        old = deepcopy(original)
        revised, used = update(
            before,
            original,
            {k: ["right"] for k in before},
            {"H1": [True], "H2": [True], "H3": [False]},
        )
        self.assertEqual(used, ["H2"])
        self.assertEqual(revised, {"H1": [None], "H2": [True], "H3": [True]})
        self.assertEqual(old, original)
        self.assertTrue(admit(["right", "unknown"], ["right", "right"]))
        self.assertFalse(admit(["wrong", "outside"], ["right", "right"]))
        self.assertFalse(
            admit(["right", "wrong", "unknown"], ["unknown", "right", "right"])
        )
        self.assertFalse(admit(["wrong", "wrong"], ["right", "wrong"]))
        with self.assertRaises(ValueError):
            admit(["wrong"], [])

    def test_input_labels_are_not_sent(self):
        case = build("rank")["case"]
        registry = {
            "fields": case["fields"],
            "hypotheses": [{"key": "H2", "statement": "Rank"}],
        }
        before = deepcopy(case)
        alt, copy = repair_input(case, registry, {"H2": ["wrong", "unknown"]})
        self.assertEqual(before, case)
        self.assertEqual(copy["hypotheses"], registry["hypotheses"])
        self.assertNotIn("observed", str(copy))
        self.assertEqual(len(alt["vocabulary"]["types"]), 6)
        self.assertNotEqual(case["fields"], copy["fields"])
        self.assertEqual(
            extend({"a": 0, "b": 1}, {"a": "integer", "b": "integer"})["cmp_a_b"],
            "less",
        )
        with self.assertRaises(ValueError):
            relations(dict.fromkeys("abcd", "integer"))
        with self.assertRaises(ValueError):
            relations({"a": "integer", "b": "integer", "cmp_a_b": "string"})

    def test_neutral_oracles_and_disjoint_splits(self):
        self.assertEqual(sum(map(len, ROWS.values())), 1192)
        for key in PANEL:
            with self.subTest(key=key):
                data = build(key)
                initial = data["case"]["material"]["observations"]
                menu = data["case"]["menu"]["checks"]
                self.assertEqual(
                    len(
                        {
                            tuple(sorted(x["values"].items()))
                            for x in initial + menu + data["holdout"]
                        }
                    ),
                    20,
                )
                self.assertTrue(all("observed" not in q for q in menu))
                self.assertEqual(sum(x["observed"] for x in initial), 3)
                self.assertEqual(sum(data["truth"].values()), 3)
                self.assertEqual(sum(x["observed"] for x in data["holdout"]), 4)

    def test_changes_are_paired(self):
        d = paired([{"mask": "++x-"}], [{"mask": "x-++"}])
        self.assertEqual((d["+x"], d["+-"], d["x+"], d["-+"]), (1, 1, 1, 1))
        self.assertEqual(sum(d.values()), 4)
