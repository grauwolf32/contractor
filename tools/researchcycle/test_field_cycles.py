"""Policy counterexamples. These fixtures never use the live catalog."""

import unittest

from field_cycles import (
    MAX_TOKENS,
    Arm,
    admit_repair,
    leader,
    mismatch,
    reopen,
    select,
    verdict,
)


class FieldCycles(unittest.TestCase):
    def test_literal_is_not_a_reference(self):
        from regression_replay import baseline_errors

        obs = {"values": {"query": "lf", "target": "lf"}, "observed": True}
        test = {"field": "query", "op": "eq", "value": "target"}
        statement = {
            "key": "H2",
            "appliesIf": [],
            "cases": [{"expect": "no", "when": [{**test, "op": "ne"}]}],
        }
        blank = {"key": "H3", "appliesIf": [], "cases": []}
        project = {
            "case": {
                "vocabulary": {"outcomes": {"no": False}},
                "material": {"observations": [obs]},
            },
            "translations": {"plain": {"rules": {"rules": [statement, blank]}}},
        }
        self.assertEqual(baseline_errors(project), {"H2": 1, "H3": 0})
        obs["values"]["query"] = "target"
        self.assertEqual(baseline_errors(project), {"H2": 0, "H3": 0})

    def setUp(self):
        self.menu = ["first", "split", "other"]
        self.server = {
            "kind": "discriminate",
            "observations": 0,
            "choice": "split",
            "classes": [
                {"supportGroups": 0, "members": ["H2"]},
                {"supportGroups": 1, "members": ["H3", "H4"]},
            ],
        }

    def test_strategies_act_differently_at_one_prefix(self):
        args = {"choice": "other", "decision": self.server}
        choices = [select(k, self.menu, [], **args) for k in Arm]
        self.assertEqual(choices, ["other", "first", "split", "split"])

    def test_pins_and_limits(self):
        with self.assertRaises(ValueError):
            select("contrast", self.menu, ["first"], decision=self.server)
        with self.assertRaises(ValueError):
            select("simple", self.menu, ["first"], choice="first")
        with self.assertRaises(ValueError):
            select("simple", self.menu, [], choice="hidden")
        self.assertIsNone(select("fixed", self.menu, ["other", "first"]))
        clarify = dict(self.server, kind="clarify")
        self.assertIsNone(select("contrast", self.menu, [], decision=clarify))

    def test_support_precedes_breadth(self):
        full = {"value": False}
        blank = {"unknown": "missing"}
        checks = [
            {"predictions": {"H2": full, "H3": blank, "H4": full}},
            {"predictions": {"H2": full, "H3": blank, "H4": blank}},
        ]
        self.assertEqual(leader({"checks": checks}, self.server), "H4")
        self.assertEqual(leader({"checks": checks[1:]}, self.server), "H3")

    def test_unknown_is_not_disproof(self):
        state = dict(self.server, observations=2)
        self.assertIsNone(mismatch(None, False))
        self.assertIsNone(reopen(state, [True, None]))
        self.assertEqual(reopen(state, [True, True]), "two_misses")
        self.assertIsNone(reopen(state, [False, True]))
        empty = dict(state, classes=[], kind="expand")
        self.assertEqual(reopen(empty, [None, None]), "exhausted")
        with self.assertRaises(ValueError):
            reopen(state, [])

    def test_repair_keeps_existing_votes(self):
        self.assertTrue(admit_repair([False, True], [False, True]))
        self.assertFalse(admit_repair([None, True], [False, True]))
        self.assertFalse(admit_repair([0, True], [False, True]))
        self.assertFalse(admit_repair([True], [True]))
        self.assertIsNone(verdict([True, False], tokens=0))

    def test_replay_modes(self):
        self.assertIs(verdict([None, False], tokens=1), False)
        self.assertIsNone(verdict([None, False], tokens=1, strict=True))
        self.assertIsNone(verdict([None], tokens=0))
        self.assertIsNone(verdict([], tokens=0))
        self.assertIsNone(verdict([0, False], tokens=0))

    def test_token_cut_and_delivery(self):
        self.assertIs(verdict([True], tokens=MAX_TOKENS), True)
        self.assertIsNone(verdict([True], tokens=MAX_TOKENS + 1))
        self.assertIsNone(verdict([True], tokens=None))
        self.assertIsNone(verdict([True], tokens=0, delivered=False))
