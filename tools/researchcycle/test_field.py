import json
import tempfile
import unittest
from pathlib import Path

from field import breaks, execute, inputs, replay
from field_case import CODES, grade


def sample(op, left, right):
    return right + left if op == "I" else left + right


class FieldTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "diagnosis.txt").write_text("PENDING\n")
        (self.root / "subject.py").write_text("# test-only fixture")

    def command(self, *args):
        return execute(self.root, list(args), sample)

    def test_selects_an_unseen_probe_and_changes_policy(self):
        proposals = [
            ["plain-padded-stripped", "ATT:001", "ALL:012"],
            ["EWW:222", "ETT:110"],
        ]
        first, second = replay("adaptive", proposals, sample)["steps"]
        self.assertEqual(first["selected"], "ALL")
        self.assertEqual(first["observed"], 2)
        self.assertEqual(first["reason"], "separate_contenders")
        self.assertEqual(second["before"][0], ("stripped", 0))
        self.assertEqual(second["reason"], "challenge_leader")
        self.assertEqual(second["selected"], "ETT")

    def test_rejection_does_not_consume_a_turn(self):
        for proposal in (
            ["same-same-other", "ATT:010", "ATW:100"],
            ["a-b-c", "ATT:111", "ATW:222"],
            ["a-b-c", "ATT:112", "ATT:221"],
            ["a-b-c", "ATT:21", "ATW:221"],
        ):
            with self.assertRaises(ValueError):
                self.command("adaptive", "1", *proposal)
        self.assertFalse((self.root / "step1.json").exists())
        self.command("adaptive", "1", "a-b-c", "ATT:012", "ATW:112")
        with self.assertRaises(ValueError):
            self.command("adaptive", "2", "ATT:012", "ETT:112")
        with self.assertRaises(ValueError):
            self.command("naive", "2", "ETT")

    def test_complete_replay_and_conflicting_publication(self):
        with self.assertRaises(ValueError):
            self.command("naive", "2", "ALL")
        step = self.command("naive", "1", "ALL")
        self.assertEqual(step, self.command("naive", "1", "ALL"))
        with self.assertRaises(ValueError):
            self.command("naive", "1", "ANN")
        with self.assertRaises(ValueError):
            self.command("naive", "2", "ALL")
        for i, code in enumerate(("ETT", "ITW", "INN"), 2):
            self.command("naive", str(i), code)
        with self.assertRaises(ValueError):
            self.command("naive", "5", "ANN")
        with self.assertRaises(ValueError):
            self.command("naive", "finish", "none")
        (self.root / "diagnosis.txt").write_text("Test note")
        for _ in range(2):
            self.assertEqual(self.command("naive", "finish", "none")["spent"], 4)
        with self.assertRaises(ValueError):
            self.command("naive", "finish", "missing", "E", "T", "N")
        saved = json.loads((self.root / "report.json").read_text())
        self.assertIsNone(saved["rule"])
        self.assertEqual(len(saved["steps"]), 4)

    def test_closed_rule_domain(self):
        self.assertEqual(len(set(CODES)), 75)
        self.assertEqual(inputs("ETW"), ("E", "x", "\r\ny"))
        self.assertEqual(breaks("\r\n\r\n\n"), 3)
        for key in ("ATT extra", "AXX", "ITT\n", ""):
            with self.assertRaises(ValueError):
                inputs(key)

        def altered(op, left, right):
            return sample(op, left, right) + ("\n" if op == "I" and not left else "")

        hit = grade(["extra", "I", "N", "NTLRW"], altered, sample)
        self.assertEqual((hit["tp"], hit["fp"], hit["fn"], hit["tn"]), (5, 0, 0, 70))
        miss = grade(["missing", "AI", "N", "NTLRW"], altered, sample)
        self.assertEqual((miss["tp"], miss["fp"], miss["fn"]), (0, 10, 5))
        with self.assertRaises(ValueError):
            grade(["extra", "A", "Z", "T"], altered, sample)
