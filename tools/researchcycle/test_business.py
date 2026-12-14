import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from business import evaluate, parse_rules, select

ONE = b'MODE="free"\ndef solve(A,B,C,D,E): return A and not B\n'
TWO = ONE.replace(b"free", b"pair") + b"def alternative(A,B,C,D,E): return A or B\n"


class BusinessTest(unittest.TestCase):
    def test_mask(self):
        x = parse_rules(ONE)
        self.assertEqual(x["rules"][0]["bits"], "0" * 16 + "1" * 8 + "0" * 8)
        self.assertEqual(parse_rules(TWO)["rules"][1]["bits"], "0" * 8 + "1" * 24)
        self.assertEqual(len(parse_rules(TWO.replace(b"pair", b"free"))["rules"]), 2)

    def test_invalid(self):
        for raw in [
            ONE.replace(b"free", b"pair"),
            TWO.replace(b"A or B", b"not B and A"),
            ONE + b"pass",
            ONE.replace(b"A and not B", b"A or not A"),
            ONE.replace(b"not B", b"X"),
            ONE.replace(b"and not B", b"& B"),
            ONE.replace(b"return A", b"return fn(A)"),
            ONE.replace(b"def solve", b"@fn\ndef solve"),
            ONE.replace(b"C,D", b"C: fn(),D"),
            ONE + b"#" * 8200,
        ]:
            with self.subTest(raw=raw[:64]), self.assertRaises(ValueError):
                parse_rules(raw)

    def test_scoring(self):
        a, b = [r["bits"] for r in parse_rules(TWO)["rules"]]
        hidden = list(range(24, 32))
        self.assertEqual(select([a, b], [(0, 0)]), None)
        self.assertEqual(select([a, b], [(8, 0)]), 0)
        self.assertEqual(evaluate([b], a, [], hidden)["grades"], [False] * 8)
        self.assertEqual(evaluate([], a, [], hidden)["grades"], [None] * 8)
        self.assertEqual(
            evaluate([b], a, [(8, 0), (9, 0)], hidden)["grades"], [None] * 8
        )
        with self.assertRaises(ValueError):
            evaluate([a], a, [(24, 1)], hidden)
        with self.assertRaises(ValueError):
            select([a], [(8, 0), (8, 0)])

    def test_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in (
                "business.py",
                "experiment.py",
                "policy.py",
                "business_check.py",
            ):
                shutil.copyfile(
                    Path(__file__).with_name(name),
                    root / ("check.py" if name == "business_check.py" else name),
                )

            def execute(raw):
                (root / "calculator.py").write_bytes(raw)
                return subprocess.run(
                    [sys.executable, "-B", "check.py"],
                    cwd=root,
                    check=False,
                    timeout=10,
                    capture_output=True,
                ).returncode

            self.assertEqual(execute(ONE.replace(b"not B", b"f(A)")), 2)
            result = root / "report.json"
            self.assertFalse(result.exists())
            self.assertEqual(execute(TWO), 0)
            saved = result.read_bytes()
            self.assertEqual(json.loads(saved)["mode"], "pair")
            self.assertEqual(execute(TWO), 0)
            self.assertEqual(execute(ONE), 2)
            self.assertEqual(result.read_bytes(), saved)
