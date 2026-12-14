import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from strategies import STRATEGIES, simulate
from turn import DONE, advance, run

HERE = Path(__file__).parent


class TestTurn(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.world = json.loads((HERE / "testdata/four_rules.json").read_bytes())
        (self.root / "world.json").write_text(json.dumps(self.world))

    def test_only_visible_and_retries(self):
        def step(s):
            return run(self.root, s.split())

        raw = step("naive")
        self.assertTrue(raw.startswith("TURN 1\n"))
        prompt = json.loads(raw.splitlines()[1])
        self.assertEqual(prompt["turn"]["candidates"], ["A", "B"])
        self.assertNotIn("answers", prompt)
        self.assertTrue(
            all(len(q["predictions"]) == 2 for q in prompt["turn"]["questions"])
        )
        for bad in [
            "naive 2 expand",
            "naive 1 observe bogus",
            "adaptive 1 stop",
            "naive 1 observe memo",
        ]:
            with self.assertRaises(ValueError):
                step(bad)
        self.assertFalse((self.root / "choice1.json").exists())
        msg = step("naive 1 expand")
        self.assertEqual(step("naive 1 expand"), msg)
        self.assertEqual(step("naive"), raw)
        with self.assertRaises(ValueError):
            step("naive 1 stop")
        self.assertTrue(step("naive 2 reread memo").startswith("TURN 3"))
        self.assertEqual(step("naive 3 stop"), DONE)
        self.assertEqual(step("naive 3 stop"), DONE)
        with self.assertRaises(ValueError):
            step("naive 4 observe a")
        self.assertEqual(
            json.loads((self.root / "report.json").read_bytes())["spent"], 2
        )

    def test_cli_and_scoring(self):
        for mode in STRATEGIES:
            with self.subTest(mode=mode):
                path = self.root / "report.json"
                path.unlink(missing_ok=True)
                choices = (
                    ["expand", "observe a", "observe b", "observe c"]
                    if mode == "naive"
                    else []
                )
                calls = [[mode]] + [
                    [mode, str(i), *c.split()] for i, c in enumerate(choices, 1)
                ]
                for args in calls:
                    p = subprocess.run(
                        [sys.executable, "-B", str(HERE / "turn.py"), *args],
                        cwd=self.root,
                        capture_output=True,
                        timeout=10,
                        check=True,
                    )
                self.assertEqual(p.stdout.decode().strip(), DONE)
                doc = json.loads(path.read_bytes())
                stream = iter(choices)
                expected = simulate(
                    self.world,
                    mode,
                    budget=4,
                    model=lambda _, stream=stream: next(stream),
                )
                self.assertEqual(
                    {k: doc[k] for k in expected}, json.loads(json.dumps(expected))
                )

    def test_answers_hidden_until_paid(self):
        text, _ = advance(self.world, "naive", ["expand"])
        self.world["answers"]["a"] += 1
        self.assertEqual(advance(self.world, "naive", ["expand"])[0], text)
        self.assertNotEqual(
            advance(self.world, "naive", ["expand", "observe a"])[0], text
        )
