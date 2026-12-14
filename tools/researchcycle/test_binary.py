import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from binary import design, pair, predictions, run, simulate


def world():
    vectors = {k: (1, 1, 1, 1) for k in "ABCDEFGHIP"}
    vectors.update(A=(0, 0, 1, 1), B=(0, 1, 1, 0), I=(0, 1, 0, 1), P=(0, 1, 1, 0))
    return {
        "predictions": vectors,
        "answers": {k: v[2] for k, v in vectors.items()},
        "copy": True,
    }


class BinaryTest(unittest.TestCase):
    def test_information(self):
        p = world()
        menu = {k: p["predictions"][k] for k in "ABCDEFGH"}
        options = design(menu)
        self.assertEqual(len(options), 56)
        self.assertEqual(options[:2], [("A", "B", 4), ("B", "A", 4)])
        self.assertEqual(options[-1][2], 1)
        self.assertEqual(predictions(4, "01 02 03 12 13 23"), (1, 0, 1, 1))
        self.assertEqual(predictions(4, "01 02 13 23"), (0, 0, 0, 0))

    def test_timing_and_counterfactual(self):
        p = world()
        a = simulate(p, "early", "A B")
        b = simulate(p, "deferred", "A B")
        self.assertEqual(a["winner"], "C")
        self.assertEqual(b["winner"], "C")
        self.assertEqual(b["steps"][0]["decision"]["kind"], "expand")
        self.assertEqual(b["steps"][0]["decision"]["rank"], (("A", 1), ("B", 2)))
        self.assertEqual(b["steps"][1]["decision"]["choice"], "B")
        self.assertEqual(b["remaining"], 0)
        p["answers"]["B"] = 0
        alt = simulate(p, "deferred", "A B")
        self.assertEqual(b["steps"][0], alt["steps"][0])
        self.assertEqual(b["steps"][1]["decision"], alt["steps"][1]["decision"])
        self.assertNotEqual(b["winner"], alt["winner"])
        p["copy"] = False
        self.assertEqual(alt["winner"], simulate(p, "deferred", "A B")["winner"])

    def test_reserve_and_abstention(self):
        p = world()
        p["answers"]["A"] = 0
        b = simulate(p, "deferred", "A B")
        self.assertFalse(b["expanded"])
        self.assertEqual(b["steps"][1]["decision"]["choice"], "P")
        self.assertIsNone(simulate(p, "early", "C D")["winner"])
        for bad in ("A A", "A", "A H P", "A Z", "AA H", "A B" + " " * 14):
            with self.assertRaises(ValueError):
                pair(bad)
        with self.assertRaises(ValueError):
            simulate(p, "unexpected", "B A")

    def test_noisy_history_can_cancel_a_perfect_pair(self):
        # The true rule is D. I is flipped. F and H uniquely identify D.
        p = world()
        p["predictions"].update(
            I=(1, 0, 1, 0), F=(1, 0, 0, 1), H=(1, 1, 0, 0), P=(1, 1, 0, 0)
        )
        p["answers"].update(I=1, F=1, H=0, P=0)
        for mode in ("early", "late"):
            result = simulate(p, mode, "F H")
            self.assertIsNone(result["winner"])
            self.assertEqual(
                result["steps"][-1]["decision"]["rank"],
                (("A", 1), ("C", 1), ("D", 1), ("B", 3)),
            )
        delayed = simulate(p, "deferred", "F H")
        self.assertFalse(delayed["expanded"])
        self.assertEqual(delayed["winner"], "A")
        p["answers"]["I"] = 0
        self.assertEqual(simulate(p, "early", "F H")["winner"], "D")

    def test_packaged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("policy.py", "experiment.py", "binary.py", "binary_check.py"):
                shutil.copyfile(Path(__file__).with_name(name), root / name)
            (root / "world.json").write_text(json.dumps(world()))
            path = root / "query.txt"
            path.write_text("A A")

            def invoke():
                return subprocess.run(
                    [sys.executable, "-B", "binary_check.py", "deferred"],
                    cwd=root,
                    check=False,
                    timeout=10,
                    capture_output=True,
                ).returncode

            self.assertEqual(invoke(), 2)
            self.assertFalse((root / "report.json").exists())
            path.write_text("A B")
            self.assertEqual(invoke(), 0)
            raw = run(root, "deferred")
            self.assertEqual(json.loads(raw)["winner"], "C")
            path.write_text("B A")
            self.assertEqual(invoke(), 2)
            self.assertEqual((root / "report.json").read_bytes(), raw)
