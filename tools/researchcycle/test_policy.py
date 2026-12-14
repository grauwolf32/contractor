import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from experiment import canonical, counts, run, simulate
from policy import Fact, Question, State, decide


def project():
    path = "01 13"
    rich = "01 02 03 12 13 23"
    return {
        "vertices": 4,
        "allowed": rich,
        "initial": [{"graph": path, "origin": "one", "value": 1, "weight": 1}],
        "menu": [path, rich],
        "probe": path,
        "fresh": rich,
        "independent": False,
        "repeat": 1,
        "random": path,
        "answers": {path: 1, rich: 3},
    }


class PolicyTest(unittest.TestCase):
    def setUp(self):
        self.x = Fact("a", 3, (3, 5))
        self.state = State(
            ("A", "B"), (self.x,), (Question("test", "b", (2, 1)),), 2, True
        )

    def test_vote_and_revision(self):
        first = decide(self.state)
        self.assertEqual(
            (first.kind, first.choice, first.rank[0][0]), ("observe", "test", "A")
        )
        revised = replace(
            self.state, remaining=0, facts=(self.x, self.x, Fact("b", 1, (2, 1), 2))
        )
        self.assertEqual(decide(revised).choice, "B")
        self.assertEqual(decide(revised).rank, (("B", 1), ("A", 2)))
        with self.assertRaises(ValueError):
            decide(replace(revised, facts=(self.x, replace(self.x, observed=5))))

    def test_reserve_and_stop(self):
        weak = replace(self.state, facts=(Fact("conflict", 0, (1, 2), 2),))
        self.assertEqual(decide(weak).kind, "expand")
        self.assertEqual(decide(replace(weak, remaining=1)).kind, "observe")
        self.assertEqual(decide(replace(weak, remaining=0)).kind, "abstain")
        self.assertEqual(decide(replace(self.state, remaining=0)).kind, "publish")
        self.assertEqual(decide(replace(weak, remaining=1, questions=())).cost, 0)

    def test_only_separating_novel_queries(self):
        copy = Question("copied", "a", (0, 3))
        same = Question("same", "x", (0, 0))
        state = replace(self.state, questions=(copy, same))
        self.assertEqual(decide(state).reason, "no_informative_question")
        self.assertEqual(
            decide(replace(state, questions=(same, *self.state.questions))).choice,
            "test",
        )

    def test_bounds_and_types(self):
        for bad in [
            {"remaining": True},
            {"remaining": -1},
            {"remaining": 3},
            {"candidates": ("A", "A")},
            {"facts": (self.x,) * 9},
            {"questions": self.state.questions * 17},
            {"questions": self.state.questions * 2},
            {"facts": (replace(self.x, observed=True),)},
            {"facts": (replace(self.x, predictions=(1,)),)},
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                decide(replace(self.state, **bad))
        qs = tuple(Question(f"q{i}", f"x{i}", (i, i + 1)) for i in range(16))
        self.assertEqual(
            decide(replace(self.state, questions=qs, facts=(self.x,) * 8)).choice, "q0"
        )

    def test_hidden_answers_and_tie(self):
        p = project()
        rich = p["allowed"]
        first = simulate(p, "separate", rich)
        self.assertEqual(first["winner"], "C")
        self.assertEqual(first["remaining"], 0)
        p["answers"][rich] = 4
        second = simulate(p, "separate", rich)
        self.assertEqual(second["winner"], "B")
        self.assertEqual(first["events"][0], second["events"][0])
        for field in ("state", "decision"):
            self.assertEqual(first["events"][1][field], second["events"][1][field])
        self.assertEqual(len(first["events"][0]["state"]["candidates"]), 2)
        p["menu"] = ["01 13"]
        tied = simulate(p, "separate", rich)
        self.assertIsNone(tied["winner"])
        self.assertEqual(tied["remaining"], 1)

    def test_enumerated_bound(self):
        full = " ".join(f"{i}{j}" for i in range(6) for j in range(i + 1, 6))
        self.assertEqual(counts(6, full), (1, 16, 5))
        for value in ("01 01", "10", "01", "00", "05", "01 " + " " * 96):
            with self.assertRaises(ValueError):
                counts(4, value)

    def test_packaged_entrypoint_and_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("check.py", "experiment.py", "policy.py"):
                shutil.copyfile(Path(__file__).with_name(name), root / name)
            p = project()
            (root / "world.json").write_bytes(canonical(p))
            txt = root / "query.txt"
            txt.write_text("01 19")

            def invoke():
                return subprocess.run(
                    [sys.executable, "-B", "check.py", "proposed"],
                    cwd=root,
                    capture_output=True,
                    check=False,
                    timeout=10,
                ).returncode

            self.assertEqual(invoke(), 2)
            self.assertFalse((root / "report.json").exists())
            txt.write_text(p["allowed"])
            self.assertEqual(invoke(), 0)
            output = (root / "report.json").read_bytes()
            self.assertEqual(run(root, "proposed"), output)
            x = json.loads(output)
            x.pop("receipt")
            self.assertEqual(
                canonical(x), canonical(simulate(p, "proposed", p["allowed"]))
            )
            txt.write_text("01 13")
            self.assertEqual(invoke(), 2)
            self.assertEqual((root / "report.json").read_bytes(), output)


if __name__ == "__main__":
    unittest.main()
