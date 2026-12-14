import json
import subprocess
import sys
import tempfile
import unittest
from itertools import product
from pathlib import Path

from strategies import STRATEGIES, simulate

ROOT = Path(__file__).parent
EXAMPLE = ROOT / "testdata" / "four_rules.json"


def example():
    return json.loads(EXAMPLE.read_bytes())


def replay(*commands):
    replies = iter(commands)
    return lambda _: next(replies)


class StrategiesTest(unittest.TestCase):
    def test_selectors_share_observations_and_budget(self):
        paths = {
            "naive": ["observe b", "expand", "reread memo", "stop"],
            "explore_verify": ["expand", "observe a", "observe b", "observe c", "stop"],
            "discrimination": ["expand", "observe b", "observe a", "observe c", "stop"],
            "falsification": ["expand", "observe c", "observe a", "observe b", "stop"],
            "adaptive": ["observe a", "observe b", "expand", "reread memo", "stop"],
        }
        self.assertEqual(set(paths), set(STRATEGIES))
        world = example()
        for name, commands in paths.items():
            with self.subTest(name=name):
                result = simulate(world, name, budget=4, model=replay(*paths["naive"]))
                events = result["events"]
                self.assertEqual([e["action"] for e in events], commands)
                self.assertEqual(result["winner"], "C")
                self.assertEqual(sum(e["cost"] for e in events), result["spent"])
                self.assertEqual(result["spent"] + result["remaining"], 4)
                self.assertEqual(result["spent"], len(commands) - 1)
                for pos, event in enumerate(events):
                    self.assertEqual(event["turn"]["remaining"], 4 - pos)
                    if "received" in event:
                        key = event["received"]["origin"]
                        self.assertEqual(
                            event["received"]["value"], world["answers"][key]
                        )
        self.assertEqual(world, example())

    def test_visible_prefix_does_not_depend_on_hidden_columns_or_values(self):
        def prompts(world):
            seen = []

            def choose(text):
                seen.append(json.loads(text))
                return "observe a" if len(seen) == 1 else "stop"

            simulate(world, "naive", model=choose)
            return seen

        first = prompts(example())
        other = example()
        for key, row in other["predictions"].items():
            row[2:] = [80, 90]
            if key != "a":
                other["answers"][key] = 97
        self.assertEqual(first, prompts(other))
        self.assertNotIn("answers", first[0])
        self.assertEqual(first[0]["turn"]["candidates"], ["A", "B"])
        self.assertEqual(first[1]["turn"]["facts"][0]["observed"], 0)
        self.assertNotIn("observe a", first[1]["actions"])
        other["answers"]["a"] = 1
        changed = prompts(other)
        self.assertEqual(first[0], changed[0])
        self.assertNotEqual(first[1], changed[1])
        for name in STRATEGIES[1:]:
            a = simulate(example(), name)["events"][0]
            b = simulate(other, name)["events"][0]
            self.assertEqual((a["turn"], a["action"]), (b["turn"], b["action"]))

    def test_reread_replaces_metadata_and_same_origin_votes_once(self):
        world = example()
        world["memory"] *= 2
        world["predictions"]["memo"] = [0, 1, 0, 1]
        z = simulate(world, "naive", model=replay("reread memo", "stop"))
        first, end = [e["turn"] for e in z["events"]]
        self.assertEqual(first["rank"], (("A", 0), ("B", 1)))
        self.assertEqual(end["rank"], (("B", 0), ("A", 1)))
        self.assertEqual(end["memory"], ())
        self.assertEqual(len(end["facts"]), 1)
        self.assertEqual(z["winner"], "B")
        world["memory"][1] = {"origin": "memo", "value": 1}
        with self.assertRaises(ValueError):
            simulate(world, "adaptive")

    def test_adaptive_checks_a_disputed_summary_and_revises(self):
        world = example()
        world["predictions"]["memo"] = [0, 1, 0, 1]
        world["answers"]["a"] = 1
        z = simulate(world, "adaptive", budget=2)
        self.assertEqual(
            [e["action"] for e in z["events"]], ["observe a", "reread memo", "stop"]
        )
        self.assertEqual(z["winner"], "B")
        # A second genuinely independent source may cast another vote.
        world["answers"]["memo"] = 0
        z = simulate(world, "adaptive", budget=2)
        self.assertEqual(z["outcome"], "abstain")
        self.assertEqual(len(z["events"][-1]["turn"]["facts"]), 2)

    def test_reject_unavailable_commands_and_invalid_budgets(self):
        for commands in [
            ("expand", "expand"),
            ("observe a", "observe a"),
            ("observe memo",),
            ("reread a",),
            ("reread memo", "reread memo"),
            ("observe missing",),
            ("reread memo", "observe memo"),
            ("stop now",),
            ("",),
            (None,),
        ]:
            with self.subTest(commands=commands), self.assertRaises(ValueError):
                simulate(example(), "naive", model=replay(*commands))
        with self.assertRaises(ValueError):
            simulate(example(), "naive")
        with self.assertRaises(ValueError):
            simulate(example(), "naive", budget=1, model=replay("expand"))
        with self.assertRaises(ValueError):
            simulate(example(), "unknown")
        for bad in (7, -1, True, 2.5):
            with self.assertRaises(ValueError):
                simulate(example(), "adaptive", budget=bad)

    def test_empty_and_uninformative_worlds(self):
        empty = {"predictions": {}, "answers": {}, "memory": []}
        for name in STRATEGIES:
            for world, budget in [(empty, 6), (example(), 0)]:
                z = simulate(world, name, budget=budget)
                self.assertEqual(
                    (z["spent"], z["winner"], z["outcome"]), (0, None, "abstain")
                )
        world = {"predictions": {"a": [0, 0, 0, 0]}, "answers": {"a": 1}, "memory": []}
        for name in STRATEGIES[1:]:
            z = simulate(world, name, budget=1)
            self.assertEqual(z["spent"], 0)
            self.assertEqual(z["events"][-1]["reason"], "no_discriminator")

    def test_bounds_and_malformed_world(self):
        keys = [f"q{i}" for i in range(20)]
        large = {
            "memory": [{"origin": k, "value": 0} for k in keys[:4]],
            "predictions": {k: [0, 1, 1, 1] for k in keys},
            "answers": {k: 0 for k in keys},
        }
        result = simulate(
            large,
            "naive",
            budget=6,
            model=replay(*["observe " + k for k in keys[4:10]]),
        )
        self.assertEqual(len(result["events"]), 7)
        self.assertEqual(len(result["events"][-1]["turn"]["facts"]), 10)
        self.assertEqual(len(result["events"][0]["turn"]["questions"]), 16)
        for obj in [
            large | {"memory": []},
            large | {"memory": large["memory"] * 2},
            example() | {"truth": "C"},
            example() | {"answers": {}},
            example() | {"memory": [{"origin": "unused", "value": 0}]},
        ]:
            with self.assertRaises(ValueError):
                simulate(obj, "adaptive")
        for row in ([1, 2], [1, 2, 3, True], [0, 1, 2, -1]):
            world = example()
            world["predictions"]["a"] = row
            with self.assertRaises(ValueError):
                simulate(world, "adaptive")

    def test_every_prefix_matches_independent_vote_count(self):
        # This is a scripted model double. Include ties, wrong and corrected facts.
        def script(prompt):
            return json.loads(prompt)["actions"][1]

        world = example()
        for bits in product(range(2), repeat=4):
            world["answers"] = dict(zip(("memo", "a", "b", "c"), bits, strict=True))
            for name in STRATEGIES:
                for budget in range(7):
                    z = simulate(world, name, budget=budget, model=script)
                    facts, active, left = {"memo": 0}, "AB", budget
                    for event in z["events"]:
                        votes = [
                            (
                                rule,
                                sum(
                                    world["predictions"][k][i] != y
                                    for k, y in facts.items()
                                ),
                            )
                            for i, rule in enumerate(active)
                        ]
                        votes.sort(key=lambda t: t[1])
                        self.assertEqual(list(event["turn"]["rank"]), votes)
                        self.assertEqual(event["turn"]["remaining"], left)
                        action = event["action"]
                        if action == "stop":
                            break
                        if action == "expand":
                            self.assertEqual(active, "AB")
                            self.assertGreaterEqual(left, 2)
                            active = "ABCD"
                        else:
                            verb, origin = action.split()
                            self.assertEqual(verb == "reread", origin in facts)
                            facts[origin] = world["answers"][origin]
                        left -= 1
                    self.assertEqual(z["remaining"], left)
                    self.assertEqual(
                        z["winner"], votes[0][0] if votes[0][1] < votes[1][1] else None
                    )

    def test_cli_and_deterministic_replay(self):
        def invoke(name, data=b"", path=EXAMPLE):
            return subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(ROOT / "strategies.py"),
                    name,
                    str(path),
                    "--budget",
                    "4",
                ],
                input=data,
                capture_output=True,
                check=False,
                timeout=10,
            )

        for name in STRATEGIES:
            with self.subTest(name=name):
                args = (
                    b"observe b\nexpand\nreread memo\nstop\n"
                    if name == "naive"
                    else b""
                )
                a = invoke(name, args)
                self.assertEqual(a.returncode, 0, a.stderr)
                self.assertEqual(a.stdout, invoke(name, args).stdout)
                lines = a.stdout.splitlines()
                self.assertEqual(len(lines), 5 if name == "naive" else 1)
                self.assertEqual(json.loads(lines[-1])["winner"], "C")
        for data in (b"", b"invalid\n", b"a" * 97):
            result = invoke("naive", data)
            self.assertEqual(result.returncode, 2)
            self.assertNotIn(b'"winner"', result.stdout)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "bad.json"
            for data in (
                b" " * 65537,
                b'{"answers":{}, "predictions":{}, "memory":[], "memory":[]}',
            ):
                path.write_bytes(data)
                result = invoke("adaptive", path=path)
                self.assertEqual(result.returncode, 2)
                self.assertFalse(result.stdout)
