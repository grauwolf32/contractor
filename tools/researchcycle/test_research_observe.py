"""Independent oracle for the shared Server observation vectors."""

import json
import unittest
from pathlib import Path

from documents import decode, fields, proposal
from experiment import canonical
from policy import Fact, Question
from strategies import Turn, select_action


def reference(proposals, decision, measurement):
    doc, rank = proposal(canonical(proposals))
    fields(decision, "schema strategy kind choice reason rank")
    fields(measurement, "schema id observed")
    if (
        measurement["schema"] != "contractor.research.measurement.v1"
        or type(measurement["observed"]) is not int
        or not 0 <= measurement["observed"] <= 1000000
        or measurement["id"] != decision["choice"]
        or decision["rank"] != rank
        or len(doc["observations"]) >= 8
    ):
        raise ValueError("invalid measurement or stale decision")
    facts = tuple(
        Fact(r["id"], r["observed"], tuple(r["predictions"]))
        for r in doc["observations"]
    )
    checks = tuple(
        Question(r["id"], r["id"], tuple(r["predictions"])) for r in doc["checks"]
    )
    turn = Turn(
        tuple(doc["hypotheses"]),
        facts,
        checks,
        tuple((r["id"], r["disagreements"]) for r in rank),
        (),
        1,
    )
    expected = select_action(decision["strategy"], turn, None)
    if (
        decision["schema"] != "contractor.research.decision.v1"
        or decision["kind"] != "observe"
        or expected != ("observe " + decision["choice"], decision["reason"])
    ):
        raise ValueError("invalid selection")
    selected = next(r for r in doc["checks"] if r["id"] == measurement["id"])
    doc["observations"].append(dict(selected, observed=measurement["observed"]))
    doc["checks"] = [r for r in doc["checks"] if r["id"] != measurement["id"]]
    return decode(canonical(doc))


class ResearchObservationTest(unittest.TestCase):
    def test_shared_observation_vectors(self):
        path = (
            Path(__file__).resolve().parents[2]
            / "api/testdata/research-observation.json"
        )
        cases = json.loads(path.read_text())
        self.assertGreaterEqual(len(cases), 15)
        for case in cases:
            with self.subTest(case=case["name"]):
                args = [case[k] for k in ("proposals", "decision", "measurement")]
                if case["expected"] is None:
                    with self.assertRaises((ValueError, KeyError)):
                        reference(*args)
                else:
                    self.assertEqual(reference(*args), case["expected"])
