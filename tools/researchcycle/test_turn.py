"""A real bounded text measurement, exact prepared inputs and replay."""

import copy
import itertools
import tempfile
import unittest
from pathlib import Path

from documents import MAX_BYTES, encoded_proposal, proposal
from experiment import canonical, digest
from propose import build
from turn import advance, execute


def decision(doc, choice=None):
    _, rank = proposal(canonical(doc))
    return canonical(
        dict(
            schema="contractor.research.decision.v1",
            strategy="adaptive",
            kind="observe" if choice else "stop",
            rank=rank,
            reason="separate_contenders" if choice else "exhausted",
            **({"choice": choice} if choice else {}),
        )
    )


class TurnTest(unittest.TestCase):
    def setUp(self):
        self.doc = build(
            ["extra_join-tail_drop-head_drop", "ALN:201", "ETL:210", "ILL:311"]
        )
        self.calls = []

    def measure(self, op, left, right):
        self.calls.append((op, left, right))
        return left + right

    def test_pins_predictions_and_preserves_every_prior_row(self):
        raw, row = advance(canonical(self.doc), decision(self.doc, "ALN"), self.measure)
        next_doc, _ = proposal(raw)
        self.assertEqual(row["observed"], 1)
        self.assertEqual(row["predictions"], [2, 0, 1])
        self.assertEqual(next_doc["checks"], self.doc["checks"][1:])
        raw2, _ = advance(raw, decision(next_doc, "ETL"), self.measure)
        self.assertEqual(
            proposal(raw2)[0]["observations"][0], next_doc["observations"][0]
        )
        self.assertEqual(len(self.calls), 2)

    def test_stop_and_bad_decisions_never_measure(self):
        exhausted = dict(self.doc, checks=[])
        self.assertEqual(
            advance(canonical(exhausted), decision(exhausted), self.measure)[1]["kind"],
            "stop",
        )
        for change in (
            {"choice": "ANN"},
            {"choice": "ALN", "rank": []},
            {"schema": "old"},
            {"extra": 1},
            {"kind": "accept"},
        ):
            import json

            bad = dict(json.loads(decision(self.doc, "ALN")), **change)
            with self.assertRaises(ValueError):
                advance(canonical(self.doc), canonical(bad), self.measure)
        with self.assertRaises(ValueError):
            advance(canonical(self.doc), decision(exhausted), self.measure)
        self.assertEqual(self.calls, [])

    def test_strict_documents_and_maximums(self):
        raw = canonical(self.doc)
        padded = raw + b" " * (MAX_BYTES - len(raw))
        self.assertEqual(proposal(padded)[0], self.doc)
        for bad in (padded + b" ", b'{"schema":1,"schema":2}', b"null", raw + b"{}"):
            with self.assertRaises(ValueError):
                advance(bad, decision(self.doc, "ALN"), self.measure)
        codes = list(map("".join, itertools.product("AEI", "NTLRW", "NTLRW")))
        maximum = {
            "schema": self.doc["schema"],
            "hypotheses": ["A", "B", "C", "D"],
            "observations": [
                {"id": k, "predictions": [0, 1, 2, 3], "observed": 0} for k in codes[:8]
            ],
            "checks": [{"id": k, "predictions": [0, 1, 2, 3]} for k in codes[8:24]],
        }
        encoded_proposal(maximum)
        with self.assertRaises(ValueError):
            advance(canonical(maximum), decision(maximum, codes[8]), self.measure)
        self.assertEqual(self.calls, [])
        for transform in (
            lambda d: d.update(hypotheses=None),
            lambda d: d["checks"][0].update(predictions=[True, 0, 1]),
            lambda d: d["checks"][0].update(id="ALN\n"),
        ):
            bad = copy.deepcopy(self.doc)
            transform(bad)
            with self.assertRaises(ValueError):
                proposal(canonical(bad))

    def test_prepared_manifest_replay_and_changed_binding(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            (root / "handoff/artifacts").mkdir(parents=True)
            entries = {}
            for name, namespace, raw in [
                ("proposals", "producer", canonical(self.doc)),
                ("decision", "select1", decision(self.doc, "ALN")),
            ]:
                (root / "handoff/artifacts" / name).write_bytes(raw)
                entries[name] = {
                    "ref": {
                        "namespace": namespace,
                        "name": name,
                        "revision": "exact-rev",
                    },
                    "mediaType": "application/json",
                    "sizeBytes": len(raw),
                    "digest": "sha256:" + digest(raw),
                }
            manifest = {
                "schema": "contractor.artifact-manifest.v1",
                "runId": "owned-run",
                "entries": entries,
            }
            (root / "handoff/manifest.json").write_bytes(canonical(manifest))
            first = execute(root, 1, self.measure)
            saved = (root / "measurement.json").read_bytes()
            self.assertEqual(execute(root, 1, self.measure), first)
            self.assertEqual((root / "measurement.json").read_bytes(), saved)
            # Re-execution is pure, and never appends a second observation.
            self.assertEqual(
                len(
                    proposal((root / "proposals.json").read_bytes())[0]["observations"]
                ),
                1,
            )
            entries["decision"]["ref"]["namespace"] = "select2"
            (root / "handoff/manifest.json").write_bytes(canonical(manifest))
            with self.assertRaises(ValueError):
                execute(root, 1, self.measure)
            self.assertEqual((root / "measurement.json").read_bytes(), saved)
