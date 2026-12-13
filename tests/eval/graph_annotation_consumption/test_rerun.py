import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import prompt_candidates as candidate
import study_configs as original
import study_live as live
import study_protocol as protocol
import study_recipe as r


class RerunContractTests(unittest.TestCase):
    def test_trace_presence_never_substitutes_for_native_delivery_or_tool_coverage(self):
        diagnostic = {
            "logicalAgent": "analyst",
            "status": "available",
            "complete": True,
            "adapters": [
                {
                    "ref": "otlp-http@1",
                    "flushAttempted": True,
                    "flushSucceeded": True,
                    "droppedSpans": {"cancelled": "0"},
                }
            ],
        }
        call = {"tool": "grep", "toolTruncated": False}

        class Client:
            def request(self, method, path):
                self_test.assertEqual(method, "GET")
                if "/runtime-diagnostics?" in path:
                    return {
                        "status": "available",
                        "items": [diagnostic],
                        "page": {"hasMore": False},
                    }
                return {
                    "status": "available",
                    "complete": True,
                    "items": [call],
                    "page": {"hasMore": False},
                }

        self_test = self
        run = {"runId": "run-probe", "attempts": [{"stageExecutionId": "stage-probe"}]}
        span = {
            "name": "contractor.worker.tool",
            "attributes": [{"key": "tool.name", "value": {"stringValue": "grep"}}],
        }

        def capture(spans):
            with patch.object(live.owner.traces, "trace_spans", return_value=spans):
                return live.capture_debug(Client(), {"traceDirectory": "/unused"}, run)[0]

        observed = capture([span])
        self.assertTrue(observed["deliveryVerified"])
        self.assertFalse(observed["completeSDKCapture"])
        self.assertEqual(observed["nativeDroppedSpans"], 0)
        adapter = diagnostic["adapters"][0]
        # The original missing Go capture had a finalized, complete report but
        # flush_timeout and55cancelled spans. Presence alone cannot clear it.
        adapter.update(flushSucceeded=False, lastErrorCode="flush_timeout")
        adapter["droppedSpans"]["cancelled"] = "55"
        failed = capture([span])
        self.assertFalse(failed["deliveryVerified"])
        self.assertEqual(failed["nativeDroppedSpans"], 55)
        adapter.update(flushSucceeded=True, droppedSpans={"cancelled": "0"})
        self.assertFalse(capture([])["deliveryVerified"])
        self.assertFalse(capture([span, span])["deliveryVerified"])
        del adapter["droppedSpans"]
        self.assertIsNone(capture([span])["nativeDroppedSpans"])
        with patch.object(
            live.owner.traces, "trace_spans", side_effect=ValueError("collector gap")
        ):
            gap = live.capture_debug(Client(), {"traceDirectory": "/unused"}, run)[0]
        self.assertEqual(gap["gap"], "collector gap")
        self.assertFalse(gap["deliveryVerified"])

    def test_candidate_is_append_only_and_retains_actual_comparison(self):
        before = original.definitions({"model": "unchanged"})
        after = candidate.definitions({"model": "unchanged"})
        self.assertEqual(len(after), 9)
        self.assertFalse(set(after) & set(before))
        for name, value in after.items():
            if isinstance(value, str):
                self.assertNotRegex(value, r"\{[A-Za-z_][A-Za-z0-9_]*\}")
                for case in r.I1_EXPECTED.values():
                    for path in case["paths"]:
                        self.assertNotIn(path, value)
                for claims in r.CLAIMS.values():
                    for _, text, _ in claims:
                        self.assertNotIn(text, value)
                continue
            self.assertEqual(value["metadata"]["version"], "2")
            old = before[name.removesuffix("_v2.yaml") + ".yaml"]
            a = copy.deepcopy(value)
            a["metadata"]["version"] = "1"
            if name.startswith("agent-templates/"):
                a["spec"]["instructions"]["ref"] = a["spec"]["instructions"]["ref"].replace(
                    "-v2.md", "-v1.md"
                )
            else:
                stage = a["spec"]["stages"]["review"]
                stage["agents"]["analyst"]["template"] = (
                    stage["agents"]["analyst"]["template"].removesuffix("@2") + "@1"
                )
            self.assertEqual(a, old)
        self.assertIn("regex=true", candidate.SEARCH_GUIDANCE)
        self.assertIn("regex=false", candidate.SEARCH_GUIDANCE)
        self.assertEqual(
            protocol.selectors("i1"),
            {"control": "eval-i1-graph@2", "candidate": "eval-i1-shallow@2"},
        )

    def test_campaign_identity_is_explicit_bounded_and_separate(self):
        self.assertEqual(protocol.identity("i1-m1-r2-20261129", "i1"), "i1-m1-r2-20261129-i1")
        for value in ["", "../old", "X", "x" * 65, None]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                protocol.identity(value, "i1")
        with self.assertRaises(ValueError):
            protocol.identity("r2", "unknown")
        with self.assertRaisesRegex(ValueError, "historical"):
            live.verify(None, {"schemaVersion": "source-graph-annotations-live/v1"})

    def test_native_projection_wait_retries_reads_only_and_is_deadline_bounded(self):
        now = [0]
        reads = []

        class Client:
            def pages(self, path):
                reads.append(path)
                if len(reads) < 3:
                    raise live.h.Rejected("API rejected request: 409")
                return [{}] * 12

        protocol.await_comparison_views(
            Client(), "new", clock=lambda: now[0], pause=lambda n: now.__setitem__(0, now[0] + n)
        )
        self.assertEqual(len(reads), 3)
        self.assertTrue(all(p.endswith("/pairs") for p in reads))

        class RejectedClient:
            def pages(self, path):
                raise live.h.Rejected("API rejected request: 409")

        with self.assertRaises(live.h.Rejected):
            protocol.await_comparison_views(
                RejectedClient(),
                "new",
                clock=lambda: now[0],
                pause=lambda n: now.__setitem__(0, now[0] + 91),
            )

    def test_original_oracle_and_material_drift_fail_before_mutations(self):
        cases = {
            "case": {
                "parameters": {"target": "GET:/neutral"},
                "programArchive": b"program",
                "inputs": {"source": ("application/zip", b"archive")},
            }
        }
        truth = {"case": {"risk": "private"}}
        producers = []
        rubric = {"rule": "same"}
        baseline = {
            "study": "i1",
            "rubric": rubric,
            "cases": {
                "case": {
                    "parameters": cases["case"]["parameters"],
                    "programSHA256": r.digest(b"program"),
                    "inputs": {"source": {"sha256": r.digest(b"archive")}},
                }
            },
            "truthSHA256": r.digest(r.encoded(truth)),
            "producerLibrarySHA256": r.digest(r.encoded(producers)),
        }
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "manifest.json").write_text(json.dumps(baseline))
            protocol.verify_original_corpus(folder, "i1", cases, truth, producers, rubric)
            for field in ["parameters", "programArchive", "inputs"]:
                changed = copy.deepcopy(cases)
                changed["case"][field] = (
                    {"target": "other"}
                    if field == "parameters"
                    else b"other"
                    if field == "programArchive"
                    else {"source": ("application/zip", b"other")}
                )
                with self.subTest(field=field), self.assertRaises(ValueError):
                    protocol.verify_original_corpus(folder, "i1", changed, truth, producers, rubric)
            with self.assertRaises(ValueError):
                protocol.verify_original_corpus(
                    folder, "i1", cases, {"changed": True}, producers, rubric
                )
            with self.assertRaises(ValueError):
                protocol.verify_original_corpus(
                    folder, "i1", cases, truth, [{"other": True}], rubric
                )


if __name__ == "__main__":
    unittest.main()
