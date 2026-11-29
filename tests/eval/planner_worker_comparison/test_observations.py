"""Coverage regressions use the real Artifact page implementation, no live API."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

from fixtures import ROOT, digest
from observations import input_coverage, tool_observations

sys.path.insert(0, str(ROOT.parent / "context_compaction"))
from contractor_runtime.toolsets.common.artifact_read_cache import LineIndex
from contractor_runtime.toolsets.run_artifacts.tools import _bounded_lines
from validation_pilot import MAX_TRACE_BYTES, trace_spans


class ObservationTests(unittest.TestCase):
    def test_fresh_invocations_prove_same_pinned_line_coverage_with_new_cursors(self):
        raw = b"header\nflow-one\nflow-two\nend"
        reads = [
            {
                "readCursor": "old-owner",
                "nextCursor": "old-owner-next",
                "startLine": 1,
                "endLine": 2,
                "partialLine": False,
                "text": "header\nflow-one\n",
            },
            {
                "readCursor": "fresh-owner",
                "nextCursor": None,
                "startLine": 3,
                "endLine": 4,
                "partialLine": False,
                "text": "flow-two\nend",
            },
        ]
        self.assertFalse(input_coverage(reads, digest(raw)))
        self.assertTrue(input_coverage(reads, digest(raw), raw))
        self.assertFalse(input_coverage(reads[:1], digest(raw), raw))
        reads[1]["text"] = "foreign data"
        self.assertIsNone(input_coverage(reads, digest(raw), raw))

    def test_real_artifact_pages_prove_coverage_without_decoding_cursors(self):
        raw = (("first\n" + "x" * 200000 + "\nlast") * 4).encode()
        index = LineIndex(raw)
        line, offset, reads = 1, 0, []
        for page in range(32):
            window = _bounded_lines(
                raw, index, start_line=line, max_lines=400, line_offset=offset
            )
            terminal = not window.partial_line and window.end_line == index.total_lines
            reads.append(
                {
                    "readCursor": f"opaque-{page}",
                    "nextCursor": None if terminal else f"opaque-{page + 1}",
                    "startLine": line,
                    "text": window.text,
                }
            )
            if terminal:
                break
            line, offset = window.next_start_line, window.next_line_offset
        else:
            self.fail("real reader did not terminate within test bound")
        self.assertTrue(input_coverage(reads, digest(raw)))
        self.assertFalse(input_coverage(reads[:-1], digest(raw)))
        self.assertFalse(input_coverage(reads, digest(raw + b"foreign")))
        self.assertIsNone(
            input_coverage(reads + [{**reads[0], "text": "changed"}], digest(raw))
        )
        self.assertIsNone(input_coverage(reads, None))
        self.assertIsNone(input_coverage(reads * 1025, digest(raw)))

    def test_effect_scope_and_input_coverage_are_separate_with_honest_gaps(self):
        source = {"namespace": "inputs", "name": "source", "revision": "r1"}
        result = {
            "artifact": source,
            "readCursor": "opaque",
            "nextCursor": "unread",
            "startLine": 1,
            "text": "partial",
        }
        span = {
            "name": "contractor.worker.tool",
            "status": {"code": "STATUS_CODE_OK"},
            "attributes": [
                {"key": "tool.name", "value": {"stringValue": "read_artifact"}},
                {
                    "key": "contractor.output",
                    "value": {"stringValue": json.dumps(result)},
                },
            ],
        }
        args = {
            "reports_complete": True,
            "recorded_tool_calls": 1,
            "expected_source_sha256": digest(b"partial but longer"),
        }
        observed = tool_observations([span], source, **args)
        self.assertEqual(observed["mutations"], 0)
        self.assertFalse(observed["inputCoverage"])
        self.assertIsNone(
            tool_observations([span], source, **{**args, "reports_complete": False})
        )
        self.assertIsNone(
            tool_observations([span], source, **{**args, "recorded_tool_calls": 2})
        )
        span["attributes"].append(
            {"key": "content.truncated", "value": {"boolValue": True}}
        )
        self.assertIsNone(tool_observations([span], source, **args))

    def test_trace_limit_is_explicit_bounded_and_keeps_prior_default(self):
        self.assertEqual(MAX_TRACE_BYTES, 16 * 1024 * 1024)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "traces/run-test/one.json"
            path.parent.mkdir(parents=True)
            document = {
                "padding": "x" * (17 * 1024 * 1024),
                "resourceSpans": [
                    {
                        "resource": {
                            "attributes": [
                                {
                                    "key": "contractor.run.id",
                                    "value": {"stringValue": "run-test"},
                                },
                                {
                                    "key": "contractor.stage_execution.id",
                                    "value": {"stringValue": "stage-test"},
                                },
                            ]
                        },
                        "scopeSpans": [
                            {"spans": [{"traceId": "t", "spanId": "s", "name": "test"}]}
                        ],
                    }
                ],
            }
            path.write_text(json.dumps(document))
            with self.assertRaisesRegex(ValueError, "trace bound"):
                trace_spans(root, "run-test", {"stage-test"})
            self.assertEqual(
                len(
                    trace_spans(
                        root, "run-test", {"stage-test"}, max_bytes=128 * 1024 * 1024
                    )
                ),
                1,
            )
            with self.assertRaisesRegex(ValueError, "byte bound"):
                trace_spans(
                    root, "run-test", {"stage-test"}, max_bytes=129 * 1024 * 1024
                )
            (root / "collector-gap").touch()
            with self.assertRaisesRegex(ValueError, "coverage unavailable"):
                trace_spans(
                    root, "run-test", {"stage-test"}, max_bytes=128 * 1024 * 1024
                )


if __name__ == "__main__":
    unittest.main()
