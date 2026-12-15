"""Coverage regressions use the real Artifact page implementation, no live API."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

from fixtures import ROOT, digest
from observations import activation_observations, input_coverage, tool_observations

sys.path.insert(0, str(ROOT.parent / "context_compaction"))
from contractor_runtime.toolsets.common.artifact_read_cache import LineIndex
from contractor_runtime.toolsets.run_artifacts.tools import _bounded_lines
from validation_pilot import MAX_TRACE_BYTES, trace_spans


class ObservationTests(unittest.TestCase):
    def test_current_compaction_operation_and_later_work_are_required(self):
        source = {"namespace": "inputs", "name": "source", "revision": "source-r1"}

        def span(name, start, end, values):
            return {
                "name": name,
                "spanId": str(start),
                "startTimeUnixNano": str(start),
                "endTimeUnixNano": str(end),
                "status": {"code": "STATUS_CODE_OK"},
                "attributes": [
                    {"key": key, "value": {"stringValue": value}}
                    for key, value in values.items()
                ],
            }

        boundary = span(
            "contractor.worker.error", 10, 20, {"operation.kind": "context_compaction"}
        )
        read = span(
            "contractor.worker.tool",
            21,
            22,
            {
                "tool.name": "read_input",
                "contractor.output": json.dumps({"artifact": source, "startLine": 8}),
            },
        )
        observe = lambda rows, **kw: activation_observations(
            rows, "passthrough-compaction", source, coverage_complete=True, **kw
        )
        self.assertTrue(observe([boundary, read])["proved"])
        self.assertFalse(observe([boundary])["proved"])
        self.assertIsNone(
            activation_observations(
                [], "passthrough-compaction", source, coverage_complete=False
            )["proved"]
        )
        # An attractive span name alone does not establish the native operation.
        boundary["attributes"] = []
        boundary["name"] = "contractor.worker.context_compaction"
        self.assertFalse(observe([boundary, read])["proved"])

    def test_summary_requires_trusted_result_dispatch_and_later_publication(self):
        source = {"namespace": "inputs", "name": "source", "revision": "source-r1"}
        builder = {"namespace": "builder", "name": "result", "revision": "builder-r1"}

        def span(name, start, end, values):
            return {
                "name": name,
                "spanId": str(start),
                "startTimeUnixNano": str(start),
                "endTimeUnixNano": str(end),
                "status": {"code": "STATUS_CODE_OK"},
                "attributes": [
                    {"key": key, "value": {"stringValue": value}}
                    for key, value in values.items()
                ],
            }

        summary = span(
            "contractor.worker.model", 10, 20, {"model.alias": "role/summarizer-model"}
        )
        planner = span(
            "contractor.planner.model",
            21,
            22,
            {
                "gen_ai.input.messages": json.dumps(
                    [
                        {
                            "role": "tool",
                            "parts": [
                                {
                                    "type": "tool_call_response",
                                    "response": {"result": {"summarized": True}},
                                }
                            ],
                        }
                    ]
                )
            },
        )
        dispatch = span("contractor.planner.worker", 23, 40, {})
        write = span(
            "contractor.worker.tool",
            25,
            26,
            {
                "tool.name": "write_text_artifact",
                "contractor.output": json.dumps({"artifact": builder}),
            },
        )
        rows = [summary, planner, dispatch, write]
        args = {"coverage_complete": True, "published_builder_ref": builder}
        self.assertTrue(
            activation_observations(rows, "streamline-summary", source, **args)[
                "proved"
            ]
        )
        self.assertFalse(
            activation_observations(
                rows, "streamline-summary", source, coverage_complete=True
            )["proved"]
        )
        self.assertFalse(
            activation_observations(
                [summary, dispatch, write], "streamline-summary", source, **args
            )["proved"]
        )
        self.assertFalse(
            activation_observations(
                [summary, planner, write], "streamline-summary", source, **args
            )["proved"]
        )

    def test_fresh_invocations_cover_the_same_pinned_lines(self):
        raw = b"header\nflow-one\nflow-two\nend"
        reads = [
            {
                "nextOffset": 3,
                "startLine": 1,
                "endLine": 2,
                "partialLine": False,
                "text": "header\nflow-one\n",
            },
            {
                "nextOffset": None,
                "startLine": 3,
                "endLine": 4,
                "partialLine": False,
                "text": "flow-two\nend",
            },
        ]
        self.assertIsNone(input_coverage(reads, digest(raw), None))
        self.assertTrue(input_coverage(reads, digest(raw), raw))
        self.assertFalse(input_coverage(reads[:1], digest(raw), raw))
        reads[1]["text"] = "foreign data"
        self.assertIsNone(input_coverage(reads, digest(raw), raw))

    def test_split_pages_prove_coverage_within_lines(self):
        raw = (("first\n" + "x" * 200000 + "\nlast") * 4).encode()
        index = LineIndex(raw)
        line, offset, reads = 1, 0, []
        for _ in range(32):
            window = _bounded_lines(
                raw, index, start_line=line, max_lines=400, line_offset=offset
            )
            terminal = not window.partial_line and window.end_line == index.total_lines
            reads.append(
                {
                    "line_offset": offset,
                    "endLine": window.end_line,
                    "partialLine": window.partial_line,
                    "nextOffset": None if terminal else window.next_start_line,
                    "nextLineOffset": None if terminal else window.next_line_offset,
                    "startLine": line,
                    "text": window.text,
                }
            )
            if terminal:
                break
            line, offset = window.next_start_line, window.next_line_offset
        else:
            self.fail("real reader did not terminate within test bound")
        self.assertTrue(input_coverage(reads[::-1], digest(raw), raw))
        self.assertFalse(input_coverage(reads[:1] + reads[2:], digest(raw), raw))
        self.assertFalse(input_coverage(reads[:-1], digest(raw), raw))
        self.assertIsNone(input_coverage(reads, digest(raw + b"foreign"), raw))
        self.assertIsNone(
            input_coverage(reads + [{**reads[0], "text": "changed"}], digest(raw), raw)
        )
        self.assertIsNone(input_coverage(reads, None, raw))
        self.assertIsNone(input_coverage(reads * 1025, digest(raw), raw))

    def test_effect_scope_and_input_coverage_are_separate_with_honest_gaps(self):
        source = {"namespace": "inputs", "name": "source", "revision": "r1"}
        result = {
            "artifact": source,
            "nextOffset": 2,
            "endLine": 1,
            "startLine": 1,
            "text": "partial\n",
        }
        span = {
            "name": "contractor.worker.tool",
            "status": {"code": "STATUS_CODE_OK"},
            "attributes": [
                {"key": "tool.name", "value": {"stringValue": "read_artifact"}},
                {
                    "key": "contractor.input",
                    "value": {
                        "stringValue": json.dumps(
                            {"namespace": "inputs", "name": "source"}
                        )
                    },
                },
                {
                    "key": "contractor.output",
                    "value": {"stringValue": json.dumps(result)},
                },
            ],
        }
        args = {
            "reports_complete": True,
            "recorded_tool_calls": 1,
            "expected_source_sha256": digest(b"partial\nbut longer"),
            "expected_source_bytes": b"partial\nbut longer",
        }
        observed = tool_observations([span], source, **args)
        self.assertEqual(observed["mutations"], 0)
        self.assertFalse(observed["inputCoverage"])
        span["attributes"][0]["value"]["stringValue"] = "read_input"
        span["attributes"][1]["value"]["stringValue"] = json.dumps({"name": "source"})
        self.assertEqual(tool_observations([span], source, **args), observed)
        span["attributes"][1]["value"]["stringValue"] = json.dumps(
            {"name": "source", "line_offset": 1}
        )
        self.assertIsNone(tool_observations([span], source, **args)["inputCoverage"])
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
