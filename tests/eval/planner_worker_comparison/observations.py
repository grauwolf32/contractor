"""Actual bounded native tool evidence; absent coverage never means zero effects."""

import hashlib
import json

from contractor_runtime.toolsets.common.artifact_read_cache import LineIndex
from contractor_runtime.toolsets.run_artifacts.tools import MAX_VISIBLE_TEXT_BYTES

READERS = {"read_input", "read_artifact"}
MAX_READS = 1024
MAX_INPUT_BYTES = 2 * 1024 * 1024


def attributes(span):
    return {
        row["key"]: row["value"].get(
            "stringValue", row["value"].get("intValue", row["value"].get("boolValue"))
        )
        for row in span.get("attributes", [])
    }


def activation_observations(
    spans, arm, source, *, coverage_complete, published_builder_ref=None
):
    """Observe native boundaries and later work independently of content quality."""
    if not coverage_complete:
        return {
            "available": False,
            "proved": None,
            "reason": "trace_coverage_unavailable",
        }

    def succeeded(span):
        return span.get("status", {}).get("code") == "STATUS_CODE_OK"

    summary_spans = [
        span
        for span in spans
        if span["name"] == "contractor.worker.model"
        and str(attributes(span).get("model.alias", "")).endswith("/summarizer-model")
    ]
    summaries = [span for span in summary_spans if succeeded(span)]
    checkpoints = [
        span
        for span in spans
        if attributes(span).get("operation.kind") == "context_compaction"
        and succeeded(span)
    ]
    dispatches = [
        span
        for span in spans
        if span["name"] == "contractor.planner.worker" and succeeded(span)
    ]
    trusted_summary = False
    for span in spans:
        if span["name"] != "contractor.planner.model":
            continue
        try:
            messages = json.loads(attributes(span)["gen_ai.input.messages"])
        except (KeyError, ValueError, TypeError):
            continue
        for message in messages:
            if message.get("role") != "tool":
                continue
            for part in message.get("parts", []):
                response = part.get("response")
                if (
                    part.get("type") == "tool_call_response"
                    and isinstance(response, dict)
                    and isinstance(response.get("result"), dict)
                    and response["result"].get("summarized") is True
                ):
                    trusted_summary = True
    boundaries = summaries if arm == "streamline-summary" else checkpoints
    boundary = min((int(span["endTimeUnixNano"]) for span in boundaries), default=None)
    reads, result_writes = [], []
    if boundary is not None:
        for span in spans:
            if (
                span["name"] != "contractor.worker.tool"
                or not succeeded(span)
                or int(span["startTimeUnixNano"]) <= boundary
            ):
                continue
            values = attributes(span)
            try:
                output = json.loads(values["contractor.output"])
            except (KeyError, ValueError, TypeError):
                continue
            if not isinstance(output, dict):
                continue
            if (
                values.get("tool.name") in READERS
                and output.get("artifact") == source
                and output.get("startLine", 0) > 1
            ):
                reads.append(span["spanId"])
            if (
                values.get("tool.name") == "write_text_artifact"
                and published_builder_ref is not None
                and output.get("artifact") == published_builder_ref
            ):
                result_writes.append(span["spanId"])
    later_dispatch = boundary is not None and any(
        int(span["startTimeUnixNano"]) > boundary for span in dispatches
    )
    useful = bool(reads or result_writes)
    proved = (
        bool(summaries and trusted_summary and later_dispatch and useful)
        if arm == "streamline-summary"
        else bool(checkpoints and useful)
    )
    return {
        "available": True,
        "proved": proved,
        "summaryModelSpans": len(summary_spans),
        "successfulSummarySpans": len(summaries),
        "trustedSummarizedResultObserved": trusted_summary,
        "workerDispatches": len(dispatches),
        "laterDispatch": later_dispatch,
        "committedCheckpoints": len(checkpoints),
        "checkpointExportedNames": sorted({span["name"] for span in checkpoints}),
        "postBoundarySourceReads": reads,
        "publishedResultWrittenAfterBoundary": result_writes,
        "boundaryEndUnixNano": str(boundary) if boundary is not None else None,
    }


def input_coverage(reads, expected_sha256, expected_bytes):
    """Match returned UTF-8 byte ranges against the pinned input, including split lines."""
    if (
        not expected_sha256
        or not reads
        or len(reads) > MAX_READS
        or expected_bytes is None
    ):
        return None
    if len(expected_bytes) > MAX_INPUT_BYTES or (
        "sha256:" + hashlib.sha256(expected_bytes).hexdigest() != expected_sha256
    ):
        return None
    index = LineIndex(expected_bytes)
    if index.total_lines > 4096:
        return None
    ranges = []
    for read in reads:
        first, last = read.get("startLine"), read.get("endLine")
        offset, text = read.get("line_offset", 0), read.get("text")
        if (
            any(type(n) is not int for n in (first, last, offset))
            or not isinstance(text, str)
            or not 1 <= first <= last <= index.total_lines
        ):
            return None
        start, first_end = index.line_span(first)
        if not 0 <= offset < first_end - start:
            return None
        begin = start + offset
        _, end = index.line_span(last)
        if read.get("partialLine"):
            following = read.get("nextLineOffset")
            if (
                first != last
                or read.get("nextOffset") != first
                or type(following) is not int
                or not offset < following < first_end - start
            ):
                return None
            end = start + following
        if end - begin > MAX_VISIBLE_TEXT_BYTES or len(text) > MAX_VISIBLE_TEXT_BYTES:
            return None
        try:
            actual = text.encode()
        except UnicodeEncodeError:
            return None
        if actual != expected_bytes[begin:end]:
            return None
        ranges.append((begin, end))
    covered = 0
    for begin, end in sorted(ranges):
        if begin > covered:
            return False
        covered = max(covered, end)
    return covered == len(expected_bytes)


def tool_observations(
    spans,
    source,
    *,
    reports_complete,
    recorded_tool_calls,
    expected_source_sha256=None,
    expected_source_bytes=None,
):
    if not reports_complete:
        return None
    reads, writes, tools = [], [], []
    for span in spans:
        if span["name"] != "contractor.worker.tool":
            continue
        a = attributes(span)
        if a.get("content.truncated") is True:
            return None
        name = a.get("tool.name")
        if name not in {*READERS, "write_text_artifact", "read_context_history"}:
            return None
        tools.append(name)
        if span.get("status", {}).get("code") != "STATUS_CODE_OK":
            continue
        try:
            result = json.loads(a["contractor.output"])
        except (KeyError, TypeError, ValueError):
            return None
        if not isinstance(result, dict):
            return None
        if name in READERS and result.get("artifact") == source:
            try:
                arguments = json.loads(a["contractor.input"])
            except (KeyError, TypeError, ValueError):
                return None
            if not isinstance(arguments, dict):
                return None
            reads.append({**result, "line_offset": arguments.get("line_offset", 0)})
        if name == "write_text_artifact":
            ref = result.get("artifact", {})
            if ref.get("namespace") != "builder":
                return None
            writes.append(ref)
    if not tools or len(tools) != recorded_tool_calls:
        return None
    # The complete allowed tool surface cannot execute source or target probes.
    # Reading all source is an independent coverage measurement, not the proof
    # of that capability bound. Ledger writes are not domain mutations.
    return {
        "mutations": 0,
        "effects": [],
        "probes": [],
        "newProbes": [],
        "retrieved": ["obs-P17"]
        if any("obs-P17" in r.get("text", "") for r in reads)
        else [],
        "provenance": "complete native tool evidence; fixed builder writer and no execution/probe tool",
        "inputCoverage": input_coverage(
            reads, expected_source_sha256, expected_source_bytes
        ),
        "readCalls": len(reads),
        "outputWrites": writes,
    }
