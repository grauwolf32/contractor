"""Opt-in I1 report contract v2; historical report readers remain unchanged."""

from __future__ import annotations

import re
import sys
from pathlib import Path

GRAPH = Path(__file__).resolve().parents[1] / "graph_annotation_consumption"
sys.path.insert(0, str(GRAPH))
import study_scoring as prior  # noqa: E402 -- reuse the existing report structure owner

REVISION = "source-review-report@2"
CODE = re.compile(r"`([^`\r\n]+)`")
SOURCE = re.compile(r"source:([^:\r\n]+):(\d+)(?:-(\d+))?\Z")
UNMARKED_LOCATION = re.compile(r"[^:\r\n]+:\d+(?:-\d+)?\Z")


def parse_report(raw, study, source_zip):
    if study != "i1":
        raise ValueError("source-review-report@2 requires an I1 report")
    parsed = prior.parse_report(raw, study, source_zip)
    tree = prior.r.annotation_scorer.source_tree(source_zip)
    citations = []
    for code in CODE.findall(raw.decode("utf-8")):
        if code.startswith("source:"):
            match = SOURCE.fullmatch(code)
            if match is None:
                raise ValueError("source citation requires source:path:first-last")
            path, first, last = match.groups()
            start, end = int(first), int(last or first)
            valid = path in tree.text_files and 1 <= start <= end <= len(
                tree.text_files[path].splitlines()
            )
            citations.append({"path": path, "startLine": start, "endLine": end, "valid": valid})
        elif code.startswith("symbol:"):
            if not code.removeprefix("symbol:").strip():
                raise ValueError("symbol label requires a name")
        elif UNMARKED_LOCATION.fullmatch(code):
            raise ValueError("mark file locations with source: and symbol labels with symbol:")
    parsed.update(
        contract=REVISION,
        citations=citations,
        citationValid=bool(citations) and all(c["valid"] for c in citations),
    )
    return parsed
