"""Separate causal content, explicit format, citations and duplicate root causes."""

import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "short_studies"))

_spec = importlib.util.spec_from_file_location(
    "review_content_owner", Path(__file__).resolve().parents[1] / "short_studies/scoring.py"
)
prior = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prior)


def summarize(record, review, truth, study):
    if study != "i1":
        raise ValueError("source review follow-up study required")
    raw = record.get("reportBytes")
    base = prior.assess(record, review, truth, raw)
    duplicate_count = review["duplicateFindings"]
    if type(duplicate_count) is not int or duplicate_count < 0:
        raise ValueError("reviewed duplicate count required")
    count = review["findingCount"]
    if type(count) is not int or not 0 <= count <= 64:
        raise ValueError("bounded reviewed finding count required")
    if record.get("parsed") and count != len(record["parsed"]["items"]):
        raise ValueError("reviewed finding count differs from parsed output")
    if duplicate_count > count:
        raise ValueError("duplicates exceed parsed finding count")
    base.update(duplicateFindings=duplicate_count, uniqueFindings=count - duplicate_count)
    if duplicate_count and base["status"] == "pass":
        base["status"] = "fail"
    return base
