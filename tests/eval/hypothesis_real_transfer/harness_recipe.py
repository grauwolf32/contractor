"""Existing grounded-v2/control on heterogeneous real upstream app selections."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
_spec = importlib.util.spec_from_file_location(
    "real_transfer_prior_recipe", ROOT.parent / "hypothesis_workflow/harness_recipe.py"
)
prior = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prior)
digest, encoded, decode = prior.digest, prior.encoded, prior.decode
review_summary, OBJECTIVE = prior.review_summary, prior.OBJECTIVE
CASES = {
    project + "-" + mode: []
    for project in ["community", "bookstore", "smallweb"]
    for mode in ["source", "docs"]
}
VARIANTS = {"control": "1", "candidate": "2"}
EXPECTED, CONCURRENCY = 24, 8
MATERIALS = ROOT / "materials"


def bundle(case):
    if case not in CASES:
        raise ValueError("unknown real transfer case")
    raw = (MATERIALS / (case + ".txt")).read_bytes()
    if not 0 < len(raw) <= 65536:
        raise ValueError("existing material bound")
    return raw


def source_pins():
    result = {case: {"sha256": digest(bundle(case)), "bytes": len(bundle(case))} for case in CASES}
    provenance = MATERIALS / "provenance.json"
    result["provenance"] = {
        "sha256": digest(provenance.read_bytes()),
        "bytes": provenance.stat().st_size,
    }
    return result


def verify_documents():
    for case in CASES:
        bundle(case)
    provenance = json.loads((MATERIALS / "provenance.json").read_text())
    if set(provenance) != {"community", "bookstore", "smallweb"}:
        raise ValueError("real project denominator drift")
    return {"projects": 3, "sourceStrata": 2, "expected": EXPECTED}


def implementation_digest():
    files = sorted(p for p in ROOT.glob("*.py") if not p.name.startswith("test_"))
    for folder in [
        "hypothesis_workflow",
        "hypothesis_harness",
        "hypothesis_materials",
        "context_compaction",
    ]:
        files += sorted(
            p for p in (ROOT.parent / folder).glob("*.py") if not p.name.startswith("test_")
        )
    files += [ROOT.parent / "hypothesis_materials/rubric.json"]
    return digest(encoded({str(p.relative_to(REPO)): digest(p.read_bytes()) for p in files}))
