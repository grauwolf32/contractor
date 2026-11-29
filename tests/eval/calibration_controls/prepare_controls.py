"""Freeze A/A source twins with the existing public authoring owner."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import corpus
import live_controls as live
from study_prepare import prepare

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default="http://127.0.0.1:8080")
    for name in ["folder", "token-file", "playground", "demo", "trace-directory"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--debug-label", default="planner-worker-stress-debug")
    args = parser.parse_args()
    args.study = "calibration"
    args.producers = Path(".")
    os.umask(0o077)
    prepare(
        args,
        materialize=corpus.materials,
        implementation_digest=corpus.implementation_digest,
        selectors_override={"control": "eval-i1-graph@2", "candidate": "eval-i1-graph@2"},
        expected=96,
        repetitions_override=1,
        seed_override=511001,
        key_prefix="v512-r2",
        source_prefix="calibration-controls",
        project_name="Source review calibration and negative controls",
        scorer_name="targeted-source-control@2",
        allowed_differences=[],
        rubric=corpus.RUBRIC,
        verify_manifest=live.verify,
        wall_ms=21600000,
        max_known_tokens=60000000,
        runtime_label=args.debug_label,
        receipts_file="patch-receipts.json",
        receipts_key="patchReceiptsSHA256",
    )
