"""Freeze real-material transfer using the ordinary native authoring owner."""

import argparse
import importlib.util
from pathlib import Path

import harness_recipe as r
import materials

_spec = importlib.util.spec_from_file_location(
    "real_transfer_prepare", r.ROOT.parent / "hypothesis_workflow/prepare.py"
)
_owner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_owner)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--api", default="http://127.0.0.1:8080")
    for key in ["token-file", "folder", "trace-directory", "release-file", "playground"]:
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    r.MATERIALS = args.folder / "materials"
    materials.export(args.playground, r.MATERIALS)
    _owner.prepare(
        args.api,
        args.token_file,
        args.folder,
        args.trace_directory,
        args.release_file,
        recipe=r,
        campaign="hypothesis-real-transfer-20261201",
        repetitions=2,
        seed=529005,
        scorer_name="hypothesis-real-transfer@1",
    )
