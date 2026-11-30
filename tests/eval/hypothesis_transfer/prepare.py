"Prepare the finite fresh24-member transfer through existing native authoring."

import argparse
import importlib.util
from pathlib import Path

import harness_recipe as r

_spec = importlib.util.spec_from_file_location(
    "transfer_prepare_owner", r.ROOT.parent / "hypothesis_workflow/prepare.py"
)
_owner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_owner)
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--api", default="http://127.0.0.1:8080")
    for key in ["token-file", "folder", "trace-directory", "release-file"]:
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    _owner.prepare(
        args.api,
        args.token_file,
        args.folder,
        args.trace_directory,
        args.release_file,
        recipe=r,
        campaign="hypothesis-transfer-20261201",
        repetitions=2,
        seed=527006,
        scorer_name="hypothesis-transfer@1",
    )
