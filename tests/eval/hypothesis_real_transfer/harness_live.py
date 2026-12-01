"""Reuse ordinary Audit dispatch, collection, receipts, publication and limits."""

import importlib.util
import sys
from pathlib import Path

import harness_recipe as r

_spec = importlib.util.spec_from_file_location(
    "real_transfer_workflow_consumer", r.ROOT.parent / "hypothesis_workflow/harness_live.py"
)
_owner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_owner)
h, save = _owner.h, _owner.save
verify_remote, run, publish = _owner.verify_remote, _owner.run, _owner.publish
if __name__ == "__main__":
    if "--manifest" in sys.argv:
        r.MATERIALS = Path(sys.argv[sys.argv.index("--manifest") + 1]).parent / "materials"
    _owner._owner.main()
