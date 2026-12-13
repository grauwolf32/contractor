"Use the ordinary Workflow/Audit transfer caller without a new dispatch backend."

import importlib.util

import harness_recipe as r

_spec = importlib.util.spec_from_file_location(
    "transfer_workflow_consumer", r.ROOT.parent / "hypothesis_workflow/harness_live.py"
)
_owner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_owner)
h, save = _owner.h, _owner.save
verify_remote, run, publish = _owner.verify_remote, _owner.run, _owner.publish
if __name__ == "__main__":
    _owner._owner.main()
