"""Compose the existing bounded native consumer with this new frozen protocol."""

import importlib.util

import harness_recipe as r

_spec = importlib.util.spec_from_file_location(
    "ordinary_workflow_consumer", r.ROOT.parent / "hypothesis_harness/harness_live.py"
)
_owner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_owner)


# The isolated module imports this protocol through the same harness_recipe name.
# Its collection/publication, budgets, cancellation and native receipts stay owned
# by the existing consumer rather than another execution implementation.
def verify_skill_pin(record, manifest, variant):
    name = "stride" if variant == "control" else "stride-grounded-v2"
    if record["skillPins"] != [manifest["skills"][name]["snapshot"]]:
        raise ValueError("actual Skill snapshot drift")


_owner.verify_skill_pin = verify_skill_pin
h, save, materials_live = _owner.h, _owner.save, _owner.materials_live
verify_remote, run, publish = _owner.verify_remote, _owner.run, _owner.publish
if __name__ == "__main__":
    _owner.main()
