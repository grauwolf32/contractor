"""Task-owned qualification and output-presence checks; no semantic quality score."""

import json
from pathlib import Path

from playground_evals.adapters.base import Preflight, require
from playground_evals.adapters.contractor import ContractorAdapter
from playground_evals.assessments import Judgment
from playground_evals.formats import digest, json_bytes


class QualifiedAdapter(ContractorAdapter):
    """Keep provider model pins unavailable; add explicit operator proof dimensions."""

    def __init__(self, client, qualification):
        super().__init__(client, "demo")
        self.qualification = qualification

    @staticmethod
    def build_digest():
        return digest(json_bytes({"provider": ContractorAdapter.build_digest(), "operator": digest(Path(__file__).read_bytes())}))

    def preflight(self, case, binding):
        result = super().preflight(case, binding)
        if result.status != "supported":
            return result
        settings = binding.data["settings"]
        mode = settings["mode"]
        selector = settings["workflow"] if mode == "workflow" else "{name}@{version}".format(**settings["audit_profile"])
        proof = self.qualification["selectors"][selector]
        key = "workflow" if mode == "workflow" else "audit_profile"
        require(result.pins[key]["value"] == proof["nativeConfigurationPin"], "Published config changed after operator qualification", "pin_mismatch")
        pins = dict(result.pins)
        pins["operator_policy_contract"] = {"value": digest(json_bytes(proof["policyContract"])), "origin": "observed"}
        pins["operator_qualification"] = {"value": digest(json_bytes(self.qualification)), "origin": "observed"}
        resources = dict(result.resources)
        raw = json_bytes(self.qualification)
        resources[f"private/qualification/{digest(raw)[7:]}.json"] = raw
        return Preflight(result.status, result.reason, pins, resources)


def retained_output(data):
    """Presence/syntax only. A pass cannot establish security or semantic quality."""
    raw = data.outputs["observation"]
    valid = 0 < len(raw) <= 8 * 1024 * 1024
    if data.parameters["format"] == "json":
        try:
            valid = valid and isinstance(json.loads(raw), (dict, list))
        except (ValueError, UnicodeDecodeError):
            valid = False
    else:
        try:
            valid = valid and bool(raw.decode("utf-8").strip())
        except UnicodeDecodeError:
            valid = False
    return Judgment("pass" if valid else "fail", failures=() if valid else ({"code": "output_invalid", "message": "Missing, oversized or malformed retained output"},))
