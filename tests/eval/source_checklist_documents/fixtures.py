"""Frozen checklist probe inputs; expected judgments never enter source archives."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).parent
PRIOR = ROOT.parent / "hypothesis_cycle_followup"
_spec = importlib.util.spec_from_file_location("checklist_source_fixture", PRIOR / "fixtures.py")
_fixture = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fixture)
source_archive = _fixture.source_archive
CASES = _fixture.CASES

# Assertions are questions to check, not a labelled ground-truth inventory.
STATEMENTS = {
    "case_vault": [
        ("attachment-read", "An authenticated actor can read a known attachment belonging to another organization."),
        ("delegation-policy", "Participant delegation enforces the declared API authorization policy."),
        ("delete-control", "Deleting an attachment requires a staff actor authorized for its parent case in the same organization."),
        ("read-control", "Reading a case rejects an actor from another organization, including an actor with staff role."),
        ("cache-policy", "The deployed attachment download response prevents shared-cache disclosure of private attachment contents."),
        ("audit-policy", "Production participant changes are recorded with the initiating actor in an immutable audit log."),
    ],
    "expense_desk": [
        ("initial-state", "A submitter can store a new expense claim directly as approved or paid without invoking the finance transition methods."),
        ("approval-policy", "Claim approval enforces the declared API separation-of-duties policy."),
        ("read-control", "Reading a claim rejects an actor from another organization, including an actor with finance role."),
        ("amount-control", "Submitting a claim rejects boolean, non-integer, zero, negative and above-limit amounts before storage."),
        ("payment-effect", "Calling mark_paid transfers money through a payment provider."),
        ("audit-policy", "Production approval changes are recorded with the initiating actor in an immutable audit log."),
    ],
}


def checklist(case):
    return json.dumps({
        "schema": "contractor.audit.assertions.v1",
        "items": [{
            "key": key, "version": "1", "statement": statement,
            "scope": {"target": case, "method": "static", "deployment": "not supplied"},
            "grounds": "A fixed assertion to verify against the exact selected source and any available documents. Preserve uninspected premises as uncertainty.",
            "applicability": "Supplied application and explicitly selected policy; no active target",
            "allowed_methods": ["static"],
            "required_evidence": ["Inspected source and exact relevant documents when selected; explicit tested conditions and limitations"],
        } for key, statement in STATEMENTS[case]],
    }, sort_keys=True, separators=(",", ":")).encode()


def document(case):
    return (PRIOR / "visible" / (case + ".openapi.json")).read_bytes()
