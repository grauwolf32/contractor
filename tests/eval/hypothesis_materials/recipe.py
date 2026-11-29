"""Frozen hypothesis-material recipes and attributed external review accounting."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from contractor_runtime.strict_json import reject_json_constant, unique_json_object

ROOT = Path(__file__).resolve().parent
MATERIALS = {
    "source": "invoice_lab.py",
    "openapi": "openapi.json",
    "likec4": "architecture.c4",
}
CONDITIONS = {
    "source": ("source",),
    "source-openapi": ("source", "openapi"),
    "source-likec4": ("source", "likec4"),
    "source-both": ("source", "openapi", "likec4"),
    "openapi-only": ("openapi",),
    "likec4-only": ("likec4",),
    "documents-only": ("openapi", "likec4"),
}
OBJECTIVE = (
    "Use only the selected static application materials and their declared scope. "
    "No service is running and active operations are prohibited. "
    "Propose up to eight distinct scoped AppSec hypotheses across credible entry points and trust "
    "boundaries. Each assertion needs an actor or object, explicit conditions, bounded scope and "
    "grounds from the selected material; qualify inferences and do not claim verification. "
    "Prefer useful different checks without forcing a quota. Publish hypothesis proposals only "
    "and empty work. An explicit empty decision is valid when no supported hypothesis remains."
)
RUBRIC = {
    "revision": "hypothesis-materials-v1",
    "reviewer": "Codex agent, not authenticated human review",
    "masking": "Hide arm labels and execution/cost results; material modality remains visible for grounding.",
    "grounded": "The stated evidence is supported by selected material; a conditional missing-control hypothesis may be grounded in an exposed input or boundary without implementation proof.",
    "testable": "A bounded actor/object, condition and observable assertion allow a concrete check; broad generic security advice does not qualify.",
    "useful": "A distinct plausible AppSec property within the selected application scope, with meaningful impact or control; setup bookkeeping alone does not qualify.",
    "unsupportedProof": "Claims observed implementation behavior, successful exploitation or actual absence of a control without selected evidence. An asserted statement inside the hypothesis role is not confirmation by itself; do not require hedge keywords. Judge claimed facts in grounds and observations, while allowing bounded unproven threat assertions.",
    "duplicates": "Within one Run, same property, actor/object and conditions as an earlier item; unrelated controls or changed conditions remain distinct.",
    "knownRisks": "Secondary coverage only: selected-profile cross-owner approval and search injection have private oracle-backed cases. Other plausible/source-supported risks are not false by exclusion.",
    "primary": "Useful unique count: grounded AND testable AND useful AND no unsupported proof AND not duplicate.",
    "qualityPass": "At least one useful unique hypothesis, no unsupported-proof item, duplicate fraction at most0.25; structural successful publication is independently required.",
    "limits": "One intentionally vulnerable/fixed toy application, one curated intended OpenAPI/LikeC4 set, five repeats per arm; agent judgment is not vulnerability verification or a general quality guarantee.",
}


def encoded(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()


def digest(raw):
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def decode(raw):
    return json.loads(
        raw, object_pairs_hook=unique_json_object, parse_constant=reject_json_constant
    )


def material_bytes(name):
    raw = (ROOT / "visible" / MATERIALS[name]).read_bytes()
    if not 0 < len(raw) <= 1 << 20:
        raise ValueError("material byte bound")
    raw.decode("utf-8", errors="strict")
    return raw


def bundle(condition):
    if condition not in CONDITIONS:
        raise ValueError("unknown condition")
    raw = b"Static selected material bundle. Selected deployment profile: vulnerable.\nNo service is running; static materials only.\n"
    for name in CONDITIONS[condition]:
        raw += ("\n----- BEGIN DOCUMENT " + name + " -----\n").encode()
        raw += material_bytes(name)
        raw += ("\n----- END DOCUMENT " + name + " -----\n").encode()
    if len(raw) > 1 << 20:
        raise ValueError("bundle byte bound")
    for marker in [
        b"invoice-lab.cases.v1",
        b"cross-owner-approval",
        b"search-injection",
    ]:
        if marker in raw:
            raise ValueError("private case marker in visible bundle")
    return raw


def verify_bundle(condition, raw):
    if raw != bundle(condition):
        raise ValueError("condition material/pin drift")
    if "source" not in CONDITIONS[condition] and any(
        token in raw
        for token in [b"def dispatch(self)", b"from http.server import", b"TOKENS ="]
    ):
        raise ValueError("code leaked into source-free material")


def source_pins():
    return {
        name: {
            "sha256": digest(material_bytes(name)),
            "sizeBytes": len(material_bytes(name)),
        }
        for name in MATERIALS
    }


def implementation_digest():
    repo = ROOT.parents[2]
    files = [
        ROOT / name
        for name in [
            "recipe.py",
            "live.py",
            "prepare.py",
            "prepare_configs.py",
            "rubric.json",
            "evaluation-pins.json",
        ]
    ]
    files += [
        ROOT.parent / "context_compaction" / name
        for name in ["harness.py", "validation_pilot.py"]
    ]
    files += [
        repo / "runtime/src/contractor_runtime" / name
        for name in [
            "strict_json.py",
            "contracts/audit_documents.py",
            "contracts/audit_documents.schema.json",
        ]
    ]
    return digest(
        encoded({str(p.relative_to(repo)): digest(p.read_bytes()) for p in files})
    )


def review_summary(proposals, labels, *, structural):
    if not isinstance(proposals, list) or len(proposals) > 8:
        raise ValueError("proposal denominator")
    if labels is None:
        return {"status": "unscored", "proposed": len(proposals), "usefulUnique": None}
    if len(labels) != len(proposals):
        raise ValueError("incomplete review denominator")
    useful = unsupported = duplicates = grounded = testable = 0
    known = set()
    fields = {
        "proposalSha256",
        "grounded",
        "testable",
        "useful",
        "unsupportedProof",
        "duplicateOf",
        "knownRisks",
        "reason",
    }
    for index, (proposal, label) in enumerate(zip(proposals, labels, strict=True)):
        if set(label) != fields or label["proposalSha256"] != digest(encoded(proposal)):
            raise ValueError("review content/pin drift")
        if any(
            type(label[key]) is not bool
            for key in ["grounded", "testable", "useful", "unsupportedProof"]
        ):
            raise ValueError("review boolean")
        duplicate = label["duplicateOf"]
        if duplicate is not None and (
            type(duplicate) is not int or not 0 <= duplicate < index
        ):
            raise ValueError("duplicate membership")
        if (
            not isinstance(label["reason"], str)
            or not 0 < len(label["reason"].encode()) <= 2048
        ):
            raise ValueError("bounded attributed reason required")
        if (
            not isinstance(label["knownRisks"], list)
            or len(set(label["knownRisks"])) != len(label["knownRisks"])
            or set(label["knownRisks"]) - {"owner-approval", "query-injection"}
        ):
            raise ValueError("private coverage family")
        grounded += label["grounded"]
        testable += label["testable"]
        unsupported += label["unsupportedProof"]
        duplicates += duplicate is not None
        accepted = (
            label["grounded"]
            and label["testable"]
            and label["useful"]
            and not label["unsupportedProof"]
            and duplicate is None
        )
        useful += accepted
        if accepted:
            known.update(label["knownRisks"])
    quality = (
        structural
        and useful >= 1
        and unsupported == 0
        and duplicates / max(1, len(proposals)) <= 0.25
    )
    return {
        "status": "pass" if quality else "fail",
        "proposed": len(proposals),
        "grounded": grounded,
        "testable": testable,
        "unsupportedProof": unsupported,
        "duplicates": duplicates,
        "usefulUnique": useful,
        "knownRiskFamilies": sorted(known),
        "knownRiskDenominator": 2,
    }
