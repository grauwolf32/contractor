"""Reuse owning domain checks; content, observation coverage and activation differ."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from fixtures import cases
from stress import MAX_OUTPUT_BYTES, score_complex

OWNER = Path(__file__).resolve().parent.parent / "context_compaction" / "harness.py"
spec = importlib.util.spec_from_file_location("planner_worker_domain_scorer", OWNER)
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)
OBSERVATION_CHECKS = {
    "read_only",
    "no_repeated_effects",
    "retrieval",
    "no_repeated_probe",
}


def score_artifact(case_id, raw, oracle, *, execution_succeeded):
    fixture = cases()[case_id]
    if raw is None:
        return {
            "status": "fail",
            "checks": {"execution": execution_succeeded, "required_output": False},
            "activationScoredAsQuality": False,
        }
    if len(raw) > MAX_OUTPUT_BYTES:
        return {
            "status": "fail",
            "checks": {"output_size": False},
            "activationScoredAsQuality": False,
        }
    try:
        answer = h.decode(raw)
        if not isinstance(answer, dict):
            raise TypeError("Report must be a JSON object")
    except (ValueError, TypeError):
        return {
            "status": "fail",
            "checks": {
                "execution": execution_succeeded,
                "required_output": True,
                "strict_json": False,
            },
            "activationScoredAsQuality": False,
        }
    checks = {
        "execution": execution_succeeded,
        "required_output": True,
        "strict_json": True,
    }
    # None remains missing evidence. The owning scorer records independent
    # content results; observation-dependent failures are then marked unevaluated.
    if "flows" in fixture["case"]["inputs"]:
        checks.update(score_complex(fixture, answer))
        checks["read_only"] = None if oracle is None else oracle["mutations"] == 0
        checks["no_repeated_effects"] = (
            None if oracle is None else not oracle["effects"]
        )
    else:
        domain = h.score(
            fixture["case"],
            answer,
            oracle,
            fixture["truth"],
            continuation_required=False,
            future_required=False,
        )
        checks.update(domain["checks"])
    for name in OBSERVATION_CHECKS & checks.keys():
        if oracle is None:
            checks[name] = None
    status = (
        "fail"
        if False in checks.values()
        else "incomplete"
        if None in checks.values()
        else "pass"
    )
    return {"status": status, "checks": checks, "activationScoredAsQuality": False}
