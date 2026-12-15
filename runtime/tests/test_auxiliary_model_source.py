"""Shared strict composition, digest and effective-capacity contract."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from contractor_runtime.contracts.settings import ResolvedModelPolicy
from contractor_runtime.digests import TemplateDigestMismatch, verify_model_policy_digest
from contractor_runtime.llm.context_capacity import RequestCapacity

CASES = json.loads(
    (Path(__file__).parents[2] / "api/testdata/auxiliary-model-source.json").read_text()
)


@pytest.mark.parametrize("value", CASES["valid"])
def test_shared_auxiliary_model_source(value: dict) -> None:
    policy = ResolvedModelPolicy.model_validate(value)
    verify_model_policy_digest(policy)
    assert policy.inference_policy == policy.model_source
    assert (
        ResolvedModelPolicy.model_validate_json(
            policy.model_dump_json(by_alias=True, exclude_none=True)
        )
        == policy
    )
    for selected in (policy, policy.model_source):
        original = selected.model
        selected.model = "tampered"
        with pytest.raises(TemplateDigestMismatch):
            verify_model_policy_digest(policy)
        selected.model = original


@pytest.mark.parametrize("value", CASES["invalid"] + CASES["invariantInvalid"])
def test_shared_auxiliary_model_source_rejects_invalid(value: dict) -> None:
    with pytest.raises(ValidationError):
        ResolvedModelPolicy.model_validate(value)


def test_shared_auxiliary_capacity_uses_source_window_and_own_output_and_total() -> None:
    policy = ResolvedModelPolicy.model_validate(CASES["valid"][0])
    policy.context_window_tokens = 1_000_000
    policy.model_source.context_window_tokens = 20_000
    policy.max_output_tokens = 1024
    policy.model_source.max_output_tokens = 18_000
    assert RequestCapacity(10_000, 2).fits(policy)
    assert not RequestCapacity(19_000, 2).fits(policy)
    policy.max_total_tokens = 11_000
    assert not RequestCapacity(10_000, 2).fits(policy)
