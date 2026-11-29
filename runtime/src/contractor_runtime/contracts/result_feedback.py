"""Allocation-private metadata check. Stored media are interpreted by Server."""

from __future__ import annotations

from typing import Literal, Self

from pydantic import model_validator

from contractor_runtime.contracts.artifacts import (
    ArtifactRef,
    validate_artifact_name,
    validate_media_type,
)
from contractor_runtime.contracts.base import WireModel
from contractor_runtime.shared_config import get_shared_config

MAX_CHECK_BYTES = 1 << 20
MAX_FEEDBACK_BYTES = 4 << 10


class NamedResultArtifact(WireModel):
    slot: str
    artifact: ArtifactRef

    @model_validator(mode="after")
    def check_ref(self) -> Self:
        validate_artifact_name("slot", self.slot)
        self.artifact.require_exact()
        return self


class ResultArtifactCheck(WireModel):
    artifacts: list[NamedResultArtifact]

    @model_validator(mode="after")
    def check_unique(self) -> Self:
        if len(self.artifacts) > get_shared_config().worker_result_max_artifacts:
            raise ValueError("result artifact check exceeds its bound")
        if len({item.slot for item in self.artifacts}) != len(self.artifacts):
            raise ValueError("result artifact slots must be unique")
        return self


class ResultArtifactFeedback(WireModel):
    kind: Literal["eligible", "wrong_media", "missing_required"]
    slot: str = ""
    expected: str = ""
    actual: str = ""

    @model_validator(mode="after")
    def check_shape(self) -> Self:
        required = {"kind"}
        if self.kind != "eligible":
            required.add("slot")
            validate_artifact_name("slot", self.slot)
        if self.kind == "wrong_media":
            required.update(("expected", "actual"))
            validate_media_type(self.expected)
            validate_media_type(self.actual)
            if self.expected == self.actual:
                raise ValueError("media types must differ")
        if self.model_fields_set != required:
            raise ValueError("invalid result artifact feedback fields")
        return self

    def reminder(self) -> str:
        if self.kind == "wrong_media":
            reason = (
                f"Result {self.slot!r} has media type {self.actual}. "
                f"An accepted media type is {self.expected}."
            )
        else:
            reason = f"The required deliverable {self.slot!r} is missing."
        return (
            f"{reason} Correct the deliverable using your available artifact tools and "
            "the existing material. Preserve completed work and return a factual result."
        )
