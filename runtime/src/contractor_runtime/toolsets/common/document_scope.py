"""Private, revision-bound scope carried between checked document passes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from contractor_runtime.contracts.artifacts import ArtifactRef
from contractor_runtime.core.input_errors import ToolInputError
from contractor_runtime.strict_json import strict_json_loads

MAX_PROGRESS = 32768
type GroupArgs = tuple[list[str], list[dict[str, Any]]]
Group = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=96)]


class Resolution(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    group: Group
    outcome: Literal["checked", "excluded"]
    reason: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160)]


class GroupUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    opened: list[Group] = Field(max_length=32)
    resolved: list[Resolution] = Field(max_length=32)

    def apply(self, previous: list[str]) -> list[str]:
        closed = [item.group for item in self.resolved]
        if len(set(closed)) != len(closed) or not set(closed) <= set(previous):
            raise ToolInputError(
                "Resolve each inherited open group at most once using its exact name"
            )
        if set(closed).intersection(self.opened):
            raise ToolInputError("Do not both open and resolve the same group")
        result = list(dict.fromkeys([g for g in previous if g not in closed] + self.opened))
        if len(result) > 32:
            raise ToolInputError("Keep at most 32 open groups. Report overflow in remaining.")
        return result


class _Progress(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    source: ArtifactRef
    document: ArtifactRef
    baseline: ArtifactRef | None
    scope: Literal["groups", "reminder"]
    decision: Literal["continue", "stop"]
    reasons: list[Literal["initial", "changed", "coverage", "remaining", "groups"]]
    reviewed: str = Field(min_length=1, max_length=512)
    remaining: str = Field(max_length=512)
    metrics: dict[str, int]
    openGroups: list[Group] = Field(max_length=32)
    resolutions: list[Resolution] = Field(max_length=32)

    @model_validator(mode="after")
    def check_progress(self) -> _Progress:
        if self.baseline is not None:
            self.baseline.require_exact()
        if self.scope == "reminder" and (self.openGroups or self.resolutions):
            raise ValueError("unexpected group list")
        if not self.reviewed.strip() or len(set(self.openGroups)) != len(self.openGroups):
            raise ValueError("invalid scope")
        if (
            (self.decision == "stop") != (not self.reasons)
            or ("groups" in self.reasons) != bool(self.openGroups)
            or ("remaining" in self.reasons) != bool(self.remaining.strip())
            or ("initial" in self.reasons) != (self.baseline is None)
        ):
            raise ValueError("inconsistent decision")
        return self


@dataclass(frozen=True)
class DocumentScope:
    mode: str
    source: ArtifactRef
    prior: _Progress | None

    @classmethod
    def from_record(
        cls, mode: str, source: ArtifactRef, seed: ArtifactRef | None, raw: bytes | None
    ) -> DocumentScope:
        source.require_exact()
        if raw is None:
            return cls(mode, source, None)
        if len(raw) > MAX_PROGRESS or seed is None:
            raise ValueError("invalid progress input")
        record = _Progress.model_validate(strict_json_loads(raw))
        if (
            record.scope != mode
            or record.source != source
            or record.document != seed.require_exact()
            or record.decision != "continue"
        ):
            raise ValueError("stale or unrelated progress")
        return cls(mode, source, record)

    def projection(self) -> dict[str, Any]:
        if not self.prior:
            return {}
        prior = self.prior
        view: dict[str, Any] = {"reviewed": prior.reviewed, "remaining": prior.remaining}
        if self.mode == "groups":
            view["openGroups"] = list(prior.openGroups)
        return {"previousPass": view}

    def reconcile(self, args: GroupArgs | None) -> dict[str, Any]:
        try:
            update = (
                GroupUpdate.model_validate({"opened": args[0], "resolved": args[1]})
                if args is not None
                else None
            )
        except ValueError:
            raise ToolInputError(
                "Use up to 32 names (1-96 characters), and up to 32 resolutions "
                "with group, outcome (checked or excluded) and reason (1-160 characters)."
            ) from None
        if (self.mode == "groups") != (update is not None):
            raise ToolInputError("The group update must match the configured pass mode")
        groups = update.apply(self.prior.openGroups if self.prior else []) if update else []
        return {
            "scope": self.mode,
            "source": self.source.model_dump(by_alias=True),
            "openGroups": groups,
            "resolutions": [item.model_dump() for item in update.resolved] if update else [],
        }
