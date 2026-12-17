"""Private, revision-bound scope carried between checked document passes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    WithJsonSchema,
    model_validator,
)

from contractor_runtime.contracts.artifacts import ArtifactRef
from contractor_runtime.core.input_errors import ToolInputError
from contractor_runtime.strict_json import strict_json_loads

MAX_PROGRESS = 32768
MAX_NOTE = 512
MAX_GROUPS = 32
MAX_NAME = 96
MAX_REASON = 160
type GroupArgs = tuple[list[str], list[dict[str, Any]]]
Group = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_NAME)]
Reviewed = Annotated[
    str,
    Field(
        min_length=1,
        max_length=MAX_NOTE,
        description=("One short phrase with scope and action, e.g. orders — checked responses."),
    ),
]
Remaining = Annotated[
    str,
    Field(
        max_length=MAX_NOTE, description='Only unfinished work for this document. Use "" if none.'
    ),
]
PASS_GUIDANCE = (
    f"Keep reviewed and remaining short (max {MAX_NOTE} characters each). "
    "Skip the change log. Counts and revisions are recorded automatically. "
    "If ready is false, fix the reported issues. If true, end this pass even on continue."
)
GROUP_GUIDANCE = (
    " Use [] for no updates. Omitted groups stay open. Do not repeat tracked groups in remaining."
)


def validate_pass_notes(reviewed: str, remaining: str) -> None:
    issues = []
    for field, text in (("reviewed", reviewed), ("remaining", remaining)):
        if not isinstance(text, str):
            issues.append(f"{field} must be a string")
        elif len(text) > MAX_NOTE:
            issues.append(f"{field} has {len(text)} characters (max {MAX_NOTE})")
        elif field == "reviewed" and not text.strip():
            issues.append("reviewed must name the source scope checked")
    if issues:
        raise ToolInputError(
            ". ".join(issues) + ". Retry this tool with short phrases before document checks. "
            "Keep unfinished work and all valid arguments unchanged."
        )


class Resolution(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    group: Group
    outcome: Literal["checked", "excluded"]
    reason: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_REASON)
    ]


Opened = Annotated[
    list[Group], Field(max_length=MAX_GROUPS, description="New unfinished group names only.")
]
# Show the same closed record as the validator while preserving raw dictionaries
# for strict checks and safe, indexed errors in the owning session.
_ResolutionArg = Annotated[dict[str, Any], WithJsonSchema(Resolution.model_json_schema())]
Resolved = Annotated[
    list[_ResolutionArg],
    Field(
        max_length=MAX_GROUPS,
        description=("Use exact previousPass.openGroups names. Cite source or scope briefly."),
    ),
]


def _group_error(error: ValidationError) -> ToolInputError:
    # Never include Pydantic messages, submitted field names or argument values.
    first = error.errors(include_url=False, include_input=False, include_context=False)[0]
    loc = first["loc"]
    field = "opened" if loc[0] == "opened" else "resolved"
    if len(loc) == 1:
        return ToolInputError(f"{field} must be an array of at most {MAX_GROUPS} entries")
    path = f"{field}[{loc[1]}]"
    if field == "opened":
        return ToolInputError(f"{path} must be a group name of 1 to {MAX_NAME} characters")
    if len(loc) == 3:
        if loc[2] == "group":
            return ToolInputError(
                f"{path}.group must be an inherited name of 1 to {MAX_NAME} characters"
            )
        if loc[2] == "outcome":
            return ToolInputError(f"{path}.outcome must be checked or excluded")
        if loc[2] == "reason":
            return ToolInputError(f"{path}.reason must be 1 to {MAX_REASON} characters")
    return ToolInputError(f"{path} must contain exactly group, outcome and reason")


class GroupUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    opened: Opened
    resolved: list[Resolution] = Field(max_length=MAX_GROUPS)

    def apply(self, previous: list[str]) -> list[str]:
        closed = set()
        for index, item in enumerate(self.resolved):
            field = f"resolved[{index}].group"
            if item.group not in previous:
                raise ToolInputError(f"{field} must match an exact previousPass.openGroups name")
            if item.group in closed:
                raise ToolInputError(
                    f"{field} repeats an earlier resolution. Resolve each group once."
                )
            closed.add(item.group)
        for index, name in enumerate(self.opened):
            if name in closed:
                raise ToolInputError(f"opened[{index}] is also resolved. Choose one action.")
        result = list(dict.fromkeys([g for g in previous if g not in closed] + self.opened))
        if len(result) > MAX_GROUPS:
            raise ToolInputError(
                f"Would leave {len(result)} open groups (max {MAX_GROUPS}). "
                "Report overflow in remaining."
            )
        return result


class _Progress(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    source: ArtifactRef
    document: ArtifactRef
    baseline: ArtifactRef | None
    scope: Literal["groups", "reminder"]
    decision: Literal["continue", "stop"]
    reasons: list[Literal["initial", "changed", "coverage", "remaining", "groups"]]
    reviewed: Reviewed
    remaining: Remaining
    metrics: dict[str, int]
    openGroups: list[Group] = Field(max_length=MAX_GROUPS)
    resolutions: list[Resolution] = Field(max_length=MAX_GROUPS)

    @model_validator(mode="after")
    def check_progress(self) -> _Progress:
        if self.baseline is not None:
            self.baseline.require_exact()
        if self.scope == "reminder" and (self.openGroups or self.resolutions):
            raise ValueError("unexpected group list")
        closed = {item.group for item in self.resolutions}
        if (
            not self.reviewed.strip()
            or len(set(self.openGroups)) != len(self.openGroups)
            or len(closed) != len(self.resolutions)
            or not closed.isdisjoint(self.openGroups)
            or len(set(self.reasons)) != len(self.reasons)
        ):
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
        except ValidationError as error:
            raise _group_error(error) from None
        if (self.mode == "groups") != (update is not None):
            raise ToolInputError("The group update must match the configured pass mode")
        groups = update.apply(self.prior.openGroups if self.prior else []) if update else []
        return {
            "scope": self.mode,
            "source": self.source.model_dump(by_alias=True),
            "openGroups": groups,
            "resolutions": [item.model_dump() for item in update.resolved] if update else [],
        }
