"""Private Runtime protocol workspace models and validation."""

from __future__ import annotations

from typing import Self

from pydantic import (
    Field,
    model_validator,
)

from contractor_runtime.contracts.artifacts import ArtifactRef
from contractor_runtime.contracts.base import (
    ARTIFACT_NAME_PATTERN,
    ID_PATTERN,
    MAX_EXACT_INTEGER,
    WireModel,
    WorkspaceMode,
    WorkspaceStorage,
    _require_sorted_unique,
    _require_workspace_target,
)
from contractor_runtime.shared_config import get_shared_config

# WSP-R185 reserves a handle and the longest supported extension before hydration.
_SET_MEMBER_SUFFIX = "/material-" + "0" * 64 + ".json"


class WorkspaceObservationSummary(WireModel):
    # A WorkerCompletion member: its counts cross the A2A DataPart as doubles,
    # so each one is at most MAX_EXACT_INTEGER (WRK-R164).
    scoped_files: int = Field(ge=0, le=MAX_EXACT_INTEGER)
    scope_complete: bool
    discovered_files: int = Field(ge=0, le=MAX_EXACT_INTEGER)
    read_files: int = Field(ge=0, le=MAX_EXACT_INTEGER)
    matched_files: int = Field(ge=0, le=MAX_EXACT_INTEGER)
    modified_files: int = Field(ge=0, le=MAX_EXACT_INTEGER)
    detail_complete: bool
    unread_files: int | None = Field(default=None, ge=0, le=MAX_EXACT_INTEGER)
    files_read: list[str]
    files_read_truncated: bool

    @model_validator(mode="after")
    def validate_workspace(self) -> Self:
        if len(self.files_read) > get_shared_config().worker_workspace_max_files_read:
            raise ValueError("Worker filesRead exceeds its bound")
        seen: set[str] = set()
        for path in self.files_read:
            if not path:
                raise ValueError("Worker observed workspace path must not be empty")
            _require_workspace_target(path)
            if path in seen:
                raise ValueError("Worker filesRead paths must be unique")
            seen.add(path)
        if len(self.files_read) > self.read_files:
            raise ValueError("Worker filesRead detail exceeds readFiles")
        if self.files_read_truncated != (len(self.files_read) < self.read_files):
            raise ValueError("Worker filesRead truncation is inconsistent")
        coverage_complete = self.scope_complete and self.detail_complete
        if coverage_complete != (self.unread_files is not None):
            raise ValueError("Worker unreadFiles completeness is inconsistent")
        if self.unread_files is not None and self.unread_files > self.scoped_files:
            raise ValueError("Worker unreadFiles exceeds scopedFiles")
        return self


class WorkspaceLimits(WireModel):
    max_files: int = Field(gt=0)
    max_expanded_bytes: int = Field(gt=0)
    max_managed_text_bytes: int = Field(gt=0)
    max_file_bytes: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_limits(self) -> Self:
        if (
            self.max_file_bytes > self.max_expanded_bytes
            or self.max_managed_text_bytes > self.max_expanded_bytes
        ):
            raise ValueError("workspace limits are invalid")
        return self


class AllocationWorkspaceSource(WireModel):
    artifact: ArtifactRef
    target: str

    @model_validator(mode="after")
    def validate_source(self) -> Self:
        self.artifact.require_exact()
        _require_workspace_target(self.target)
        return self


class AllocationWorkspaceFile(WireModel):
    output: str | None = Field(
        default=None, pattern=ARTIFACT_NAME_PATTERN.pattern, exclude_if=lambda value: value is None
    )
    artifact: ArtifactRef | None = Field(default=None, exclude_if=lambda value: value is None)
    target: str

    @model_validator(mode="after")
    def validate_file(self) -> Self:
        if self.artifact is not None:
            self.artifact.require_exact()
        if self.output is not None and self.artifact is None:
            raise ValueError("editable files require a supplied input")
        if not self.target:
            raise ValueError("workspace file target cannot be the root")
        _require_workspace_target(self.target)
        return self


class AllocationWorkspaceState(WireModel):
    artifact: ArtifactRef

    @model_validator(mode="after")
    def validate_state(self) -> Self:
        self.artifact.require_exact()
        return self


class AllocationWorkspaceExport(WireModel):
    state: str = Field(pattern=ID_PATTERN.pattern)
    diff: str = Field(pattern=ID_PATTERN.pattern)

    @model_validator(mode="after")
    def validate_export(self) -> Self:
        if self.state == self.diff:
            raise ValueError("workspace export slots must be distinct")
        return self


class WorkspaceCapabilities(WireModel):
    storage: WorkspaceStorage
    modes: list[WorkspaceMode] = Field(min_length=1, max_length=2)
    limits: WorkspaceLimits

    @model_validator(mode="after")
    def validate_capabilities(self) -> Self:
        _require_sorted_unique("workspace capability modes", self.modes, maximum=2)
        return self


class AllocationWorkspaceSpec(WireModel):
    nullable_fields = frozenset({"state", "export"})

    mode: WorkspaceMode
    files: list[AllocationWorkspaceFile] | None = Field(
        default=None, max_length=32, exclude_if=lambda value: value is None
    )
    sets: list[AllocationWorkspaceFile] | None = Field(
        default=None, min_length=1, max_length=32, exclude_if=lambda value: value is None
    )
    sources: list[AllocationWorkspaceSource] = Field(max_length=32)
    state: AllocationWorkspaceState | None = None
    export: AllocationWorkspaceExport | None = None

    @model_validator(mode="after")
    def validate_workspace(self) -> Self:
        if self.files is None and (not self.sources or self.sets is not None):
            raise ValueError("workspace without sources or with sets requires restricted access")
        if not self.sources and not self.files and not self.sets:
            raise ValueError("workspace needs at least one source, file or set")
        for group in self.sets or ():
            _require_workspace_target(group.target + _SET_MEMBER_SUFFIX)
            if group.output is not None or (
                group.artifact is not None and group.artifact.namespace != "inputs"
            ):
                raise ValueError("invalid workspace material set")
        paths = [file.target for file in [*(self.files or ()), *(self.sets or ())]]
        for i, path in enumerate(paths):
            if any(
                path == p or path.startswith(p + "/") or p.startswith(path + "/") for p in paths[:i]
            ):
                raise ValueError("workspace file targets must be unique and non-overlapping")
        targets = [source.target for source in self.sources]
        for index, target in enumerate(targets):
            for other_index, other in enumerate(targets):
                if index == other_index:
                    continue
                if target == other or target == "" or other.startswith(f"{target}/"):
                    raise ValueError("workspace source targets must be unique and non-overlapping")
        if self.export is not None and self.mode != "overlay":
            raise ValueError("workspace export requires overlay mode")
        return self
