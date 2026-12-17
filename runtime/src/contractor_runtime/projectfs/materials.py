"""Read the normalized Run-local selection produced by ArtifactStore admission."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from contractor_runtime.contracts.artifacts import ArtifactRef
from contractor_runtime.contracts.workspace import AllocationWorkspaceFile
from contractor_runtime.strict_json import strict_json_loads

MAX_SET_BYTES = 1 << 20
MAX_SET_MEMBERS = 32


class LocalMember(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    scope_kind: Literal["run"]
    scope_id: str
    ref: ArtifactRef
    digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    media_type: str
    size_bytes: int = Field(ge=0)


class _LocalSet(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    schema_id: Literal["contractor.material-set.v1"] = Field(alias="schema")
    materials: list[LocalMember] = Field(max_length=MAX_SET_MEMBERS)


_EXTENSIONS = {
    "text/markdown": ".md",
    "application/json": ".json",
    "application/yaml": ".yaml",
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/svg+xml": ".svg",
    "text/vnd.likec4": ".c4",
}


def checked_members(data: bytes, run_id: str) -> list[LocalMember]:
    """Only frozen handles for this Run can be expanded. Never interpret Project refs."""
    selection = _LocalSet.model_validate(strict_json_loads(data.decode("utf-8")))
    for m in selection.materials:
        ref = m.ref.require_exact()
        if (
            not run_id
            or m.scope_id != run_id
            or ref.namespace != "material-inputs"
            or not ref.name.startswith("material-")
            or len(ref.name) != 73
            or any(c not in "0123456789abcdef" for c in ref.name[9:])
        ):
            raise ValueError("invalid Run material handle")
    return selection.materials


def local_members(
    data: bytes, run_id: str, target: str
) -> list[tuple[AllocationWorkspaceFile, LocalMember]]:
    result = []
    for m in checked_members(data, run_id):
        ref = m.ref
        suffix = _EXTENSIONS.get(m.media_type, ".txt")
        result.append(
            (AllocationWorkspaceFile(artifact=ref, target=f"{target}/{ref.name}{suffix}"), m)
        )
    return result
