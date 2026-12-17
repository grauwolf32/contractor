"""Only the documents behind this Run's assigned materials input can be cited."""

from __future__ import annotations

import hashlib
from typing import Literal

import jcs
from pydantic import BaseModel, ConfigDict, Field

from contractor_runtime import threads
from contractor_runtime.contracts.artifacts import ArtifactRef
from contractor_runtime.core.input_errors import ToolInputError
from contractor_runtime.projectfs.materials import (
    MAX_SET_BYTES,
    MAX_SET_MEMBERS,
    LocalMember,
    checked_members,
)
from contractor_runtime.strict_json import strict_json_loads
from contractor_runtime.toolsets.common.artifact_visibility import require_model_visible_binding
from contractor_runtime.toolsets.common.versions import ModelArtifacts

MAX_TEXT_BYTES = 32768
WINDOW = 4096


class _Origin(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    scope_kind: Literal["project"]
    scope_id: str = Field(min_length=1)
    ref: ArtifactRef
    digest: str
    media_type: Literal["text/plain", "text/markdown", "application/json"]
    size_bytes: int = Field(ge=0, le=MAX_TEXT_BYTES)


class _Catalog(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    schema_id: Literal["contractor.material-set.v1"] = Field(alias="schema")
    materials: list[_Origin] = Field(min_length=1, max_length=MAX_SET_MEMBERS - 1)


class Passage(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    handle: str
    member: ArtifactRef
    origin: ArtifactRef
    start: int = Field(ge=0, lt=MAX_TEXT_BYTES)
    end: int = Field(gt=0, le=MAX_TEXT_BYTES)


def _catalog(raw: bytes, local: bytes, run_id: str) -> dict[str, tuple[_Origin, LocalMember]]:
    origins = _Catalog.model_validate(strict_json_loads(raw.decode())).materials
    members = checked_members(local, run_id)
    if (
        len(origins) != len(members)
        or len({o.scope_id for o in origins}) != 1
        or sum(o.size_bytes for o in origins) > MAX_TEXT_BYTES
    ):
        raise ValueError("Invalid collection or text budget")
    available = {m.ref.name: m for m in members}
    ordered = sorted(origins, key=lambda o: (o.ref.namespace, o.ref.name, o.ref.revision or ""))
    result = {}
    seen = set()
    for i, origin in enumerate(ordered, 1):
        ref = origin.ref.require_exact()
        require_model_visible_binding(ref.namespace, ref.name)
        key = (ref.namespace, ref.name, ref.revision)
        name = "material-" + hashlib.sha256(jcs.canonicalize(origin.model_dump())).hexdigest()
        member = available.pop(name, None)
        if (
            key in seen
            or member is None
            or member.digest != origin.digest
            or member.size_bytes != origin.size_bytes
            or member.media_type != origin.media_type
        ):
            raise ValueError("Source does not match the selected member")
        seen.add(key)
        result[f"D{i}"] = (origin, member)
    return result


class Documents:
    def __init__(self, client: ModelArtifacts, run_id: str):
        self.client = client
        self.run_id = run_id
        self.ref: ArtifactRef | None = None
        self.entries: dict[str, tuple[_Origin, LocalMember]] = {}
        self._texts: dict[str, bytes] = {}

    async def bind(self, ref: ArtifactRef) -> None:
        if ref.namespace != "inputs" or ref.name != "materials" or not ref.revision:
            raise ValueError("Invalid set binding")
        if self.ref is not None:
            if self.ref != ref:
                raise ValueError("Changed collection")
            return
        local = await self.client.read_artifact(ref, max_bytes=MAX_SET_BYTES)
        # ART-R143 freezes this metadata once in the same Run. It has no
        # model-supplied path. Match every full source hash to the assigned view.
        name = "selection-" + hashlib.sha256(ref.name.encode()).hexdigest()
        address = ArtifactRef(namespace="material-inputs", name=name)
        pin = (await self.client.read_artifact_metadata(address)).artifact.require_exact()
        if pin.namespace != address.namespace or pin.name != address.name:
            raise ValueError("Changed origin catalog")
        original = await self.client.read_artifact(pin, max_bytes=MAX_SET_BYTES)
        if (
            local.artifact != ref
            or original.artifact != pin
            or any(
                v.media_type != "application/json" or len(v.data) > MAX_SET_BYTES
                for v in (local, original)
            )
        ):
            raise ValueError("Invalid set metadata")
        self.entries = await threads.to_thread_until_done(
            _catalog, original.data, local.data, self.run_id, name="inquiry-catalog"
        )
        self.ref = ref

    def summary(self):
        return [
            {
                "handle": h,
                "origin": o.ref.model_dump(),
                "mediaType": m.media_type,
                "sizeBytes": m.size_bytes,
            }
            for h, (o, m) in self.entries.items()
        ]

    async def _read(self, handle: str) -> bytes:
        if type(handle) is not str or handle not in self.entries:
            raise ToolInputError("Choose a handle from read_inquiry")
        if handle not in self._texts:
            _, m = self.entries[handle]
            value = await self.client.read_artifact(m.ref, max_bytes=max(1, m.size_bytes))
            raw = value.data
            if (
                value.artifact != m.ref
                or m.media_type != value.media_type
                or len(raw) != m.size_bytes
                or "sha256:" + hashlib.sha256(raw).hexdigest() != m.digest
            ):
                raise ToolInputError("The assigned document failed verification")
            try:
                raw.decode("utf-8")
            except UnicodeError:
                raise ToolInputError("The assigned document is not UTF-8") from None
            self._texts[handle] = raw
        return self._texts[handle]

    async def window(self, handle: str, start: int) -> dict:
        raw = await self._read(handle)
        if (
            type(start) is not int
            or not 0 <= start <= len(raw)
            or (start < len(raw) and raw[start] & 0xC0 == 0x80)
        ):
            raise ToolInputError("Use a UTF-8 byte boundary from the document")
        end = min(start + WINDOW, len(raw))
        while end < len(raw) and raw[end] & 0xC0 == 0x80:
            end -= 1
        return {
            "handle": handle,
            "start": start,
            "end": end,
            "more": end < len(raw),
            "text": raw[start:end].decode(),
        }

    async def locate(self, handle: str, quote: str, start: int | None) -> Passage:
        raw = await self._read(handle)
        excerpt = quote.encode()
        if start is None:
            start = raw.find(excerpt)
            if start >= 0 and raw.find(excerpt, start + 1) >= 0:
                raise ToolInputError("Quote occurs more than once. Give the exact start byte.")
        if (
            type(start) is not int
            or not 0 <= start < len(raw)
            or not excerpt
            or not raw.startswith(excerpt, start)
        ):
            raise ToolInputError("Copy the exact quote at its UTF-8 byte offset")
        o, m = self.entries[handle]
        return Passage(
            handle=handle, member=m.ref, origin=o.ref, start=start, end=start + len(excerpt)
        )

    async def verify(self, quote: str | None, passage: Passage | None) -> None:
        if quote is None and passage is None:
            return
        if (
            quote is None
            or passage is None
            or await self.locate(passage.handle, quote, passage.start) != passage
        ):
            raise ValueError("Changed passage")
