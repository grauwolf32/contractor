"""Private, bounded, producer-approved observations for Worker citations."""

import asyncio
import hashlib
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import jcs
from pydantic import BaseModel, ConfigDict

from contractor_runtime.contracts.artifacts import ArtifactRef
from contractor_runtime.digests import sha256_digest
from contractor_runtime.telemetry.redaction import TelemetryRedactor
from contractor_runtime.toolsets.common.arguments import (
    MAX_CONTAINER_DEPTH,
    MAX_CONTAINER_NODES,
    validate_json,
)
from contractor_runtime.toolsets.common.artifact_write import (
    definite_write_rejection,
    write_artifact_exact,
)
from contractor_runtime.toolsets.common.versions import (
    MAX_SELECTED_VERSION_BYTES,
    MAX_SELECTED_VERSIONS,
)

MAX_OPERATION_BYTES = 256 * 1024
OPERATION_MEDIA_TYPE = "application/vnd.contractor.operation+json"


class WorkspaceWindow(BaseModel):
    model_config = ConfigDict(frozen=True)
    file: str
    digest: str
    start: int
    end: int


class CapturedRequest(BaseModel):
    model_config = ConfigDict(frozen=True)
    request_id: int


@dataclass(frozen=True, slots=True)
class Snapshot:
    """A stable observation for tools without an existing primary material."""

    data: bytes = field(repr=False)


type OperationSource = ArtifactRef | WorkspaceWindow | CapturedRequest | Snapshot


class ObservedResult(dict[str, Any]):
    """Only opt-in producers may describe what can cross a publication boundary."""

    __slots__ = ("arguments", "output", "source", "toolset")

    def __init__(
        self,
        result: dict[str, Any],
        source: ArtifactRef | WorkspaceWindow | CapturedRequest | None,
        *,
        toolset: str,
        arguments: dict[str, Any],
        output: dict[str, Any],
    ) -> None:
        super().__init__(result)
        self.source = source
        self.toolset = toolset
        self.arguments = arguments
        self.output = output


@dataclass(frozen=True, slots=True)
class Observation:
    source: OperationSource
    record: bytes = field(repr=False)
    name: str
    publication: "Publication" = field(
        default_factory=lambda: Publication(), compare=False, repr=False
    )

    def size(self) -> int:
        if isinstance(self.source, Snapshot):
            return len(self.record) + len(self.source.data)
        return len(self.record) + len(self.source.model_dump_json().encode())


@dataclass(slots=True)
class Publication:
    """One exact Run binding, shared across parallel claims on this observation."""

    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    ref: ArtifactRef | None = None

    async def publish(self, client, namespace: str, observation: Observation) -> ArtifactRef:
        async with self.lock:
            if self.ref is None:
                self.ref = await publish_bytes(
                    client, namespace, observation.name, observation.record, OPERATION_MEDIA_TYPE
                )
            return self.ref


def _reject(error):
    return definite_write_rejection(error) and error.code != "artifact_conflict"


async def publish_bytes(
    client, namespace, name, data, media_type, *, max_bytes=MAX_OPERATION_BYTES
) -> ArtifactRef:
    written = await write_artifact_exact(
        client,
        ArtifactRef(namespace=namespace, name=name),
        data=data,
        media_type=media_type,
        expected_revision=None,
        max_bytes=max_bytes,
        reject_first=_reject,
        reject_replay=_reject,
    )
    return written.artifact.require_exact()


def operation_name(allocation_id: str, invocation_id: str, record: bytes) -> str:
    key = f"{allocation_id}\0{invocation_id}\0{sha256_digest(record)}"
    return "operation-" + hashlib.sha256(key.encode()).hexdigest()


def freeze_observation(
    result: ObservedResult,
    tool: str,
    operation_id: int,
    invocation_id: str,
    allocation_id: str,
    started_at: str,
    duration_us: int,
    private: tuple[str, ...],
) -> Observation | None:
    """Freeze only producer projections. Invalid or oversized output is not selectable."""
    content = {
        "tool": tool,
        "toolset": result.toolset,
        "arguments": result.arguments,
        "result": result.output,
    }
    try:
        validate_json(
            content,
            field="observation",
            max_bytes=MAX_OPERATION_BYTES,
            max_depth=MAX_CONTAINER_DEPTH,
            max_nodes=MAX_CONTAINER_NODES,
            invalid=ValueError,
        )
        # Producers supply fixed keys. Never inspect arbitrary tool arguments.
        sanitized = TelemetryRedactor(private)
        safe = sanitized.value(content)
        if safe != content:
            # A censored selector or listing could identify the wrong material.
            return None
        record = jcs.canonicalize(
            {
                "schema": "contractor.operation.v1",
                "allocationId": allocation_id,
                "invocationId": invocation_id,
                "operationId": operation_id,
                "startedAt": started_at,
                "durationUs": duration_us,
                **safe,
            }
        )
        if len(record) > MAX_OPERATION_BYTES:
            return None
        source = result.source
        if source is None:
            source = Snapshot(jcs.canonicalize({"schema": "contractor.observation.v1", **safe}))
        else:
            source = source.model_copy(deep=True)
        return Observation(source, record, operation_name(allocation_id, invocation_id, record))
    except (ValueError, TypeError, RecursionError, OverflowError):
        return None


class OperationSources:
    """One allocation counter, with observations scoped to a logical invocation."""

    def __init__(self) -> None:
        self._next = 1
        self._visible_before = 1
        self._entries: OrderedDict[int, tuple[Observation, int]] = OrderedDict()
        self._size = 0

    def resume_after(self, last: int) -> None:
        """Continue numbering without transferring citation authority."""
        if self._next != 1 or self._entries or not 1 <= last <= 10000:
            raise ValueError("Invalid operation high water mark")
        self._next = last + 1

    def admit(self) -> int:
        number = self._next
        self._next += 1
        return number

    def remember(self, number: int, observation: Observation) -> None:
        size = observation.size()
        if size > MAX_SELECTED_VERSION_BYTES:
            return
        while (
            len(self._entries) >= MAX_SELECTED_VERSIONS
            or self._size + size > MAX_SELECTED_VERSION_BYTES
        ):
            _, (_, expired) = self._entries.popitem(last=False)
            self._size -= expired
        self._entries[number] = (observation, size)
        self._size += size

    def begin_response(self) -> None:
        # Even a correctly guessed sibling ID cannot select an unseen result.
        self._visible_before = self._next

    def lookup(self, number: int) -> Observation | None:
        entry = self._entries.get(number)
        if entry is None or number >= self._visible_before:
            return None
        return entry[0]

    def clear(self) -> None:
        # Shared ADK sessions may still contain prior numbers. Never recycle them.
        self._entries.clear()
        self._size = 0
