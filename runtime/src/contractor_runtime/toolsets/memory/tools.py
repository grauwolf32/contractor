"""Selected artifact-backed Worker tools for one logical Memory Namespace."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from types import MappingProxyType
from typing import Any

from contractor_runtime.adapters import AdapterHandles
from contractor_runtime.adapters.host import EMPTY_ADAPTER_HANDLES
from contractor_runtime.artifacts import (
    ARTIFACT_HISTORY_MAINTENANCE_PENDING,
    ArtifactAPIError,
    ArtifactClient,
    ArtifactResponseLimitError,
    ArtifactTransportError,
    ArtifactValue,
    ArtifactWriteValue,
)
from contractor_runtime.contracts.artifacts import PURPOSE_RESERVED_NAMESPACES, ArtifactRef
from contractor_runtime.contracts.settings import RuntimeSettings
from contractor_runtime.core.input_errors import ToolInputError
from contractor_runtime.core.tool_errors import ToolResultDiagnostic
from contractor_runtime.core.tool_metrics import RecordedToolCall, ToolMetrics
from contractor_runtime.threads import to_thread_until_done
from contractor_runtime.toolsets.common.artifact_write import (
    ArtifactReconciliationFailed,
    definite_write_rejection,
    write_artifact_exact,
)
from contractor_runtime.toolsets.common.artifacts import ArtifactClientFactory, _unconfigured_client
from contractor_runtime.toolsets.common.factory import require_metrics, require_selected_tools
from contractor_runtime.toolsets.common.memory_codec import (
    ARTIFACT_NAME_PREFIX,
    MAXIMUM_DESCRIPTION_BYTES,
    MAXIMUM_EXACT_ORDINAL,
    MAXIMUM_NAME_BYTES,
    MAXIMUM_PAYLOAD_BYTES,
    MAXIMUM_SOURCES,
    MAXIMUM_TAG_BYTES,
    MAXIMUM_TAGS,
    MEDIA_TYPE,
    REASON_CONTENT,
    REASON_DESCRIPTION,
    REASON_NAME,
    REASON_PAYLOAD_TOO_LARGE,
    REASON_TAGS,
    SCHEMA_VERSION,
    MemoryCodecError,
    MemoryProvenance,
    StoredMemoryNote,
    artifact_name,
    decode_note,
    encode_note,
    full_projection,
    normalize_note,
    preview_projection,
)
from contractor_runtime.toolsets.common.resources import ToolResources
from contractor_runtime.workspace import AllocationWorkspace

MAXIMUM_NOTES = 128

_MEMORY_ERROR_RETRYABILITY = MappingProxyType(
    {
        "memory_invalid": False,
        "memory_not_found": False,
        "memory_too_large": False,
        "memory_namespace_full": False,
        "memory_changed": True,
        "memory_forbidden": False,
        "memory_unavailable": True,
    }
)


_TAG_FORMAT = (
    f"Each tag must start with [a-z], use only [a-z0-9_-] and fit in {MAXIMUM_TAG_BYTES} bytes."
)
_SEARCH_TAGS = f"Supply 1 to {MAXIMUM_TAGS} unique tags per search. {_TAG_FORMAT}"
_WRITE_TAGS = f"Supply up to {MAXIMUM_TAGS} distinct tags. {_TAG_FORMAT}"
_INPUT_HINTS = MappingProxyType(
    {
        REASON_NAME: (
            f"Use a snake_case name starting with [a-z], up to {MAXIMUM_NAME_BYTES} bytes."
        ),
        REASON_CONTENT: "Supply non-empty UTF-8 text for content.",
        REASON_DESCRIPTION: f"Keep description within {MAXIMUM_DESCRIPTION_BYTES} UTF-8 bytes.",
        REASON_TAGS: _WRITE_TAGS,
        "search_tags": _SEARCH_TAGS,
        "provenance": (
            "Select assumption, measurement or reviewed and 1 to 4 distinct operationId "
            "values from previous document reads, or omit both fields."
        ),
    }
)


class MemoryToolError(RuntimeError, ToolResultDiagnostic):
    """Bounded model-facing failure with no note body, description or tags."""

    def __init__(self, code: str, *, reason: str = "") -> None:
        normalized = code if code in _MEMORY_ERROR_RETRYABILITY else "memory_unavailable"
        self.code = normalized
        self.retryable = _MEMORY_ERROR_RETRYABILITY[normalized]
        super().__init__(f"Memory operation failed ({normalized})")
        self.reason = reason if normalized == "memory_invalid" and reason in _INPUT_HINTS else ""
        self.diagnostic_message = _INPUT_HINTS.get(self.reason, str(self))
        self.model_details = {}


class MemoryToolsetFactory:
    ref = "memory-tools@1"
    exported_tools = frozenset(
        {
            "list_memories",
            "read_memory",
            "write_memory",
            "append_memory",
            "search_memory",
            "list_memory_tags",
        }
    )
    infrastructure_channels = MappingProxyType({})

    def __init__(self, client_factory: ArtifactClientFactory | None = None) -> None:
        self._client_factory = client_factory or _unconfigured_client

    async def probe(self) -> frozenset[str]:
        # The implementation needs only the already configured private Artifact
        # client. Capability discovery must not perform allocation network I/O.
        return self.exported_tools

    async def create_selected(
        self,
        *,
        selected: Sequence[str],
        allocation_id: str,
        run_id: str,
        namespace: str,
        runtime_settings: RuntimeSettings,
        workspace: AllocationWorkspace,
        resources: ToolResources,
        adapter_handles: AdapterHandles = EMPTY_ADAPTER_HANDLES,
        project_workspace: Any = None,
    ) -> Mapping[str, Any]:
        del run_id, workspace, adapter_handles
        if namespace in PURPOSE_RESERVED_NAMESPACES:
            raise ValueError("MemoryTools requires a non-purpose Agent Namespace")
        require_selected_tools(selected, self.exported_tools)
        metrics = require_metrics(resources, "memory-tools@1")
        session = _MemorySession(
            self._client_factory(allocation_id, runtime_settings), namespace, resources
        )
        constructors = {
            "list_memories": ListMemoriesTool,
            "read_memory": ReadMemoryTool,
            "write_memory": WriteMemoryTool,
            "append_memory": AppendMemoryTool,
            "search_memory": SearchMemoryTool,
            "list_memory_tags": ListMemoryTagsTool,
        }
        return {name: constructors[name](session, metrics) for name in selected}


@dataclass(frozen=True, slots=True)
class _LoadedNote:
    note: StoredMemoryNote
    binding_created_at: datetime
    revision_created_at: datetime
    revision: str


class _MemorySession:
    def __init__(self, client: ArtifactClient, namespace: str, resources: ToolResources) -> None:
        self._resources = resources
        self._client = client
        self._namespace = namespace
        self._lock = asyncio.Lock()

    async def list_memories(self) -> list[dict[str, Any]]:
        async with self._lock:
            notes = await self._load_all()
            return [_preview(note) for note in _ordered(notes)]

    async def read_memory(self, name: str) -> dict[str, Any]:
        binding_name = _validated_artifact_name(name)
        async with self._lock:
            loaded = await self._read_required(binding_name)
            return _full(loaded, self._resources)

    def _link(self, kind: str | None, operations: list[int] | None) -> MemoryProvenance | None:
        if kind is None and operations is None:
            return None
        if not kind or type(operations) is not list or not 1 <= len(operations) <= MAXIMUM_SOURCES:
            raise MemoryToolError("memory_invalid", reason="provenance")
        sources = []
        for number in operations:
            obs = self._resources.operation_sources.lookup(number) if type(number) is int else None
            if obs is None or not isinstance(obs.source, ArtifactRef):
                raise MemoryToolError("memory_invalid", reason="provenance")
            sources.append(obs.source)
        try:
            return MemoryProvenance.model_validate(
                {
                    "author": self._resources.logical_agent_name,
                    "stageExecutionId": self._resources.stage_execution_id,
                    "kind": kind,
                    "sources": sources,
                }
            )
        except ValueError:
            raise MemoryToolError("memory_invalid", reason="provenance") from None

    async def write_memory(
        self,
        name: str,
        content: str,
        description: str,
        tags: Sequence[str],
        kind: str | None,
        source_operations: list[int] | None,
    ) -> dict[str, Any]:
        binding_name = _validated_artifact_name(name)
        # Reject all caller-controlled fields before an Artifact mutation. The
        # final payload is checked again after the trusted ordinal is known.
        provenance = self._link(kind, source_operations)
        _encode_input(name, content, description, tags, 0, provenance)
        async with self._lock:
            existing = await self._read_optional(binding_name)
            if existing is None:
                current = await self._load_all()
                existing = next((item for item in current if item.note.name == name), None)
                if existing is None:
                    if len(current) >= MAXIMUM_NOTES:
                        raise MemoryToolError("memory_namespace_full")
                    ordinal = max((item.note.ordinal for item in current), default=-1) + 1
                    if ordinal > MAXIMUM_EXACT_ORDINAL:
                        raise MemoryToolError("memory_namespace_full")
                    expected_revision = None
                else:
                    ordinal = existing.note.ordinal
                    expected_revision = existing.revision
            else:
                ordinal = existing.note.ordinal
                expected_revision = existing.revision
            note, payload = _encode_input(name, content, description, tags, ordinal, provenance)
            metadata = await self._write_exact(
                binding_name, payload, expected_revision=expected_revision
            )
            return _full_from_metadata(note, metadata, self._resources)

    async def append_memory(self, name: str, content: str) -> dict[str, Any]:
        binding_name = _validated_artifact_name(name)
        _validate_append_content(content)
        async with self._lock:
            existing = await self._read_required(binding_name)
            note, payload = _encode_input(
                existing.note.name,
                existing.note.content + "\n" + content,
                existing.note.description,
                existing.note.tags,
                existing.note.ordinal,
            )
            metadata = await self._write_exact(
                binding_name, payload, expected_revision=existing.revision
            )
            return _full_from_metadata(note, metadata, self._resources)

    async def search_memory(self, tags: Sequence[str]) -> list[dict[str, Any]]:
        normalized = _validate_search_tags(tags)
        async with self._lock:
            notes = await self._load_all()
            selected = [item for item in notes if normalized.intersection(item.note.tags)]
            return [_preview(note) for note in _ordered(selected)]

    async def list_memory_tags(self) -> list[str]:
        async with self._lock:
            notes = await self._load_all()
            return sorted({tag for item in notes for tag in item.note.tags})

    async def _load_all(self) -> list[_LoadedNote]:
        try:
            values = await self._client.read_artifact_prefix(
                self._namespace,
                ARTIFACT_NAME_PREFIX,
                limit=MAXIMUM_NOTES + 1,
                max_bytes=MAXIMUM_PAYLOAD_BYTES,
            )
        except (ArtifactTransportError, ArtifactAPIError) as error:
            raise _mapped_client_error(error) from None
        return await to_thread_until_done(self._decode_batch, values, name="memory-batch-decode")

    def _decode_batch(self, values: Sequence[ArtifactValue]) -> list[_LoadedNote]:
        if len(values) > MAXIMUM_NOTES:
            raise MemoryToolError("memory_unavailable")
        result: list[_LoadedNote] = []
        previous = ""
        for value in values:
            name = value.artifact.name
            if not name.startswith(ARTIFACT_NAME_PREFIX) or name <= previous:
                raise MemoryToolError("memory_unavailable")
            result.append(_decode_value(self._namespace, name, value))
            previous = name
        if not _valid_ordinal_set(result):
            raise MemoryToolError("memory_unavailable")
        return result

    async def _read_optional(self, binding_name: str) -> _LoadedNote | None:
        try:
            value = await self._client.read_artifact(
                ArtifactRef(namespace=self._namespace, name=binding_name),
                max_bytes=MAXIMUM_PAYLOAD_BYTES,
            )
        except ArtifactAPIError as error:
            if error.code == "artifact_not_found":
                return None
            raise _mapped_client_error(error) from None
        except ArtifactTransportError as error:
            raise _mapped_client_error(error) from None
        return _decode_value(self._namespace, binding_name, value)

    async def _read_required(self, binding_name: str) -> _LoadedNote:
        value = await self._read_optional(binding_name)
        if value is None:
            raise MemoryToolError("memory_not_found")
        return value

    async def _write_exact(
        self,
        binding_name: str,
        payload: bytes,
        *,
        expected_revision: str | None,
    ) -> ArtifactWriteValue | ArtifactValue:
        target = ArtifactRef(namespace=self._namespace, name=binding_name)
        try:
            return await write_artifact_exact(
                self._client,
                target,
                data=payload,
                media_type=MEDIA_TYPE,
                expected_revision=expected_revision,
                max_bytes=MAXIMUM_PAYLOAD_BYTES,
                reject_first=lambda error: (
                    _mapped_client_error(error).code == "memory_forbidden"
                    or error.code == ARTIFACT_HISTORY_MAINTENANCE_PENDING
                    or definite_write_rejection(error)
                ),
                # Memory's current read remains authoritative after any replay
                # rejection, including a denied or unavailable replay.
                reject_replay=lambda _error: False,
            )
        except ArtifactAPIError as error:
            if error.code == "artifact_conflict":
                raise MemoryToolError("memory_changed") from None
            raise _mapped_client_error(error) from None
        except ArtifactReconciliationFailed as error:
            if error.current is not None or isinstance(
                error.read_error, ArtifactResponseLimitError
            ):
                raise MemoryToolError("memory_changed") from None
            if error.read_error is None:
                raise RuntimeError("Artifact reconciliation has no outcome") from None
            raise _mapped_client_error(error.read_error) from None


class _BaseMemoryTool:
    name: str
    description: str

    def __init__(self, session: _MemorySession, metrics: ToolMetrics) -> None:
        self._session = session
        self._metrics = metrics
        self.__name__ = self.name
        self.__doc__ = self.description

    async def close(self) -> None:
        return None

    def contractor_raw_argument_error(self, args: object) -> MemoryToolError | None:
        """Validate original ADK arguments before FunctionTool filters them."""

        if _valid_raw_arguments(self.name, args):
            return None
        error = MemoryToolError("memory_invalid")
        self._recorded(_raw_argument_metric(self.name, args)).fail(error)
        return error

    def _recorded(self, arguments: Mapping[str, Any]) -> RecordedToolCall:
        return RecordedToolCall(
            self._metrics, self.name, arguments, bound_error=_normalize_tool_error
        )


class ListMemoriesTool(_BaseMemoryTool):
    name = "list_memories"
    description = """List shared memory note previews, most recently updated first.

    Use this to discover exact names before reading or writing notes.

    Returns:
        Note metadata and descriptions without content. Use read_memory for a body.
    """

    async def __call__(self) -> list[dict[str, Any]]:
        with self._recorded({}) as call:
            result = await self._session.list_memories()
            _succeed(call, {}, {"count": len(result)})
            return result


class ReadMemoryTool(_BaseMemoryTool):
    name = "read_memory"
    description = """Read a shared memory note by its exact logical name.

    Use list_memories or search_memory to discover names. Reuse content already
    read until the note changes.

    Args:
        name: Exact logical note name in the Worker's shared memory namespace.

    Returns:
        The full note, including content, description, tags, ordinal, created_at
        and updated_at. A linked note also shows its author, kind and source_states.
        States compare local observations or assignments only. Recheck changed or
        unavailable sources before relying on the text.
    """

    async def __call__(self, name: str) -> dict[str, Any]:
        arguments = {"name": _safe_metric_name(name)}
        with self._recorded(arguments) as call:
            result = await self._session.read_memory(name)
            _succeed(call, arguments, _note_metric(result))
            return result


class WriteMemoryTool(_BaseMemoryTool):
    name = "write_memory"
    description = f"""Create or replace a shared memory note.

    Replacing or appending text clears old source links. For a linked note supply
    both kind and source_operations. Omit both for ordinary notes.
    The original creation time and ordinal are preserved.

    Args:
        name: Stable lowercase snake_case note name in the shared memory namespace.
        content: Non-empty note text; the complete encoded note is limited to 32 KiB.
        description: Preview summary, at most 512 UTF-8 bytes; defaults to empty.
        tags: {_WRITE_TAGS} Defaults to an empty list. Use list_memory_tags
            to reuse existing tags.
        kind: Optional assumption, measurement or reviewed. The author's classification.
        source_operations: Optional 1 to 4 operationId values from prior successful
            document reads. Select distinct sources in the order used in the note.

    Returns:
        The full stored note with tags, description, ordinal, created_at and updated_at.
    """

    async def __call__(
        self,
        name: str,
        content: str,
        description: str = "",
        tags: list[str] = [],  # noqa: B006 - schema requires an optional array default
        kind: str | None = None,
        source_operations: list[int] | None = None,
    ) -> dict[str, Any]:
        arguments = _mutation_metric(name, content, description, tags)
        with self._recorded(arguments) as call:
            result = await self._session.write_memory(
                name, content, description, tags, kind, source_operations
            )
            _succeed(call, arguments, _note_metric(result))
            return result


class AppendMemoryTool(_BaseMemoryTool):
    name = "append_memory"
    description = """Append a newline and text to an existing shared memory note.

    Preserves description, tags, creation time and ordinal. Clears source links
    because the added text was outside the original review.

    Args:
        name: Exact logical name of an existing note.
        content: Non-empty text to append after a newline.

    Returns:
        The full updated note with tags, description, ordinal, created_at and updated_at.
    """

    async def __call__(self, name: str, content: str) -> dict[str, Any]:
        arguments = {
            "name": _safe_metric_name(name),
            "content_bytes": _utf8_size(content),
        }
        with self._recorded(arguments) as call:
            result = await self._session.append_memory(name, content)
            _succeed(call, arguments, _note_metric(result))
            return result


class SearchMemoryTool(_BaseMemoryTool):
    name = "search_memory"
    description = f"""Find shared memory note previews matching any supplied tag.

    Use read_memory only for matches whose full content is needed.

    Args:
        tags: {_SEARCH_TAGS} Match any supplied tag exactly.

    Returns:
        Matching previews, most recently updated first, without note content.
    """

    async def __call__(self, tags: list[str]) -> list[dict[str, Any]]:
        arguments = {"tag_count": len(tags) if isinstance(tags, list) else 0}
        with self._recorded(arguments) as call:
            result = await self._session.search_memory(tags)
            _succeed(call, arguments, {"count": len(result)})
            return result


class ListMemoryTagsTool(_BaseMemoryTool):
    name = "list_memory_tags"
    description = f"""List unique tags currently used by shared memory notes.

    Returns:
        Tag strings in lexical order for reuse in search_memory or write_memory.
        Split longer lists into groups of at most {MAXIMUM_TAGS} tags per search.
    """

    async def __call__(self) -> list[str]:
        with self._recorded({}) as call:
            result = await self._session.list_memory_tags()
            _succeed(call, {}, {"count": len(result)})
            return result


def _decode_value(namespace: str, binding_name: str, value: ArtifactValue) -> _LoadedNote:
    if (
        value.artifact.namespace != namespace
        or value.artifact.name != binding_name
        or value.artifact.revision is None
        or value.media_type != MEDIA_TYPE
        or not _valid_server_time(value.binding_created_at)
        or not _valid_server_time(value.revision_created_at)
        or value.revision_created_at < value.binding_created_at
    ):
        raise MemoryToolError("memory_unavailable")
    try:
        note = decode_note(binding_name, value.data)
    except MemoryCodecError:
        raise MemoryToolError("memory_unavailable") from None
    revision = value.artifact.revision
    if not (revision is not None):
        raise RuntimeError("Expected revision is not None")
    return _LoadedNote(
        note=note,
        binding_created_at=value.binding_created_at,
        revision_created_at=value.revision_created_at,
        revision=revision,
    )


def _encode_input(
    name: str,
    content: str,
    description: str,
    tags: Sequence[str],
    ordinal: int,
    provenance: MemoryProvenance | None = None,
) -> tuple[StoredMemoryNote, bytes]:
    if not isinstance(tags, (list, tuple)):
        raise MemoryToolError("memory_invalid", reason=REASON_TAGS)
    try:
        note = normalize_note(
            StoredMemoryNote(
                schema_version=SCHEMA_VERSION,
                name=name,
                content=content,
                description=description,
                tags=tuple(tags),
                ordinal=ordinal,
                provenance=provenance,
            )
        )
        return note, encode_note(note)
    except MemoryCodecError as error:
        code = "memory_too_large" if error.reason == REASON_PAYLOAD_TOO_LARGE else "memory_invalid"
        raise MemoryToolError(code, reason=error.reason) from None
    except TypeError:
        raise MemoryToolError("memory_invalid", reason=REASON_TAGS) from None


def _validated_artifact_name(name: str) -> str:
    try:
        return artifact_name(name)
    except MemoryCodecError:
        raise MemoryToolError("memory_invalid", reason=REASON_NAME) from None


def _validate_append_content(content: str) -> None:
    if type(content) is not str or not content:
        raise MemoryToolError("memory_invalid", reason=REASON_CONTENT)
    try:
        content.encode("utf-8")
    except UnicodeEncodeError:
        raise MemoryToolError("memory_invalid", reason=REASON_CONTENT) from None


def _validate_search_tags(tags: Sequence[str]) -> set[str]:
    if not isinstance(tags, (list, tuple)):
        raise MemoryToolError("memory_invalid", reason="search_tags") from None
    values = tuple(tags)
    if not values:
        raise MemoryToolError("memory_invalid", reason="search_tags")
    try:
        note = normalize_note(
            StoredMemoryNote(
                schema_version=SCHEMA_VERSION,
                name="search_validation",
                content="x",
                description="",
                tags=values,
                ordinal=0,
            )
        )
    except MemoryCodecError:
        raise MemoryToolError("memory_invalid", reason="search_tags") from None
    if len(note.tags) != len(values):
        raise MemoryToolError("memory_invalid", reason="search_tags")
    return set(note.tags)


def _ordered(notes: Sequence[_LoadedNote]) -> list[_LoadedNote]:
    # Stable sorts express the exact mixed-direction total order without
    # converting server timestamps to lossy numeric values.
    result = sorted(notes, key=lambda item: item.note.name)
    result.sort(key=lambda item: item.note.ordinal, reverse=True)
    result.sort(key=lambda item: item.revision_created_at, reverse=True)
    return result


def _valid_ordinal_set(notes: Sequence[_LoadedNote]) -> bool:
    return {item.note.ordinal for item in notes} == set(range(len(notes)))


_RAW_ARGUMENT_FIELDS = MappingProxyType(
    {
        "list_memories": ({}, {}),
        "read_memory": ({"name": "string"}, {}),
        "write_memory": (
            {"name": "string", "content": "string"},
            {
                "description": "string",
                "tags": "string_list",
                "kind": "string",
                "source_operations": "operations",
            },
        ),
        "append_memory": ({"name": "string", "content": "string"}, {}),
        "search_memory": ({"tags": "string_list"}, {}),
        "list_memory_tags": ({}, {}),
    }
)


def _valid_raw_arguments(tool_name: str, args: object) -> bool:
    if type(args) is not dict or tool_name not in _RAW_ARGUMENT_FIELDS:
        return False
    required, optional = _RAW_ARGUMENT_FIELDS[tool_name]
    if not set(required).issubset(args) or set(args) - set(required) - set(optional):
        return False
    fields = dict(required)
    fields.update(optional)
    for name, value in args.items():
        expected = fields[name]
        if expected == "string" and type(value) is not str:
            return False
        if expected == "operations" and (
            type(value) is not list
            or not 1 <= len(value) <= MAXIMUM_SOURCES
            or any(type(n) is not int for n in value)
        ):
            return False
        if expected == "string_list" and (
            type(value) is not list or any(type(item) is not str for item in value)
        ):
            return False
    return True


def _raw_argument_metric(tool_name: str, args: object) -> dict[str, Any]:
    raw = args if isinstance(args, Mapping) else {}
    if tool_name == "write_memory":
        return _mutation_metric(
            raw.get("name"),
            raw.get("content"),
            raw.get("description"),
            raw.get("tags"),
        )
    if tool_name == "append_memory":
        return {
            "name": _safe_metric_name(raw.get("name")),
            "content_bytes": _utf8_size(raw.get("content")),
        }
    if tool_name == "read_memory":
        return {"name": _safe_metric_name(raw.get("name"))}
    if tool_name == "search_memory":
        tags = raw.get("tags")
        return {"tag_count": len(tags) if isinstance(tags, list | tuple) else 0}
    return {}


def _source_state(source: ArtifactRef, resources: ToolResources | None) -> str:
    if resources is None:
        return "unavailable"
    # No store probes. Check the latest confirmed local version first, then
    # an unambiguous exact assignment. A link is never a read grant.
    versions = resources.selected_versions
    try:
        known = versions.current(source.namespace, source.name) or versions.selected(
            source.namespace, source.name
        )
    except ToolInputError:
        return "unavailable"
    if known is None:
        return "unavailable"
    return "matches" if known == source else "changed"


def _full(note: _LoadedNote, resources: ToolResources | None = None) -> dict[str, Any]:
    projection = full_projection(note.note, note.binding_created_at, note.revision_created_at)
    result: dict[str, Any] = {
        "name": projection.name,
        "content": projection.content,
        "description": projection.description,
        "tags": list(projection.tags),
        "ordinal": projection.ordinal,
        "created_at": _timestamp(projection.created_at),
        "updated_at": _timestamp(projection.updated_at),
    }
    if origin := note.note.provenance:
        result["provenance"] = {
            "author": origin.author,
            "kind": origin.kind,
            "source_states": [_source_state(source, resources) for source in origin.sources],
        }
    return result


def _preview(note: _LoadedNote) -> dict[str, Any]:
    projection = preview_projection(note.note, note.binding_created_at, note.revision_created_at)
    return {
        "name": projection.name,
        "description": projection.description,
        "tags": list(projection.tags),
        "ordinal": projection.ordinal,
        "created_at": _timestamp(projection.created_at),
        "updated_at": _timestamp(projection.updated_at),
    }


def _full_from_metadata(
    note: StoredMemoryNote, metadata: ArtifactWriteValue | ArtifactValue, resources: ToolResources
) -> dict[str, Any]:
    if (
        not _valid_server_time(metadata.binding_created_at)
        or not _valid_server_time(metadata.revision_created_at)
        or metadata.revision_created_at < metadata.binding_created_at
    ):
        raise MemoryToolError("memory_unavailable")
    revision = metadata.artifact.require_exact().revision
    if not (revision is not None):
        raise RuntimeError("Expected revision is not None")
    return _full(
        _LoadedNote(
            note=note,
            binding_created_at=metadata.binding_created_at,
            revision_created_at=metadata.revision_created_at,
            revision=revision,
        ),
        resources,
    )


def _valid_server_time(value: datetime) -> bool:
    return value.tzinfo is not None and value.utcoffset() is not None


def _timestamp(value: datetime) -> str:
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _mutation_metric(
    name: str, content: object, description: object, tags: object
) -> dict[str, Any]:
    return {
        "name": _safe_metric_name(name),
        "content_bytes": _utf8_size(content),
        "description_bytes": _utf8_size(description),
        "tag_count": len(tags) if isinstance(tags, (list, tuple)) else 0,
    }


def _note_metric(result: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "name": result.get("name"),
        "content_bytes": _utf8_size(result.get("content", "")),
        "description_bytes": _utf8_size(result.get("description", "")),
        "tag_count": len(result.get("tags", ()))
        if isinstance(result.get("tags"), (list, tuple))
        else 0,
    }


def _utf8_size(value: object) -> int:
    if not isinstance(value, str):
        return 0
    try:
        return len(value.encode("utf-8"))
    except UnicodeEncodeError:
        return 0


def _safe_metric_name(value: object) -> str:
    if not isinstance(value, str):
        return "[invalid]"
    try:
        artifact_name(value)
    except MemoryCodecError:
        return "[invalid]"
    return value


def _mapped_client_error(error: Exception) -> MemoryToolError:
    if isinstance(error, ArtifactAPIError) and error.code in {
        "allocation_not_found",
        "allocation_write_fenced",
        "artifact_access_denied",
    }:
        return MemoryToolError("memory_forbidden")
    if isinstance(error, ArtifactAPIError) and error.code == "artifact_limit_exceeded":
        # The Run can store no further Artifact revision, so no note write succeeds.
        return MemoryToolError("memory_namespace_full")
    # Everything else, including retained-history pressure on one note's
    # binding (artifact_history_protected, artifact_history_maintenance_pending),
    # leaves the note unavailable, never the Namespace full (MEM-R72).
    return MemoryToolError("memory_unavailable")


def _normalize_tool_error(error: Exception) -> MemoryToolError:
    if isinstance(error, MemoryToolError):
        return MemoryToolError(error.code, reason=error.reason)
    return MemoryToolError("memory_unavailable")


def _succeed(
    call: RecordedToolCall, arguments: Mapping[str, Any], result: Mapping[str, Any]
) -> None:
    diagnostics = dict(arguments)
    for name in ("count", "content_bytes", "description_bytes", "tag_count"):
        if name in result:
            diagnostics[f"result_{name}"] = result[name]
    call.succeed(result, arguments=diagnostics)
