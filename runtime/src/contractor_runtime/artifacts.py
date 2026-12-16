"""Allocation-bound client for the Control Plane private Artifact API.

The module also holds what every client of that API shares: its transport,
error model and response checks. Finding proposals
(:mod:`contractor_runtime.finding_proposals`) and model recovery
(:mod:`contractor_runtime.llm.recovery`) have clients of their own.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Literal, Protocol

from pydantic import Field

from contractor_runtime import threads
from contractor_runtime._allocation_errors import (
    ArtifactAPIError as ArtifactAPIError,
)
from contractor_runtime._allocation_errors import (
    ArtifactClientError as ArtifactClientError,
)
from contractor_runtime._allocation_errors import (
    ArtifactResponseLimitError as ArtifactResponseLimitError,
)
from contractor_runtime._allocation_errors import (
    ArtifactTransportError as ArtifactTransportError,
)
from contractor_runtime._bulk_rpc import PayloadDownload
from contractor_runtime.contracts.artifacts import (
    CHECKPOINT_NAMESPACE,
    ArtifactListResult,
    ArtifactMetadataResult,
    ArtifactRef,
    ArtifactWriteResult,
    validate_artifact_name,
    validate_media_type,
)
from contractor_runtime.contracts.base import (
    ARTIFACT_LIST_CURSOR_PATTERN,
    NAME_PATTERN,
    RESOURCE_ID_PATTERN,
    is_blank,
    parse_private_rpc_origin,
    trim_whitespace,
)
from contractor_runtime.contracts.codec import PrivateProtocolDecodeError, decode_private_projection
from contractor_runtime.contracts.grpc_wire.bulk import ArtifactPayloadMetadata
from contractor_runtime.shared_config import artifact_list_max_items, artifact_payload_max_bytes

if TYPE_CHECKING:
    from contractor_runtime._rpc_connections import RPCConnections
    from contractor_runtime.archive_cache import ImmutableArchiveCache

# A private Artifact API answer to a CAS write whose binding's retained
# history needs more maintenance than one Server transaction may do. The write
# stored nothing and the Server committed one maintenance pass before it
# answered, so the same write may be sent again (ART-R127).
ARTIFACT_HISTORY_MAINTENANCE_PENDING = "artifact_history_maintenance_pending"


class ArtifactTransport(Protocol):
    async def check_result_artifacts(self, allocation_id: str, value: Mapping) -> Mapping: ...

    async def planner_operation(
        self, allocation_id: str, value: Mapping, *, timeout_seconds: float
    ) -> Mapping: ...

    async def gateway_recovery(self, allocation_id: str, value: Mapping) -> Mapping: ...

    async def submit_audit_evidence(self, allocation_id: str, value: Mapping) -> Mapping: ...

    async def submit_audit_judgments(self, allocation_id: str, value: Mapping) -> Mapping: ...

    async def mutate_sitemap(self, allocation_id: str, value: Mapping) -> Mapping: ...

    async def snapshot_sitemap(self, allocation_id: str, value: Mapping) -> Mapping: ...

    async def collect_sitemap(self, allocation_id: str, value: Mapping) -> Mapping: ...

    async def list_artifacts(self, allocation_id: str, value: Mapping) -> dict: ...

    async def read_artifact_metadata(self, allocation_id: str, value: Mapping) -> dict: ...

    async def check_artifact_access(self, allocation_id: str, value: Mapping) -> Mapping: ...

    async def read_assistant_view(self, allocation_id: str, value: Mapping) -> Mapping: ...

    async def read_review_summary(self, allocation_id: str) -> Mapping: ...

    async def list_findings(self, allocation_id: str, value: Mapping) -> Mapping: ...

    async def read_finding(self, allocation_id: str, value: Mapping) -> Mapping: ...

    async def select_findings(self, allocation_id: str, value: Mapping) -> Mapping: ...

    async def read_artifact(
        self, allocation_id: str, value: Mapping, *, max_response_bytes: int
    ) -> PayloadDownload: ...

    async def read_prefix_batch(
        self, allocation_id: str, value: Mapping, *, max_item_bytes: int, max_total_bytes: int
    ) -> list[PayloadDownload]: ...

    async def write_artifact(
        self, allocation_id: str, value: Mapping, data: bytes
    ) -> ArtifactPayloadMetadata: ...

    async def submit_finding(self, allocation_id: str, submission) -> Mapping: ...


@dataclass(frozen=True, slots=True)
class ArtifactValue:
    artifact: ArtifactRef
    media_type: str
    data: bytes = field(repr=False)
    binding_created_at: datetime
    revision_created_at: datetime


class ArtifactWriteValue(ArtifactWriteResult):
    """Trusted response metadata plus the unchanged public wire projection."""

    binding_created_at: datetime = Field(exclude=True)
    revision_created_at: datetime = Field(exclude=True)


@dataclass(frozen=True, slots=True)
class ArtifactReadTarget:
    """An explicitly selected Project operation; its scope ID stays on the Server."""

    scope: Literal["project"]
    operation: str

    def __post_init__(self) -> None:
        if self.scope != "project" or (
            type(self.operation) is not str or NAME_PATTERN.fullmatch(self.operation) is None
        ):
            raise ValueError("artifact read target is invalid")


class ArtifactClient:
    """Read the allocation's Run or an explicitly granted Project binding.

    Listing and writing always use the current Run. Project reads do not enter
    the Run's exact-reference provenance journal.
    """

    def __init__(
        self,
        allocation_id: str,
        transport: ArtifactTransport,
        *,
        archive_cache: ImmutableArchiveCache | None = None,
        archive_trust_domain: str = "",
    ) -> None:
        self.archive_cache = archive_cache
        self.archive_trust_domain = archive_trust_domain
        if (
            not isinstance(allocation_id, str)
            or RESOURCE_ID_PATTERN.fullmatch(allocation_id) is None
        ):
            raise ValueError("allocation ID is invalid")
        self._allocation_id = allocation_id
        self._transport = transport
        self._known_exact_refs: dict[tuple[str, str], ArtifactRef] = {}
        self._observed_exact_refs: list[ArtifactRef] = []

    @property
    def allocation_id(self) -> str:
        """Return the immutable allocation scope used by every request."""
        return self._allocation_id

    @property
    def transport(self) -> ArtifactTransport:
        """Return the allocation transport, which the other private API clients share."""
        return self._transport

    @property
    def known_exact_refs(self) -> tuple[ArtifactRef, ...]:
        return tuple(self._known_exact_refs.values())

    @property
    def observation_cursor(self) -> int:
        """Return an allocation-local cursor for invocation-scoped provenance."""

        return len(self._observed_exact_refs)

    def observed_exact_refs_since(self, cursor: int) -> tuple[ArtifactRef, ...]:
        if type(cursor) is not int or cursor < 0 or cursor > len(self._observed_exact_refs):
            raise ValueError("artifact observation cursor is invalid")
        return tuple(self._observed_exact_refs[cursor:])

    def clear_observations(self) -> None:
        """Discard a completed invocation journal without losing latest refs."""

        self._observed_exact_refs.clear()

    def observe_cached_read(self, ref: ArtifactRef) -> None:
        """Record a verified cache hit as this allocation's exact content observation."""

        self._remember(ref.require_exact())

    async def list_artifact_page(
        self,
        namespace: str | None = None,
        *,
        limit: int,
        cursor: str | None = None,
    ) -> ArtifactListResult:
        """Return one page of model-visible versionless refs (ART-R47).

        The Server excludes Run system and model-hidden bindings before the
        limit, so every page except the last holds exactly ``limit`` refs.
        Pass the returned ``next_cursor`` with the same namespace for the next
        page; it is ``None`` on the last page.
        """

        query: list[tuple[str, str]] = []
        if namespace is not None:
            validate_artifact_name("namespace", namespace)
            query.append(("namespace", namespace))
        _validate_list_limit(limit)
        query.append(("limit", str(limit)))
        if cursor is not None:
            if type(cursor) is not str or ARTIFACT_LIST_CURSOR_PATTERN.fullmatch(cursor) is None:
                raise ValueError("artifact list cursor is invalid")
            query.append(("cursor", cursor))
        result = await self._list(query)
        if len(result.artifacts) > limit or any(
            namespace is not None and ref.namespace != namespace for ref in result.artifacts
        ):
            raise ArtifactTransportError("Artifact API returned an invalid list page")
        if result.next_cursor is not None and len(result.artifacts) != limit:
            raise ArtifactTransportError("Artifact API returned a short list page with a cursor")
        return result

    async def list_artifact_prefix(
        self, namespace: str, name_prefix: str, *, limit: int
    ) -> list[ArtifactRef]:
        """Return at most ``limit`` refs of one namespace whose names start
        with ``name_prefix``, for trusted adapters such as Memory. Callers
        checking a quota request one extra ref to detect overflow."""

        validate_artifact_name("namespace", namespace)
        validate_artifact_name("name prefix", name_prefix)
        _validate_list_limit(limit)
        result = await self._list(
            [("namespace", namespace), ("namePrefix", name_prefix), ("limit", str(limit))]
        )
        if (
            result.next_cursor is not None
            or len(result.artifacts) > limit
            or any(
                ref.namespace != namespace or not ref.name.startswith(name_prefix)
                for ref in result.artifacts
            )
        ):
            raise ArtifactTransportError("Artifact API returned an invalid filtered list")
        return result.artifacts

    async def _list(self, query: list[tuple[str, str]]) -> ArtifactListResult:
        value = {key: int(item) if key == "limit" else item for key, item in query}
        response = await self._transport.list_artifacts(self.allocation_id, value)
        try:
            return await threads.to_thread_until_done(
                decode_private_projection,
                ArtifactListResult,
                response,
                name="artifact-list-validation",
            )
        except PrivateProtocolDecodeError:
            raise ArtifactTransportError("Artifact API returned an invalid list response") from None

    async def read_artifact_metadata(
        self, ref: ArtifactRef, *, target: ArtifactReadTarget | None = None
    ) -> ArtifactMetadataResult:
        """Return the exact revision, media type and size ``read_artifact`` of
        ``ref`` would return, without downloading the payload (ART-R116).

        The result is not a content observation: only a payload read records
        the exact revision for invocation provenance.
        """

        value = self._target_value(ref, target=target)
        response = await self._transport.read_artifact_metadata(self.allocation_id, value)
        try:
            result = await threads.to_thread_until_done(
                decode_private_projection,
                ArtifactMetadataResult,
                response,
                name="artifact-metadata-validation",
            )
        except (PrivateProtocolDecodeError, RecursionError):
            raise ArtifactTransportError(
                "Artifact API returned invalid artifact metadata"
            ) from None
        exact = result.artifact
        if (
            exact.namespace != ref.namespace
            or exact.name != ref.name
            or (ref.revision is not None and exact.revision != ref.revision)
            or not 0 <= result.size <= artifact_payload_max_bytes()
        ):
            raise ArtifactTransportError("Artifact API metadata does not match the requested ref")
        return result

    async def read_artifact(
        self,
        ref: ArtifactRef,
        *,
        max_bytes: int | None = None,
        target: ArtifactReadTarget | None = None,
        checkpoint: bool = False,
    ) -> ArtifactValue:
        if checkpoint != (ref.namespace == CHECKPOINT_NAMESPACE) or (
            checkpoint and (target is not None or ref.revision is None)
        ):
            raise ValueError("Invalid checkpoint read")
        if max_bytes is None:
            max_bytes = artifact_payload_max_bytes()
        if type(max_bytes) is not int or not 0 < max_bytes <= artifact_payload_max_bytes():
            raise ValueError("artifact read byte limit is invalid")
        value = self._target_value(ref, target=target)
        if checkpoint:
            value["operation"] = "checkpoint"
        response = await self._transport.read_artifact(
            self.allocation_id, value, max_response_bytes=max_bytes
        )
        metadata = self._download_metadata(response, max_bytes)
        if (
            metadata.artifact.namespace != ref.namespace
            or metadata.artifact.name != ref.name
            or (ref.revision is not None and metadata.artifact.revision != ref.revision)
        ):
            raise ArtifactTransportError("Artifact RPC payload does not match the request")
        if target is None and not checkpoint:
            self._remember(metadata.artifact)
        return self._download_value(metadata, response.data)

    async def read_artifact_prefix(
        self, namespace: str, name_prefix: str, *, limit: int, max_bytes: int
    ) -> list[ArtifactValue]:
        """Read a bounded current Run prefix, publishing refs only after complete validation."""
        validate_artifact_name("namespace", namespace)
        validate_artifact_name("name prefix", name_prefix)
        _validate_list_limit(limit)
        maximum = artifact_payload_max_bytes()
        if type(max_bytes) is not int or not 0 < max_bytes <= maximum:
            raise ValueError("artifact read byte limit is invalid")
        downloads = await self._transport.read_prefix_batch(
            self.allocation_id,
            {"namespace": namespace, "namePrefix": name_prefix, "limit": limit},
            max_item_bytes=max_bytes,
            max_total_bytes=maximum,
        )
        if not isinstance(downloads, list) or len(downloads) > limit:
            raise ArtifactTransportError("Artifact RPC returned an invalid batch")
        results = []
        previous = ""
        for response in downloads:
            metadata = self._download_metadata(response, min(max_bytes, maximum))
            ref = metadata.artifact
            if (
                ref.namespace != namespace
                or not ref.name.startswith(name_prefix)
                or ref.name <= previous
            ):
                raise ArtifactTransportError("Artifact RPC returned an invalid batch binding")
            maximum -= metadata.size
            previous = ref.name
            results.append(self._download_value(metadata, response.data))
        for item in results:
            self._remember(item.artifact)
        return results

    def _download_metadata(
        self, response: PayloadDownload, max_bytes: int
    ) -> ArtifactPayloadMetadata:
        if not isinstance(response, PayloadDownload) or not isinstance(response.data, bytes):
            raise ArtifactTransportError("Artifact RPC returned an invalid payload result")
        if len(response.data) > max_bytes:
            raise ArtifactResponseLimitError("Artifact payload exceeds the read limit")
        metadata = self._payload_metadata(response.metadata)
        if metadata.size != len(response.data):
            raise ArtifactTransportError("Artifact RPC payload does not match the request")
        return metadata

    @staticmethod
    def _download_value(metadata: ArtifactPayloadMetadata, data: bytes) -> ArtifactValue:
        return ArtifactValue(
            artifact=metadata.artifact,
            media_type=metadata.media_type,
            data=data,
            binding_created_at=metadata.binding_created_at,
            revision_created_at=metadata.revision_created_at,
        )

    @staticmethod
    def _payload_metadata(value: object) -> ArtifactPayloadMetadata:
        if not isinstance(value, ArtifactPayloadMetadata):
            raise ArtifactTransportError("Artifact RPC returned invalid payload metadata")
        return value

    async def check_artifact_access(self, ref: ArtifactRef, *, target: ArtifactReadTarget) -> None:
        """Recheck current operation authority without resolving content/history."""

        if not isinstance(target, ArtifactReadTarget):
            raise ValueError("artifact read target is invalid")
        if ref.revision is not None:
            raise ValueError("artifact access target must be versionless")
        self._target_value(ref, target=target)
        response = await self._transport.check_artifact_access(
            self.allocation_id,
            {
                "artifact": ref.model_dump(mode="json", by_alias=True, exclude_none=True),
                "scope": "project",
                "operation": target.operation,
            },
        )
        if response != {}:
            raise ArtifactTransportError("Artifact API returned an invalid access response")

    async def write_artifact(
        self,
        target: ArtifactRef,
        *,
        data: bytes,
        media_type: str,
        expected_revision: str | None,
        checkpoint: bool = False,
    ) -> ArtifactWriteValue:
        if checkpoint != (target.namespace == CHECKPOINT_NAMESPACE) or (
            checkpoint and expected_revision is not None
        ):
            raise ValueError("Invalid checkpoint write")
        if target.revision is not None:
            raise ValueError("artifact write target must be versionless")
        if not isinstance(data, bytes):
            raise TypeError("artifact payload must be bytes")
        if len(data) > artifact_payload_max_bytes():
            raise ValueError("artifact payload exceeds the configured Artifact limit")
        validate_media_type(media_type)
        value = {**self._target_value(target), "mediaType": media_type, "size": len(data)}
        if expected_revision is None:
            value["createOnly"] = True
        else:
            if not isinstance(expected_revision, str) or is_blank(expected_revision):
                raise ValueError("expected revision is invalid")
            value["expectedRevision"] = expected_revision
        if checkpoint:
            value["purpose"] = "checkpoint"
        response = await self._transport.write_artifact(self.allocation_id, value, data)
        # No await between a validated write receipt and recording the exact ref.
        metadata = self._payload_metadata(response)
        if (
            metadata.artifact.namespace != target.namespace
            or metadata.artifact.name != target.name
            or metadata.media_type != media_type
            or metadata.size != len(data)
        ):
            raise ArtifactTransportError("Artifact RPC write response does not match the request")
        if not checkpoint:
            self._remember(metadata.artifact)
        return ArtifactWriteValue(
            apiVersion="contractor/v1alpha1",
            artifact=metadata.artifact,
            mediaType=metadata.media_type,
            size=metadata.size,
            binding_created_at=metadata.binding_created_at,
            revision_created_at=metadata.revision_created_at,
        )

    def _remember(self, ref: ArtifactRef) -> None:
        revision = ref.require_exact().revision
        if not (revision is not None):
            raise RuntimeError("Expected revision is not None")
        self._known_exact_refs[(ref.namespace, ref.name)] = ref
        self._observed_exact_refs.append(ref)

    @staticmethod
    def _target_value(ref: ArtifactRef, *, target: ArtifactReadTarget | None = None) -> dict:
        if not isinstance(ref, ArtifactRef):
            raise ValueError("artifact ref is invalid")
        ref = ArtifactRef.model_validate(
            ref.model_dump(mode="json", by_alias=True, exclude_none=True)
        )
        value = {"artifact": ref.model_dump(mode="json", by_alias=True, exclude_none=True)}
        if target is not None:
            if not isinstance(target, ArtifactReadTarget):
                raise ValueError("artifact read target is invalid")
            value.update(scope=target.scope, operation=target.operation)
        return value


class MTLSArtifactTransport:
    """Named private RPCs over independently owned verified domain/bulk channels."""

    def __init__(
        self,
        base_url: str,
        rpc_connections: RPCConnections,
        bulk_connections: RPCConnections,
        timeout_seconds: float,
        runtime_instance_id: str,
    ) -> None:
        parse_private_rpc_origin("Artifact RPC URL", base_url)
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("Artifact RPC timeout must be finite and positive")
        if (
            is_blank(runtime_instance_id)
            or runtime_instance_id != trim_whitespace(runtime_instance_id)
            or len(runtime_instance_id) > 256
        ):
            raise ValueError("Runtime Agent instance ID is invalid")
        from contractor_runtime._allocation_rpc import AllocationRPC
        from contractor_runtime._bulk_rpc import BulkRPC

        origin = base_url.rstrip("/")
        self._rpc = AllocationRPC(rpc_connections, origin, runtime_instance_id, timeout_seconds)
        self._bulk = BulkRPC(bulk_connections, origin, runtime_instance_id, timeout_seconds)

    async def check_result_artifacts(self, allocation_id, value):
        return await self._rpc.check_result_artifacts(allocation_id, value)

    async def planner_operation(self, allocation_id, value, *, timeout_seconds):
        return await self._rpc.planner_operation(
            allocation_id, value, timeout_seconds=timeout_seconds
        )

    async def gateway_recovery(self, allocation_id, value):
        return await self._rpc.gateway_recovery(allocation_id, value)

    async def submit_audit_evidence(self, allocation_id, value):
        return await self._rpc.submit_audit_evidence(allocation_id, value)

    async def submit_audit_judgments(self, allocation_id, value):
        return await self._rpc.submit_audit_judgments(allocation_id, value)

    async def mutate_sitemap(self, allocation_id, value):
        return await self._rpc.mutate_sitemap(allocation_id, value)

    async def snapshot_sitemap(self, allocation_id, value):
        return await self._rpc.snapshot_sitemap(allocation_id, value)

    async def collect_sitemap(self, allocation_id, value):
        return await self._rpc.collect_sitemap(allocation_id, value)

    async def list_artifacts(self, allocation_id, value):
        return await self._rpc.list_artifacts(allocation_id, value)

    async def read_artifact_metadata(self, allocation_id, value):
        return await self._rpc.read_artifact_metadata(allocation_id, value)

    async def check_artifact_access(self, allocation_id, value):
        return await self._rpc.check_artifact_access(allocation_id, value)

    async def read_assistant_view(self, allocation_id, value):
        return await self._rpc.read_assistant_view(allocation_id, value)

    async def read_review_summary(self, allocation_id):
        return await self._rpc.read_review_summary(allocation_id)

    async def list_findings(self, allocation_id, value):
        return await self._rpc.list_findings(allocation_id, value)

    async def read_finding(self, allocation_id, value):
        return await self._rpc.read_finding(allocation_id, value)

    async def select_findings(self, allocation_id, value):
        return await self._rpc.select_findings(allocation_id, value)

    async def read_artifact(self, allocation_id, value, *, max_response_bytes):
        return await self._bulk.read_artifact(
            allocation_id, value, max_response_bytes=max_response_bytes
        )

    async def read_prefix_batch(self, allocation_id, value, *, max_item_bytes, max_total_bytes):
        return await self._bulk.read_prefix_batch(
            allocation_id, value, max_item_bytes=max_item_bytes, max_total_bytes=max_total_bytes
        )

    async def write_artifact(self, allocation_id, value, data):
        return await self._bulk.write_artifact(allocation_id, value, data)

    async def submit_finding(self, allocation_id, submission):
        return await self._bulk.submit_finding(allocation_id, submission)


def _validate_list_limit(limit: int) -> None:
    if type(limit) is not int or not 1 <= limit <= artifact_list_max_items():
        raise ValueError("artifact list limit is invalid")
