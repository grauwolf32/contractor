"""Bounded exact-byte CAS recovery; domain errors remain with each consumer."""

from __future__ import annotations

from collections.abc import Callable

from contractor_runtime.artifacts import (
    ArtifactAPIError,
    ArtifactClient,
    ArtifactTransportError,
    ArtifactValue,
)
from contractor_runtime.contracts import ArtifactRef, ArtifactWriteResult
from contractor_runtime.contracts.artifacts import validate_artifact_name, validate_media_type
from contractor_runtime.core.input_errors import ToolInputError
from contractor_runtime.toolsets.common.artifact_visibility import require_model_visible_binding

AUTHORITY_DENIALS = frozenset({"allocation_write_fenced", "artifact_access_denied"})


BINDING_FORMAT = (
    "Use 1 to 128 ASCII letters, digits, dots, underscores or hyphens. "
    "Start with a letter or digit. Paths are invalid."
)
MEDIA_TYPE_FORMAT = (
    "Use lowercase type/subtype without parameters or wildcards, e.g. text/markdown "
    "(up to 255 characters)."
)


def validate_model_binding(namespace: str, name: str, *, name_field: str = "name") -> None:
    """Validate visible bindings before selection, I/O or write reservation."""
    require_model_visible_binding(namespace, name)
    for field, value in (("namespace", namespace), (name_field, name)):
        try:
            validate_artifact_name(field, value)
        except ValueError:
            raise ToolInputError(f"Invalid {field}. {BINDING_FORMAT}") from None


def model_write_target(namespace: str, name: str, media_type: str) -> ArtifactRef:
    """Check the model's destination before reading payloads or reserving writes."""
    validate_model_binding(namespace, name)
    try:
        validate_media_type(media_type)
    except ValueError:
        raise ToolInputError(f"Invalid media_type. {MEDIA_TYPE_FORMAT}") from None
    return ArtifactRef(namespace=namespace, name=name)


def definite_write_rejection(error: ArtifactAPIError) -> bool:
    return error.code in AUTHORITY_DENIALS or not (error.server_failure or error.transient_failure)


class ArtifactReconciliationFailed(Exception):
    """Keep a failed current read distinct from a proven payload mismatch."""

    def __init__(
        self,
        *,
        current: ArtifactValue | None = None,
        read_error: ArtifactAPIError | ArtifactTransportError | None = None,
    ) -> None:
        super().__init__("Artifact write could not be reconciled")
        self.current = current
        self.read_error = read_error


async def write_artifact_exact(
    client: ArtifactClient,
    target: ArtifactRef,
    *,
    data: bytes,
    media_type: str,
    expected_revision: str | None,
    max_bytes: int,
    reject_first: Callable[[ArtifactAPIError], bool],
    reject_replay: Callable[[ArtifactAPIError], bool],
) -> ArtifactWriteResult | ArtifactValue:
    """PUT once, replay ambiguous bytes once, then inspect bounded current state.

    A definite first rejection propagates directly. Consumers decide whether a
    rejected replay is authoritative or requires a current read, and translate
    reconciliation failures into their own errors. Cancellation propagates.
    """

    async def put() -> ArtifactWriteResult:
        return await client.write_artifact(
            target, data=data, media_type=media_type, expected_revision=expected_revision
        )

    try:
        return await put()
    except ArtifactAPIError as error:
        if reject_first(error):
            raise
    except ArtifactTransportError:
        pass

    try:
        return await put()
    except ArtifactAPIError as error:
        if reject_replay(error):
            raise
    except ArtifactTransportError:
        pass

    try:
        current = await client.read_artifact(target, max_bytes=max_bytes)
    except (ArtifactAPIError, ArtifactTransportError) as error:
        raise ArtifactReconciliationFailed(read_error=error) from None
    if current.media_type == media_type and current.data == data:
        return current
    raise ArtifactReconciliationFailed(current=current)
