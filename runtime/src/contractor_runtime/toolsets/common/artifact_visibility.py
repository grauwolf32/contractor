"""Shared model-facing visibility rules for Artifact-backed Toolsets."""

from __future__ import annotations

from collections.abc import Iterable

from contractor_runtime.contracts import ArtifactRef
from contractor_runtime.contracts.artifacts import (
    MODEL_HIDDEN_NAMESPACES,
)
from contractor_runtime.contracts.artifacts import (
    is_model_hidden_binding as is_model_hidden_binding,
)


class ModelArtifactAccessError(ValueError):
    code = "artifact_access_denied"
    retryable = False

    def __init__(self) -> None:
        super().__init__("artifact is reserved for a purpose-specific Toolset")


def require_model_visible_binding(namespace: object, name: object) -> None:
    if is_model_hidden_binding(namespace, name):
        raise ModelArtifactAccessError


def require_model_visible_namespace(namespace: object) -> None:
    """Reject a Namespace whose every binding is hidden from model tools."""

    if isinstance(namespace, str) and namespace in MODEL_HIDDEN_NAMESPACES:
        raise ModelArtifactAccessError


def model_visible_exact_refs(refs: Iterable[ArtifactRef]) -> tuple[ArtifactRef, ...]:
    return tuple(ref for ref in refs if not is_model_hidden_binding(ref.namespace, ref.name))


def artifact_observation_cursor(client: object) -> int:
    value = getattr(client, "observation_cursor", 0)
    if type(value) is not int or value < 0:
        raise TypeError("ArtifactClient observation cursor must be a non-negative integer")
    return value


def model_visible_observations_since(client: object, cursor: int) -> tuple[ArtifactRef, ...]:
    observed = getattr(client, "observed_exact_refs_since", None)
    if not callable(observed):
        return ()
    return model_visible_exact_refs(observed(cursor))


def clear_artifact_observations(client: object) -> None:
    clear = getattr(client, "clear_observations", None)
    if callable(clear):
        clear()


class ArtifactObservingTool:
    """Expose model-visible Artifact observations of the tool's ArtifactClient."""

    _client: object

    def _observed_artifact_client(self) -> object:
        return self._client

    @property
    def known_exact_refs(self) -> tuple[ArtifactRef, ...]:
        client = self._observed_artifact_client()
        return model_visible_exact_refs(getattr(client, "known_exact_refs", ()))

    @property
    def artifact_observation_cursor(self) -> int:
        return artifact_observation_cursor(self._observed_artifact_client())

    def observed_exact_refs_since(self, cursor: int) -> tuple[ArtifactRef, ...]:
        return model_visible_observations_since(self._observed_artifact_client(), cursor)

    def clear_artifact_observations(self) -> None:
        clear_artifact_observations(self._observed_artifact_client())
