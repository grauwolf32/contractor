"""Lock-guarded sessions over one document written to a CAS Artifact binding."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import Any

from contractor_runtime.artifacts import (
    ArtifactAPIError,
    ArtifactClient,
    ArtifactResponseLimitError,
    ArtifactValue,
)
from contractor_runtime.contracts.artifacts import ArtifactRef
from contractor_runtime.core.input_errors import ToolInputError
from contractor_runtime.threads import to_thread_until_done
from contractor_runtime.toolsets.common.artifact_visibility import require_model_visible_binding
from contractor_runtime.toolsets.common.artifact_write import validate_model_binding
from contractor_runtime.toolsets.common.document_page import DocumentCursors
from contractor_runtime.toolsets.common.document_scope import (
    MAX_PROGRESS,
    DocumentScope,
    GroupArgs,
    validate_pass_notes,
)
from contractor_runtime.toolsets.common.document_write import (
    DocumentWriteUnconfirmed,
    write_document_exact,
)


class DocumentPreparationError(Exception):
    def __init__(self, *, retryable: bool) -> None:
        super().__init__("document preparation failed")
        self.retryable = retryable


class DocumentSession[D]:
    """Hold the current document of one Worker-namespace binding.

    Subclasses decode seeds, serialize documents and project the document
    state; loading, CAS writes, validation-task tracking and close are shared.
    Work whose cost grows with the document or an argument runs through
    ``_prepare`` in a worker thread while the operation holds the session
    lock (RTA-R115).
    """

    media_type: str
    seed_media_types: frozenset[str]
    max_bytes: int
    reload_tool: str
    read_tool: str
    seed_too_large_message: str
    seed_media_type_message: str
    not_loaded_message: str
    not_loaded_code: str | None = None

    def __init__(
        self, client: ArtifactClient, namespace: str, *, protect_initialization: bool = False
    ) -> None:
        self._protect_initialization = protect_initialization
        self._prepared_target: str | None = None
        self._client = client
        self._namespace = namespace
        self._lock = asyncio.Lock()
        self._cursors = DocumentCursors()
        self._validation_task: asyncio.Task | None = None
        self._document: D | None = None
        self._target_name: str | None = None
        self._revision: str | None = None
        self._checked: ArtifactRef | None = None
        self._progress: ArtifactRef | None = None
        self._pass_document: ArtifactRef | None = None
        self._pass_seed: ArtifactRef | None = None
        self._scope: DocumentScope | None = None
        self._scope_read = False

    def _previous_pass(self) -> dict[str, Any]:
        self._scope_read = True
        return self._scope.projection() if self._scope else {}

    async def _prepare_scope(
        self, mode: str, source: ArtifactRef, seed: ArtifactRef | None, progress: ArtifactRef | None
    ) -> None:
        raw = None
        if progress is not None:
            value = await self._client.read_artifact(
                progress.require_exact(), max_bytes=MAX_PROGRESS
            )
            if value.artifact != progress or value.media_type != "application/json":
                raise ValueError("invalid progress response")
            raw = value.data
        self._scope = await self._prepare(DocumentScope.from_record, mode, source, seed, raw)

    def checked_current(self, target: str) -> bool:
        """Only a successful check of the selected output revision permits finish."""
        return self._current(target, self._checked)

    def _current(self, target: str, ref: ArtifactRef | None) -> bool:
        return (
            ref is not None
            and self._target_name == target
            and ref.revision == self._revision
            and self._client.versions.current(self._namespace, target) == ref
        )

    def pass_ready(self, target: str) -> bool:
        return (
            self._current(target, self._pass_document)
            and self._progress is not None
            and self._client.versions.current(self._namespace, "progress") == self._progress
        )

    async def _baseline(self) -> D | None:
        # A retry may resume an edited draft. Compare against the immutable
        # input, never against the bytes found on allocation.
        if self._prepared_target is None:
            raise ToolInputError("An incremental pass requires a prepared document")
        if self._pass_seed is None:
            return None
        seed = await self._read_seed(self._pass_seed.require_exact())
        return await self._prepare(self._decode_seed, seed.data, seed.media_type)

    def _begin_pass(
        self, reviewed: str, remaining: str, update: GroupArgs | None
    ) -> dict[str, Any]:
        """Under the document lock, reject bad arguments before any reads or compilation."""
        self._pass_document = None
        validate_pass_notes(reviewed, remaining)
        if self._scope and self._scope.prior and not self._scope_read:
            raise ToolInputError("Read the prepared document and its previousPass before finishing")
        return self._scope.reconcile(update) if self._scope else {}

    async def _record_pass(
        self,
        *,
        reviewed: str,
        remaining: str,
        changed: bool,
        gaps: bool,
        metrics: dict[str, int],
        scope_fields: dict[str, Any],
    ) -> dict[str, Any]:
        """Bind the gate to the validated revision while holding the session lock."""
        _, document = self._require_document()
        if not self._current(document.name, document):
            raise ToolInputError("Check the current revision before recording progress")
        # A prepared draft may have had no edits in this invocation. Observe
        # its bytes through the tool under WRK-R54, and reject a moved head
        # instead of projecting a stale check or forcing a cosmetic write.
        head = await self._read_seed(ArtifactRef(namespace=document.namespace, name=document.name))
        if head.artifact != document:
            raise ToolInputError(
                "Reload the changed draft before finishing this pass", code="document_changed"
            )
        blockers = [
            key
            for key, active in (
                ("initial", self._pass_seed is None),
                ("changed", changed),
                ("coverage", gaps),
                ("remaining", bool(remaining.strip())),
                ("groups", bool(scope_fields.get("openGroups"))),
            )
            if active
        ]
        report = {
            "decision": "continue" if blockers else "stop",
            "reasons": blockers,
            "document": document.model_dump(by_alias=True),
            "baseline": self._pass_seed.model_dump(by_alias=True) if self._pass_seed else None,
            "reviewed": reviewed.strip(),
            "remaining": remaining.strip(),
            "metrics": metrics,
            **scope_fields,
        }
        data = json.dumps(report, ensure_ascii=False, sort_keys=True).encode()
        if len(data) > MAX_PROGRESS:
            raise ToolInputError("Progress exceeds the Workflow gate limit")
        versions = self._client.versions
        target = ArtifactRef(namespace=self._namespace, name="progress")
        expected = versions.base(self._namespace, target.name)
        versions.admit_write(target)
        written = await write_document_exact(
            self._client.client,
            target,
            data=data,
            media_type="application/json",
            expected_revision=expected,
            max_bytes=MAX_PROGRESS,
            reload_tool=self.reload_tool,
            read_tool=self.read_tool,
        )
        versions.observe(written.artifact)
        self._progress = written.artifact.require_exact()
        self._pass_document = document
        # The source of a prepared copy is construction metadata, not model input.
        del report["baseline"]
        report.pop("source", None)
        return {"ready": True, "progress": self._progress.model_dump(by_alias=True), **report}

    def _decode_seed(self, data: bytes, media_type: str) -> D:
        """Decode and completely validate seed bytes; runs in a worker thread."""

        raise NotImplementedError

    def _serialize(self, document: D) -> bytes:
        """Render a document that is already validated; runs in a worker thread."""

        raise NotImplementedError

    def _document_state(
        self, artifact: ArtifactRef, target_name: str, size: int, *, changed: bool, copied: bool
    ) -> dict[str, Any]:
        """Project the state of the stored document of ``size`` UTF-8 bytes."""

        raise NotImplementedError

    def _require_initial_target(self, name: str) -> None:
        if self._protect_initialization and self._client.versions.current(self._namespace, name):
            raise ToolInputError(
                f"Document already exists. Use {self.reload_tool} on the current output "
                "and continue editing it. Do not initialize again or copy a new seed."
            )

    async def prepare(
        self,
        name: str,
        seed: ArtifactRef | None,
        blank: Callable[[], tuple[D, bytes]],
        *,
        incremental: bool,
        scope: str | None = None,
        scope_source: ArtifactRef | None = None,
        progress: ArtifactRef | None = None,
    ) -> None:
        """Reuse the current output before copying a pin or creating a blank document."""
        try:
            validate_model_binding(self._namespace, name)
            async with self._lock:
                if scope is not None:
                    if scope_source is None or not incremental:
                        raise ValueError("missing scoped source")
                    await self._prepare_scope(scope, scope_source, seed, progress)
                try:
                    value = await self._read_seed(ArtifactRef(namespace=self._namespace, name=name))
                except ArtifactAPIError as error:
                    if error.code != "artifact_not_found":
                        raise
                    if seed is None:
                        document, data = await self._prepare(blank)
                        written = await self._write(data, target_name=name, expected_revision=None)
                        self._remember(document, name, written.artifact)
                    else:
                        validate_model_binding(seed.namespace, seed.name)
                        value = await self._read_seed(seed.require_exact())
                        await self._load_value(value, name, None)
                else:
                    await self._load_value(value, name, None)
                    if incremental:
                        # An interrupted pass may already have published progress.
                        # Pin its head once, before any model response starts.
                        target = ArtifactRef(namespace=self._namespace, name="progress")
                        try:
                            metadata = await self._client.read_artifact_metadata(target)
                        except ArtifactAPIError as error:
                            if error.code != "artifact_not_found":
                                raise
                        else:
                            self._progress = metadata.artifact.require_exact()
                self._prepared_target = name
                self._pass_seed = seed
        except DocumentWriteUnconfirmed as error:
            raise DocumentPreparationError(retryable=True) from error
        except ArtifactAPIError as error:
            raise DocumentPreparationError(retryable=error.retryable) from error
        except (ValueError, RecursionError, ArtifactResponseLimitError) as error:
            raise DocumentPreparationError(retryable=False) from error

    def prepared_bindings(self) -> tuple[ArtifactRef, ...]:
        """Start an invocation with the confirmed document and optional progress revision."""
        self._checked = None
        self._pass_document = None
        self._scope_read = False
        document = self._require_document()[1]
        return (document,) if self._progress is None else (document, self._progress)

    async def load(
        self,
        *,
        namespace: str,
        name: str,
        target_name: str,
    ) -> dict[str, Any]:
        if self._prepared_target is not None and (namespace, name, target_name) != (
            self._namespace,
            self._prepared_target,
            self._prepared_target,
        ):
            raise ToolInputError("Only reload the current prepared output")
        validate_model_binding(self._namespace, target_name, name_field="target_name")
        validate_model_binding(namespace, name)
        expected_revision = self._client.versions.base(self._namespace, target_name)
        source_ref = (
            ArtifactRef(namespace=namespace, name=name)
            if namespace == self._namespace and name == target_name
            else await self._client.select(namespace, name)
        )
        async with self._lock:
            if namespace != self._namespace or name != target_name:
                self._require_initial_target(target_name)
            value = await self._read_seed(source_ref)
            return await self._load_value(value, target_name, expected_revision)

    async def _read_seed(self, source_ref: ArtifactRef) -> ArtifactValue:
        revision = source_ref.revision
        try:
            value = await self._client.read_artifact(source_ref, max_bytes=self.max_bytes)
        except ArtifactResponseLimitError:
            raise ToolInputError(self.seed_too_large_message) from None
        if (
            value.artifact.namespace != source_ref.namespace
            or value.artifact.name != source_ref.name
            or (revision is not None and value.artifact.revision != revision)
        ):
            raise ValueError("Artifact API did not preserve the requested exact revision")
        if value.media_type not in self.seed_media_types:
            raise ToolInputError(self.seed_media_type_message)
        return value

    async def _load_value(
        self, value: ArtifactValue, target_name: str, expected_revision: str | None
    ) -> dict[str, Any]:
        """Validate and adopt a read under the caller's document lock."""
        document = await self._prepare(self._decode_seed, value.data, value.media_type)
        same_binding = (
            value.artifact.namespace == self._namespace and value.artifact.name == target_name
        )
        if same_binding and value.media_type == self.media_type:
            self._client.versions.observe(value.artifact)
            self._remember(document, target_name, value.artifact)
            return self._document_state(
                value.artifact, target_name, len(value.data), changed=False, copied=False
            )
        data = await self._prepare(self._serialize, document)
        if not same_binding:
            # Reserve both slots before publishing. Failed copies must not
            # grant the source revision or displace an earlier selection.
            self._client.versions.admit_write(value.artifact)
        written = await self._write(
            data,
            target_name=target_name,
            expected_revision=(value.artifact.revision if same_binding else expected_revision),
            converting_seed=same_binding,
        )
        if not same_binding:
            self._client.versions.observe(value.artifact)
        self._remember(document, target_name, written.artifact)
        return self._document_state(
            written.artifact, target_name, len(data), changed=True, copied=True
        )

    async def close(self) -> None:
        task = self._validation_task
        if task is not None and task is not asyncio.current_task():
            task.cancel()
        # An operation keeps the lock until its preparation thread has returned.
        async with self._lock:
            self._document = None
            self._cursors = DocumentCursors()
            self._target_name = None
            self._revision = None

    async def _prepare[T](self, function: Callable[..., T], *args: Any) -> T:
        """Run preparation in a worker thread and join it, even when cancelled.

        The caller holds the session lock and waits until the thread returns,
        so neither another operation nor ``close()`` can pass a running
        preparation. The function returns new values from its arguments; the
        session adopts a candidate only after its write succeeds.
        """

        if not self._lock.locked():
            raise RuntimeError("document preparation requires the session lock")
        return await to_thread_until_done(function, *args, name="document-preparation")

    async def _validating[T](self, operation: Awaitable[T]) -> T:
        """Await a validation so close() can cancel it from another task."""

        self._validation_task = asyncio.current_task()
        try:
            return await operation
        finally:
            self._validation_task = None

    def _remember(self, document: D, target_name: str, artifact: ArtifactRef) -> None:
        self._checked = None
        self._pass_document = None
        self._document = document
        self._target_name = target_name
        self._revision = artifact.require_exact().revision

    def _require_document(self) -> tuple[D, ArtifactRef]:
        if self._document is None or self._target_name is None or self._revision is None:
            raise ToolInputError(self.not_loaded_message, code=self.not_loaded_code)
        return self._document, ArtifactRef(
            namespace=self._namespace,
            name=self._target_name,
            revision=self._revision,
        )

    def _require_target(self) -> tuple[str, str]:
        if self._target_name is None or self._revision is None:
            raise RuntimeError("document session has no current target")
        return self._target_name, self._revision

    async def _write(
        self,
        data: bytes,
        *,
        target_name: str,
        expected_revision: str | None,
        converting_seed: bool = False,
    ) -> Any:
        """Write bytes that a preparation rendered from a validated document."""

        require_model_visible_binding(self._namespace, target_name)
        versions = self._client.versions
        base = versions.base(self._namespace, target_name)
        # A first in-place conversion may use only the revision decoded by
        # this load. No sibling may have selected or written the target.
        initial_conversion = (
            converting_seed
            and base is None
            and versions.current(self._namespace, target_name) is None
        )
        if base != expected_revision and not initial_conversion:
            raise ToolInputError(
                "Document changed; read the current artifact and reload before editing",
                code="document_changed",
            )
        target = ArtifactRef(namespace=self._namespace, name=target_name)
        self._client.versions.admit_write(target)
        result = await write_document_exact(
            self._client.client,
            ArtifactRef(namespace=self._namespace, name=target_name),
            data=data,
            media_type=self.media_type,
            expected_revision=expected_revision,
            max_bytes=self.max_bytes,
            reload_tool=self.reload_tool,
            read_tool=self.read_tool,
        )
        self._client.versions.observe(result.artifact)
        return result
