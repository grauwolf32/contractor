"""Bounded reads and explicit material saves for one project workspace."""

from __future__ import annotations

import asyncio
import secrets
import threading
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import regex as bounded_regex
from google.genai import types

from contractor_runtime.adapters import AdapterHandles
from contractor_runtime.adapters.host import EMPTY_ADAPTER_HANDLES
from contractor_runtime.artifacts import ArtifactClient
from contractor_runtime.contracts.artifacts import ArtifactRef
from contractor_runtime.contracts.settings import RuntimeSettings
from contractor_runtime.core.async_tasks import join_owned_task
from contractor_runtime.core.input_errors import ToolInputError
from contractor_runtime.core.lines import LINE_BREAK_BYTES, line_spans
from contractor_runtime.core.tool_metrics import (
    RecordedToolCall,
    ToolMetrics,
    instrumented_call,
)
from contractor_runtime.digests import jcs_digest, sha256_digest
from contractor_runtime.llm.image_parts import ARTIFACT_IMAGE_PART
from contractor_runtime.observations import (
    WorkspaceToolObservation,
    filesystem_tool_observation,
)
from contractor_runtime.projectfs.paths import (
    ProjectGlob,
    ProjectPathError,
    compile_project_glob,
    normalize_project_path,
)
from contractor_runtime.projectfs.storage import (
    MaterialReader,
    WorkspaceImage,
    WorkspaceReader,
    WorkspaceSnapshot,
    WorkspaceStorageError,
    WorkspaceTextFile,
)
from contractor_runtime.redaction import runtime_secrets
from contractor_runtime.shared_config import artifact_payload_max_bytes
from contractor_runtime.threads import consume_task_exception, to_thread_until_done
from contractor_runtime.toolsets.common.artifact_images import ImageInputBudget
from contractor_runtime.toolsets.common.artifact_read_cache import LineIndex
from contractor_runtime.toolsets.common.artifacts import ArtifactClientFactory, _unconfigured_client
from contractor_runtime.toolsets.common.cursors import (
    decode_cursor,
    encode_cursor,
    query_digest,
    require_limit,
)
from contractor_runtime.toolsets.common.document_write import (
    DocumentWriteUnconfirmed,
    write_document_exact,
)
from contractor_runtime.toolsets.common.factory import require_metrics, require_selected_tools
from contractor_runtime.toolsets.common.filesystem_errors import FilesystemToolError
from contractor_runtime.toolsets.common.line_window import MAX_READ_BYTES, MAX_READ_LINES
from contractor_runtime.toolsets.common.operations import ObservedResult, WorkspaceWindow
from contractor_runtime.toolsets.common.resources import ToolResources
from contractor_runtime.toolsets.common.search_excerpt import literal_span, search_excerpt
from contractor_runtime.toolsets.common.tool_base import SessionArtifactTool
from contractor_runtime.workspace import AllocationWorkspace

MAX_PAGE_ITEMS = 100
MAX_SCAN_PATHS = 20_000
MAX_GREP_BYTES = 16 * 1024 * 1024
MAX_GREP_SECONDS = 120.0
MAX_GREP_PATTERN_CHARS = 512
MAX_GREP_LINE_CHARS = 65_536
DEFAULT_READ_LINES = 200
MAX_READ_SCAN_BYTES = 16 * 1024 * 1024
REGEX_LINE_TIMEOUT_SECONDS = 0.01


class FilesystemToolsetFactory:
    ref = "filesystem@1"
    exported_tools = frozenset({"ls", "glob", "read_file", "grep", "save_file", "view_image"})
    # Tools whose successful calls record a workspace observation (their
    # contractor_observation); the Server reads the same set (TLS-R38).
    workspace_observation_tools = exported_tools - {"view_image", "save_file"}
    infrastructure_channels = MappingProxyType({})
    requires_workspace = True
    workspace_access = "read"

    def __init__(self, client_factory: ArtifactClientFactory | None = None) -> None:
        self._client_factory = client_factory or _unconfigured_client

    async def probe(self) -> frozenset[str]:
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
        project_workspace: WorkspaceReader | None = None,
    ) -> Mapping[str, Any]:
        del run_id, namespace, workspace, adapter_handles
        require_selected_tools(selected, self.exported_tools)
        if project_workspace is None:
            raise FilesystemToolError("workspace_required")
        metrics = require_metrics(resources, "filesystem@1")
        session = _FilesystemSession(project_workspace)
        builders: dict[str, Callable[[], Any]] = {
            "save_file": lambda: SaveFileTool(
                session,
                metrics,
                self._client_factory(allocation_id, runtime_settings),
                resources,
                runtime_secrets(runtime_settings),
            ),
            "ls": lambda: ListWorkspaceTool(session, metrics),
            "view_image": lambda: ViewImageTool(session, metrics, resources.image_input),
            "glob": lambda: GlobWorkspaceTool(session, metrics),
            "read_file": lambda: ReadWorkspaceFileTool(session, metrics),
            "grep": lambda: GrepWorkspaceTool(session, metrics),
        }
        return {name: builders[name]() for name in selected}


@dataclass(frozen=True, slots=True)
class _Cursor:
    snapshot: str
    query: str
    offset: int
    line: int = 0

    def encode(self, key: bytearray) -> str:
        return encode_cursor(
            key,
            {
                "snapshot": self.snapshot,
                "query": self.query,
                "offset": self.offset,
                "line": self.line,
            },
        )


@dataclass(frozen=True, slots=True)
class _ListingPage:
    entries: list[dict[str, Any]]
    next_offset: int
    scanned: int
    total: int


@dataclass(frozen=True, slots=True)
class _GrepScanResult:
    matches: list[dict[str, Any]]
    file_index: int
    line_index: int
    scanned_paths: int
    scanned_bytes: int
    incomplete: bool
    stopped: bool


_CURSOR_FIELDS = {"snapshot": str, "query": str, "offset": int, "line": int}
_NEWLINES = {b"\r\n": "crlf", b"\r": "cr", b"\n": "lf"}


class _FilesystemSession:
    def __init__(self, reader: WorkspaceReader) -> None:
        self._reader = reader
        self._cursor_key = bytearray(secrets.token_bytes(32))
        self._closed = False

    async def close(self) -> None:
        self._closed = True
        self._cursor_key[:] = b"\x00" * len(self._cursor_key)

    async def ls(self, path: str, cursor: str, limit: int) -> dict[str, Any]:
        root = _path(path, allow_root=True)
        limit = _limit(limit)
        snapshot = await self._snapshot()
        _require_directory(snapshot, root)
        query = query_digest({"tool": "ls", "path": root})
        offset = self._cursor_offset(cursor, snapshot, query).offset if cursor != "" else 0
        page = await to_thread_until_done(
            _listing_page,
            snapshot,
            offset,
            limit,
            lambda candidate: _immediate_child(candidate, root),
            name="filesystem-ls-cpu",
        )
        next_cursor = self._next_cursor(snapshot, query, page.next_offset, page.total)
        return {
            "path": root,
            "entries": page.entries,
            "nextCursor": next_cursor,
            "truncated": next_cursor is not None,
            "scanned": page.scanned,
        }

    async def glob(self, pattern: str, cursor: str, limit: int) -> dict[str, Any]:
        matcher = _glob(pattern)
        limit = _limit(limit)
        snapshot = await self._snapshot()
        query = query_digest({"tool": "glob", "pattern": matcher.pattern})
        offset = self._cursor_offset(cursor, snapshot, query).offset if cursor != "" else 0
        # Matching up to MAX_SCAN_PATHS candidates is CPU work (WSP-R74).
        page = await to_thread_until_done(
            _listing_page,
            snapshot,
            offset,
            limit,
            matcher.matches,
            name="filesystem-glob-cpu",
        )
        next_cursor = self._next_cursor(snapshot, query, page.next_offset, page.total)
        return {
            "matches": page.entries,
            "nextCursor": next_cursor,
            "truncated": next_cursor is not None,
            "scanned": page.scanned,
        }

    async def read_file(
        self, path: str, start_line: int, max_lines: int, with_line_numbers: bool, cursor: str
    ) -> dict[str, Any]:
        normalized = _path(path, allow_root=False)
        if (
            not isinstance(start_line, int)
            or isinstance(start_line, bool)
            or start_line <= 0
            or not isinstance(max_lines, int)
            or isinstance(max_lines, bool)
            or max_lines <= 0
            or max_lines > MAX_READ_LINES
        ):
            raise FilesystemToolError("workspace_limit_exceeded")
        if type(with_line_numbers) is not bool:
            raise FilesystemToolError("workspace_limit_exceeded")
        if not isinstance(cursor, str):
            raise FilesystemToolError("workspace_cursor_invalid")
        query = query_digest(
            {"tool": "read_file", "path": normalized, "withLineNumbers": with_line_numbers}
        )
        position = self._decode_cursor(cursor) if cursor else None
        if position is not None:
            if position.query != query or start_line not in (1, position.line):
                raise FilesystemToolError("workspace_cursor_invalid")
            start_line = position.line
        text = await self._read_text(normalized)
        page, digest, offset = await to_thread_until_done(
            _read_file_window,
            text,
            normalized,
            start_line,
            max_lines,
            with_line_numbers,
            position,
            name="filesystem-read-cpu",
        )
        page["nextCursor"] = (
            _Cursor(digest, query, offset, page["nextLine"]).encode(self._cursor_key)
            if page["truncated"]
            else None
        )
        rows = page["lines"]
        # A page may start or end inside a single UTF-8 line. Never cite
        # the unseen prefix or suffix as part of this observation.
        # References are never code evidence, even when opened with read_file.
        if (
            isinstance(self._reader, MaterialReader)
            and self._reader.material(normalized) is not None
        ):
            return page
        if not rows or offset or (position is not None and position.offset):
            return page
        return ObservedResult(
            page,
            WorkspaceWindow(
                file=normalized, digest=digest, start=start_line, end=rows[-1]["number"]
            ),
            toolset=FilesystemToolsetFactory.ref,
            arguments={
                "path": normalized,
                "startLine": start_line,
                "maxLines": max_lines,
                "withLineNumbers": with_line_numbers,
            },
            output={
                "fileDigest": digest,
                "endLine": rows[-1]["number"],
                "truncated": page["truncated"],
                "totalLines": page["totalLines"],
            },
        )

    async def grep(
        self,
        pattern: str,
        path: str,
        glob: str,
        regex: bool,
        case_sensitive: bool,
        cursor: str,
        limit: int,
    ) -> dict[str, Any]:
        if (
            not isinstance(pattern, str)
            or not pattern
            or len(pattern) > MAX_GREP_PATTERN_CHARS
            or "\x00" in pattern
            or not isinstance(regex, bool)
            or not isinstance(case_sensitive, bool)
        ):
            raise FilesystemToolError("workspace_search_invalid")
        root = _path(path, allow_root=True)
        glob_matcher = _glob(glob)
        limit = _limit(limit)
        matcher = _grep_matcher(pattern, regex, case_sensitive)
        snapshot = await self._snapshot()
        _require_grep_root(snapshot, root)
        query = query_digest(
            {
                "tool": "grep",
                "pattern": pattern,
                "path": root,
                "glob": glob_matcher.pattern,
                "regex": regex,
                "caseSensitive": case_sensitive,
            }
        )
        position = (
            self._cursor_offset(cursor, snapshot, query)
            if cursor != ""
            else _Cursor(snapshot="", query="", offset=0)
        )
        cancelled = threading.Event()
        scan_task = asyncio.create_task(
            to_thread_until_done(
                _scan_grep,
                snapshot.files,
                root,
                glob_matcher,
                matcher,
                position.offset,
                position.line,
                limit,
                regex,
                cancelled,
                name="filesystem-grep-cpu",
            ),
            name="filesystem-grep-owner",
        )
        try:
            scan = await asyncio.shield(scan_task)
        except asyncio.CancelledError:
            cancelled.set()
            await join_owned_task(scan_task)
            consume_task_exception(scan_task)
            raise
        next_cursor = (
            self._encode_cursor(snapshot, query, scan.file_index, scan.line_index)
            if scan.stopped and scan.file_index < len(snapshot.files)
            else None
        )
        return {
            "regex": regex,
            "caseSensitive": case_sensitive,
            "matches": scan.matches,
            "nextCursor": next_cursor,
            "truncated": next_cursor is not None,
            "incomplete": scan.incomplete,
            "scannedPaths": scan.scanned_paths,
            "scannedBytes": min(scan.scanned_bytes, MAX_GREP_BYTES),
        }

    def source_observation(
        self, observation: WorkspaceToolObservation | None
    ) -> WorkspaceToolObservation | None:
        reader = self._reader
        if observation is None or not isinstance(reader, MaterialReader):
            return observation

        def sources(paths: tuple[str, ...]) -> tuple[str, ...]:
            return tuple(path for path in paths if reader.material(path) is None)

        return WorkspaceToolObservation(
            discovered=sources(observation.discovered),
            read=sources(observation.read),
            matched=sources(observation.matched),
        )

    def material_view(self) -> MaterialReader:
        if self._closed or not isinstance(self._reader, MaterialReader):
            raise FilesystemToolError("workspace_not_found")
        return self._reader

    def image(self, path: str) -> WorkspaceImage:
        if self._closed or not isinstance(self._reader, MaterialReader):
            raise FilesystemToolError("workspace_not_found")
        value = self._reader.material(path)
        if value is None:
            raise FilesystemToolError("workspace_not_found")
        if not isinstance(value, WorkspaceImage):
            raise FilesystemToolError("binary_file_unsupported")
        return value

    async def _read_text(self, path: str) -> str:
        if self._closed:
            raise FilesystemToolError("workspace_not_found")
        try:
            # Acquire exactly one immutable text value. Unrelated files may
            # exceed whole-workspace bounds without preventing this read.
            return await self._reader.read_text(path)
        except WorkspaceStorageError as error:
            raise FilesystemToolError(
                error.args[0] if error.args else "workspace_not_found"
            ) from None
        except Exception:
            raise FilesystemToolError("workspace_unavailable") from None

    async def _snapshot(self) -> WorkspaceSnapshot:
        if self._closed:
            raise FilesystemToolError("workspace_not_found")
        try:
            return await self._reader.snapshot()
        except WorkspaceStorageError as error:
            raise FilesystemToolError(
                error.args[0] if error.args else "workspace_not_found"
            ) from None
        except Exception:
            raise FilesystemToolError("workspace_unavailable") from None

    def _cursor_offset(self, value: str, snapshot: WorkspaceSnapshot, query: str) -> _Cursor:
        cursor = self._decode_cursor(value)
        if cursor.snapshot != _snapshot_token(snapshot) or cursor.query != query:
            raise FilesystemToolError("workspace_cursor_invalid")
        return cursor

    def _next_cursor(
        self, snapshot: WorkspaceSnapshot, query: str, offset: int, total: int
    ) -> str | None:
        return self._encode_cursor(snapshot, query, offset, 0) if offset < total else None

    def _encode_cursor(
        self, snapshot: WorkspaceSnapshot, query: str, offset: int, line: int
    ) -> str:
        return _Cursor(_snapshot_token(snapshot), query, offset, line).encode(self._cursor_key)

    def _decode_cursor(self, value: str) -> _Cursor:
        try:
            return _Cursor(**decode_cursor(self._cursor_key, value, _CURSOR_FIELDS))
        except ValueError:
            raise FilesystemToolError("workspace_cursor_invalid") from None


class _BaseFilesystemTool:
    name: str
    description: str

    def __init__(self, session: _FilesystemSession, metrics: ToolMetrics) -> None:
        self._session = session
        self._metrics = metrics
        self.__name__ = self.name
        self.__doc__ = self.description

    async def close(self) -> None:
        await self._session.close()

    def contractor_observation(
        self,
        tool_args: Mapping[str, Any],
        result: Any,
    ) -> WorkspaceToolObservation | None:
        return self._session.source_observation(
            filesystem_tool_observation(self.name, tool_args, result)
        )

    async def _call(self, operation: Awaitable[dict[str, Any]]) -> dict[str, Any]:
        return await instrumented_call(
            RecordedToolCall(self._metrics, self.name, {}), operation, _listing_metric
        )


class ViewImageTool:
    name = "view_image"
    description = """View one PNG or JPEG reference attached to this workspace.

    Args:
        path: Relative path of the mounted image. Use read_file for text.

    Returns:
        Image metadata and a native picture if this model accepts images.
        Open the same path again after context compaction to see it again.
    """

    def __init__(
        self, session: _FilesystemSession, metrics: ToolMetrics, images: ImageInputBudget
    ) -> None:
        self._session = session
        self._metrics = metrics
        self._images = images
        self.__name__ = self.name
        self.__doc__ = self.description

    async def close(self) -> None:
        await self._session.close()

    async def __call__(self, path: str) -> dict[str, Any]:
        with RecordedToolCall(self._metrics, self.name, {}) as call:
            normalized = _path(path, allow_root=False)
            image = self._session.image(normalized)
            result = {
                "path": normalized,
                "mediaType": image.media_type,
                "width": image.width,
                "height": image.height,
                "size": len(image.data),
            }
            if self._images.supports_images is not True:
                result["imageDelivery"] = "unavailable"
                result["reason"] = (
                    "text_only_route"
                    if self._images.supports_images is False
                    else "image_support_unconfirmed"
                )
                call.succeed(result)
                return result
            reservation = self._images.reserve(len(image.data))
            try:
                result["imageDelivery"] = "inline"
                part = types.Part.from_bytes(data=image.data, mime_type=image.media_type)
                call.succeed(result)
                reservation.commit()
                return {**result, ARTIFACT_IMAGE_PART: part}
            finally:
                reservation.release()


def _encode_text(text: str, limit: int) -> bytes:
    if not isinstance(text, str) or len(text) > limit or "\x00" in text:
        raise ToolInputError("Expected bounded text without NUL")
    try:
        data = text.encode("utf-8")
    except UnicodeEncodeError:
        raise ToolInputError("Expected UTF-8 text") from None
    if len(data) > limit:
        raise ToolInputError("File exceeds workspace byte budget")
    return data


class SaveFileTool(SessionArtifactTool[_FilesystemSession]):
    name = "save_file"
    description = """Publish a complete UTF-8 replacement for an editable workspace material.

    Args:
        path: Exact declared editable file path.
        text: Entire replacement text, including all lines to retain.

    Returns:
        Published artifact revision, path and byte size. The input stays unchanged.
    """

    def __init__(
        self,
        session: _FilesystemSession,
        metrics: ToolMetrics,
        client: ArtifactClient,
        resources: ToolResources,
        secrets: tuple[str, ...],
    ) -> None:
        super().__init__(session, client, metrics, secrets)
        self._versions = resources.selected_versions

    async def __call__(self, path: str, text: str) -> dict[str, Any]:
        with self._recorded({}) as call:
            path = _path(path, allow_root=False)
            view = self._session.material_view()
            base = view.outputs.get(path)
            old = view.material(path)
            if base is None or not isinstance(old, WorkspaceTextFile):
                raise ToolInputError("Only declared editable text files can be saved")
            async with view.write_lock:
                # Hydration owns the initial revision, including a resumed output.
                # After a save, even a sibling starting after publish must use
                # the revision frozen before this response.
                target = ArtifactRef(namespace=base.ref.namespace, name=base.ref.name)
                current = self._versions.current(target.namespace, target.name)
                if view.outputs.get(path) is not base or (
                    current is not None
                    and current.revision != self._versions.base(target.namespace, target.name)
                ):
                    raise ToolInputError(
                        "Read the changed file again before saving", code="document_changed"
                    )
                limit = min(
                    view.max_file_bytes, view.remaining + old.size, artifact_payload_max_bytes()
                )
                data = await to_thread_until_done(_encode_text, text, limit, name="material-encode")
                self._versions.admit_write(target)
                try:
                    written = await write_document_exact(
                        self._client,
                        target,
                        data=data,
                        media_type=base.media_type,
                        expected_revision=base.ref.revision,
                        max_bytes=limit,
                        reload_tool="read_file",
                        read_tool="read_file",
                    )
                except DocumentWriteUnconfirmed:
                    raise ToolInputError(
                        "Save unconfirmed. Reopen the workspace before editing",
                        code="document_changed",
                    ) from None
                self._versions.observe(written.artifact)
                view.publish(WorkspaceTextFile(path, text, len(data)), written.artifact)
                result = {
                    "artifact": written.artifact.model_dump(by_alias=True),
                    "path": path,
                    "size": len(data),
                }
                call.succeed(result)
                return result


class ListWorkspaceTool(_BaseFilesystemTool):
    name = "ls"
    description = """List immediate children of a project workspace directory.

    Args:
        path: Project-relative directory; empty means the workspace root.
        cursor: Opaque nextCursor from the same query; empty starts a new listing.
            Restart after workspace changes invalidate the cursor.
        limit: Maximum entries per page, from 1 to 100; defaults to 100.

    Returns:
        Entries with path, type and size, plus nextCursor, truncated and scanned.
    """

    async def __call__(
        self, path: str = "", cursor: str = "", limit: int = MAX_PAGE_ITEMS
    ) -> dict[str, Any]:
        result = await self._call(self._session.ls(path, cursor, limit))
        return ObservedResult(
            result,
            None,
            toolset=FilesystemToolsetFactory.ref,
            arguments={"path": result["path"], "limit": limit, "continued": bool(cursor)},
            output={k: result[k] for k in ("entries", "truncated", "scanned")},
        )


class GlobWorkspaceTool(_BaseFilesystemTool):
    name = "glob"
    description = """Find sorted project-relative paths by glob pattern.

    Args:
        pattern: Project-relative glob, such as "src/**/*.py". A single * matches
            within one segment and ** spans directories. Use *.{ts,tsx} for alternatives
            (one group of up to 16 per segment). Whole [id] route segments are literal.
        cursor: Opaque nextCursor from the same query; empty starts a new search.
            Restart after workspace changes invalidate the cursor.
        limit: Maximum matches per page, from 1 to 100; defaults to 100.

    Returns:
        Matching path entries, nextCursor, truncated and scanned.
    """

    async def __call__(
        self, pattern: str, cursor: str = "", limit: int = MAX_PAGE_ITEMS
    ) -> dict[str, Any]:
        result = await self._call(self._session.glob(pattern, cursor, limit))
        return ObservedResult(
            result,
            None,
            toolset=FilesystemToolsetFactory.ref,
            arguments={"pattern": pattern, "limit": limit, "continued": bool(cursor)},
            output={k: result[k] for k in ("matches", "truncated", "scanned")},
        )


class ReadWorkspaceFileTool(_BaseFilesystemTool):
    name = "read_file"
    description = """Read numbered UTF-8 lines from a project workspace file.

    Read the current content before editing. Pass only source text to editing tools.
    Output is limited to 128 KiB. When truncated, pass nextCursor as cursor to
    continue. A truncated row continues on the same line. Join its fragments
    without display prefixes and use the newline from its final fragment.

    Args:
        path: Project-relative file path.
        start_line: First line to read, 1-based and inclusive. Defaults to 1.
            Omit with cursor to resume at its exact position.
            A value above totalLines + 1 fails with workspace_line_invalid.
        max_lines: Maximum lines to return, from 1 to 400; defaults to 200.
        with_line_numbers: Prefix each text value with its absolute "N | " line
            number; defaults to false. Prefixes count toward the byte limit.
        cursor: Opaque nextCursor from the same file and numbering mode.
            Empty starts a fresh read. Restart if the file changed.

    Returns:
        Lines, totalLines, nextLine, nextCursor, returnedBytes and truncated.
        Binary files are unsupported.
    """

    async def __call__(
        self,
        path: str,
        start_line: int = 1,
        max_lines: int = DEFAULT_READ_LINES,
        with_line_numbers: bool = False,
        cursor: str = "",
    ) -> dict[str, Any]:
        return await self._call(
            self._session.read_file(path, start_line, max_lines, with_line_numbers, cursor)
        )


class GrepWorkspaceTool(_BaseFilesystemTool):
    name = "grep"
    description = """Search project text for a literal string or regular expression.

    Choose regex explicitly for every call: true for expression syntax such as
    "alpha|beta", false for the exact text "alpha|beta". Check the returned mode
    and scannedPaths/incomplete before inferring absence from no matches.
    Use a specific pattern and narrow the path or glob when output is truncated.
    Regular expressions skip lines over 65536 characters and set incomplete.
    Literal searches inspect the prefix. column and excerptStartColumn are 1-based.

    Args:
        pattern: Non-empty search text or expression, at most 512 characters.
        regex: Required matching mode: true for regex, false for literal text.
        path: Project-relative file or subtree; empty means the workspace root.
        glob: Project-relative file glob, default "**/*". Use *.{ts,tsx} for alternatives.
            Whole [id] route segments are literal.
        case_sensitive: Match letter case; defaults to true.
        cursor: Opaque nextCursor from the same query; empty starts a new search.
            Restart after workspace changes invalidate the cursor.
        limit: Maximum matches per page, from 1 to 100; defaults to 100.

    Returns:
        File and line matches with excerpts, effective matching mode, pagination
        and bounded scan/truncation metadata.
    """

    async def __call__(
        self,
        pattern: str,
        regex: bool,
        path: str = "",
        glob: str = "**/*",
        case_sensitive: bool = True,
        cursor: str = "",
        limit: int = MAX_PAGE_ITEMS,
    ) -> dict[str, Any]:
        return await self._call(
            self._session.grep(pattern, path, glob, regex, case_sensitive, cursor, limit)
        )


def _path(value: str, *, allow_root: bool) -> str:
    try:
        return normalize_project_path(value, allow_root=allow_root)
    except ProjectPathError:
        raise FilesystemToolError("workspace_path_invalid") from None


def _glob(value: str) -> ProjectGlob:
    try:
        return compile_project_glob(value)
    except ProjectPathError:
        raise FilesystemToolError("workspace_path_invalid") from None


def _limit(value: int) -> int:
    return require_limit(value, MAX_PAGE_ITEMS, _limit_exceeded)


def _limit_exceeded() -> FilesystemToolError:
    return FilesystemToolError("workspace_limit_exceeded")


def _all_paths(snapshot: WorkspaceSnapshot) -> tuple[str, ...]:
    return tuple(
        sorted(
            set(snapshot.directories)
            | {file.path for file in snapshot.files}
            | set(snapshot.binary_paths)
        )
    )


def _entry(
    snapshot: WorkspaceSnapshot, files: Mapping[str, WorkspaceTextFile], path: str
) -> dict[str, Any]:
    if path in snapshot.directories:
        return {"path": path, "type": "directory", "size": None}
    if path in files:
        return {"path": path, "type": "file", "size": files[path].size}
    return {"path": path, "type": "binary", "size": None}


def _listing_page(
    snapshot: WorkspaceSnapshot,
    offset: int,
    limit: int,
    predicate: Callable[[str], bool],
) -> _ListingPage:
    paths = _all_paths(snapshot)
    page, next_offset, scanned = _scan_page(paths, offset, limit, predicate)
    files = {file.path: file for file in snapshot.files}
    entries = [_entry(snapshot, files, candidate) for candidate in page]
    return _ListingPage(entries, next_offset, scanned, len(paths))


def _scan_page(
    paths: tuple[str, ...],
    offset: int,
    limit: int,
    predicate: Callable[[str], bool],
) -> tuple[list[str], int, int]:
    if offset > len(paths):
        raise FilesystemToolError("workspace_cursor_invalid")
    result: list[str] = []
    scanned = 0
    index = offset
    while index < len(paths) and scanned < MAX_SCAN_PATHS:
        candidate = paths[index]
        scanned += 1
        if predicate(candidate):
            if len(result) == limit:
                # The cursor must resume at the match we just inspected.
                break
            result.append(candidate)
        index += 1
    return result, index, scanned


def _immediate_child(path: str, root: str) -> bool:
    relative = _relative(path, root)
    return relative is not None and relative != "" and "/" not in relative


def _relative(path: str, root: str) -> str | None:
    if root == "":
        return path
    if path == root:
        return ""
    prefix = f"{root}/"
    return path[len(prefix) :] if path.startswith(prefix) else None


def _require_directory(snapshot: WorkspaceSnapshot, path: str) -> None:
    if path == "":
        return
    if path in snapshot.directories:
        return
    if path in snapshot.binary_paths or any(file.path == path for file in snapshot.files):
        raise FilesystemToolError("workspace_type_conflict")
    raise FilesystemToolError("workspace_not_found")


def _require_grep_root(snapshot: WorkspaceSnapshot, path: str) -> None:
    if path == "" or path in snapshot.directories:
        return
    if path in snapshot.binary_paths:
        raise FilesystemToolError("binary_file_unsupported")
    if any(file.path == path for file in snapshot.files):
        return
    raise FilesystemToolError("workspace_not_found")


def _read_file_window(
    text: str,
    path: str,
    start_line: int,
    max_lines: int,
    with_line_numbers: bool,
    position: _Cursor | None,
) -> tuple[dict[str, Any], str, int]:
    """Return one page, its file digest and the next byte offset within nextLine."""
    if len(text) > MAX_READ_SCAN_BYTES:
        raise FilesystemToolError("workspace_limit_exceeded")
    data = text.encode("utf-8")
    if len(data) > MAX_READ_SCAN_BYTES:
        raise FilesystemToolError("workspace_limit_exceeded")
    digest = sha256_digest(data)
    if position is not None and position.snapshot != digest:
        raise FilesystemToolError("workspace_cursor_invalid")

    # Index this read only. The block index counts lines without retaining one
    # object per newline or decoding a whole oversized line for every fragment.
    lines = LineIndex(data)
    if start_line > lines.total_lines + 1:
        raise FilesystemToolError("workspace_line_invalid")
    selected, used, next_offset = _read_rows(
        data, lines, start_line, max_lines, with_line_numbers, position.offset if position else 0
    )
    next_line = start_line if next_offset else start_line + len(selected)
    truncated = next_line <= lines.total_lines
    page = {
        "path": path,
        "startLine": start_line,
        "lines": selected,
        "totalLines": lines.total_lines,
        "nextLine": next_line if truncated else None,
        "returnedBytes": used,
        "truncated": truncated,
    }
    return page, digest, next_offset


def _read_rows(
    data: bytes,
    lines: LineIndex,
    start_line: int,
    max_lines: int,
    with_line_numbers: bool,
    offset: int,
) -> tuple[list[dict[str, Any]], int, int]:
    if start_line > lines.total_lines:
        return [], 0, 0
    # Seek once, then walk forward. Repeated index lookups rescan dense blocks.
    line_start, _ = lines.line_span(start_line)
    selected: list[dict[str, Any]] = []
    used = 0
    for number in range(start_line, start_line + max_lines):
        prefix = f"{number} | " if with_line_numbers else ""
        remaining = MAX_READ_BYTES - used - len(prefix)  # Prefix is ASCII.
        if remaining < 0:
            break
        start = line_start + offset
        # A complete CRLF just beyond the content budget still belongs to this row.
        separator = LINE_BREAK_BYTES.search(data, start, start + remaining + 2)
        end = separator.start() if separator else len(data)
        partial = end - start > remaining
        if partial:
            if selected:
                # A later row gets the full budget on the next page.
                break
            end = start + remaining
            while end > start and data[end] & 0xC0 == 0x80:
                end -= 1
            if end == start:
                break
        selected.append(
            {
                "number": number,
                "text": prefix + lines.text(start, end),
                "newline": _NEWLINES[separator[0]] if separator and not partial else "none",
                "truncated": partial,
            }
        )
        used += len(prefix) + end - start
        if partial:
            return selected, used, end - line_start
        if not separator or separator.end() == len(data) or used == MAX_READ_BYTES:
            break
        line_start = separator.end()
        offset = 0
    return selected, used, 0


def _scan_grep(
    files: tuple[WorkspaceTextFile, ...],
    root: str,
    glob: ProjectGlob,
    matcher: Callable[[str], tuple[int, int] | None],
    file_index: int,
    line_index: int,
    limit: int,
    regex: bool,
    cancelled: threading.Event,
) -> _GrepScanResult:
    results: list[dict[str, Any]] = []
    scanned_paths = 0
    scanned_bytes = 0
    incomplete = False
    deadline = time.monotonic() + MAX_GREP_SECONDS
    start_position = (file_index, line_index)
    stopped = False
    while file_index < len(files):
        if cancelled.is_set():
            break
        if (
            time.monotonic() >= deadline and (file_index, line_index) != start_position
        ) or scanned_paths >= MAX_SCAN_PATHS:
            stopped = True
            break
        file = files[file_index]
        scanned_paths += 1
        if _relative(file.path, root) is None or not glob.matches(file.path):
            file_index += 1
            line_index = 0
            continue
        text = file.text
        ascii_text = text.isascii()
        for number, (start, end) in enumerate(line_spans(text)):
            if cancelled.is_set():
                # The owner discards the page after joining the thread.
                return _GrepScanResult(
                    results, file_index, line_index, scanned_paths, scanned_bytes, incomplete, False
                )
            if number < line_index:
                continue
            # Always make progress after a scheduling pause, but never exceed
            # the byte budget to admit another complete line on this page.
            if (
                time.monotonic() >= deadline and (file_index, line_index) != start_position
            ) or scanned_bytes >= MAX_GREP_BYTES:
                stopped = True
                break
            line_bytes = end - start if ascii_text else _grep_line_bytes(text, start, end)
            if scanned_bytes and line_bytes > MAX_GREP_BYTES - scanned_bytes:
                stopped = True
                break
            scanned_bytes += min(line_bytes, MAX_GREP_BYTES)
            content_end = end
            if text[content_end - 1] == "\n":
                content_end -= 1
            if content_end > start and text[content_end - 1] == "\r":
                content_end -= 1
            candidate = text[start : min(content_end, start + MAX_GREP_LINE_CHARS)]
            clipped = len(candidate) < content_end - start
            if clipped or line_bytes > MAX_GREP_BYTES:
                incomplete = True
            # A clipped regex subject can invent anchors, boundaries or negative lookahead.
            span = None if clipped and regex else matcher(candidate)
            if span is not None:
                excerpt, offset = search_excerpt(candidate, span)
                results.append(
                    {
                        "path": file.path,
                        "line": number + 1,
                        "excerpt": excerpt,
                        "column": span[0] + 1,
                        "excerptStartColumn": offset + 1,
                        "excerptTruncated": content_end - start > len(excerpt),
                    }
                )
            line_index = number + 1
            if len(results) >= limit:
                stopped = True
                # Canonicalize EOF without consuming another line from the iterator.
                if end == len(text):
                    file_index += 1
                    line_index = 0
                break
        if stopped:
            break
        file_index += 1
        line_index = 0
    return _GrepScanResult(
        results, file_index, line_index, scanned_paths, scanned_bytes, incomplete, stopped
    )


def _grep_line_bytes(text: str, start: int, end: int) -> int:
    """Count source UTF-8 bytes, including separators, with bounded temporary storage.

    Only distinguish exact in-budget sizes from an oversized line. The latter
    uses the bounded candidate once and explicitly reports incomplete coverage.
    """
    if end - start <= MAX_GREP_LINE_CHARS:
        return len(text[start:end].encode("utf-8"))
    size = 0
    for offset in range(start, end, MAX_GREP_LINE_CHARS):
        size += len(text[offset : min(end, offset + MAX_GREP_LINE_CHARS)].encode("utf-8"))
        if size > MAX_GREP_BYTES:
            break
    return size


def _grep_matcher(
    pattern: str, regex: bool, case_sensitive: bool
) -> Callable[[str], tuple[int, int] | None]:
    if regex:
        try:
            compiled = bounded_regex.compile(
                pattern, 0 if case_sensitive else bounded_regex.IGNORECASE
            )
        except bounded_regex.error:
            raise FilesystemToolError("workspace_search_invalid") from None

        def matches(value: str) -> tuple[int, int] | None:
            try:
                match = compiled.search(value, timeout=REGEX_LINE_TIMEOUT_SECONDS)
                return match.span() if match is not None else None
            except TimeoutError:
                raise FilesystemToolError("workspace_search_timeout") from None

        return matches
    needle = pattern if case_sensitive else pattern.casefold()
    return lambda value: literal_span(value, needle, case_sensitive)


def _snapshot_token(snapshot: WorkspaceSnapshot) -> str:
    document = {"managedDigest": snapshot.digest, "binaryPaths": list(snapshot.binary_paths)}
    return jcs_digest(document)


def _listing_metric(result: Mapping[str, Any]) -> Mapping[str, Any]:
    return {
        "count": len(result.get("entries", result.get("matches", result.get("lines", [])))),
        "truncated": bool(result.get("truncated", False)),
    }
