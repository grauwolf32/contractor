"""Strict backend-independent text and tree editing tools."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Any

from contractor_runtime.adapters import AdapterHandles
from contractor_runtime.adapters.host import EMPTY_ADAPTER_HANDLES
from contractor_runtime.contracts.settings import RuntimeSettings
from contractor_runtime.core.lines import newline_style, split_lines
from contractor_runtime.core.tool_errors import ToolResultDiagnostic
from contractor_runtime.core.tool_metrics import (
    RecordedToolCall,
    ToolMetrics,
    instrumented_call,
)
from contractor_runtime.observations import (
    WorkspaceChangeResult,
    WorkspaceToolObservation,
    modified_observation,
)
from contractor_runtime.projectfs.paths import ProjectPathError
from contractor_runtime.projectfs.storage import (
    WorkspaceMutation,
    WorkspaceStorageError,
    WorkspaceWriter,
)
from contractor_runtime.toolsets.common.factory import require_metrics, require_selected_tools
from contractor_runtime.toolsets.common.filesystem_errors import FilesystemToolError
from contractor_runtime.toolsets.common.resources import ToolResources
from contractor_runtime.workspace import AllocationWorkspace

MAX_EDIT_REPLACEMENTS = 1000
MAX_EDIT_INPUT_BYTES = 16 * 1024 * 1024


class EditFilesToolsetFactory:
    ref = "edit-files@1"
    exported_tools = frozenset(
        {
            "write_file",
            "append_file",
            "mkdir",
            "rm",
            "cp",
            "mv",
            "insert_line",
            "edit",
            "replace_range",
        }
    )
    # Tools whose successful calls record a workspace observation (their
    # contractor_observation); the Server reads the same set (TLS-R38).
    workspace_observation_tools = exported_tools
    infrastructure_channels = MappingProxyType({})
    requires_workspace = True
    workspace_access = "write"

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
        project_workspace: WorkspaceWriter | None = None,
    ) -> Mapping[str, Any]:
        del allocation_id, run_id, namespace, runtime_settings, workspace, adapter_handles
        require_selected_tools(selected, self.exported_tools)
        if project_workspace is None:
            raise FilesystemToolError("workspace_required")
        metrics = require_metrics(resources, "edit-files@1")
        session = _EditSession(project_workspace)
        builders: dict[str, Callable[[], Any]] = {
            "write_file": lambda: WriteFileTool(session, metrics),
            "append_file": lambda: AppendFileTool(session, metrics),
            "mkdir": lambda: MakeDirectoryTool(session, metrics),
            "rm": lambda: RemovePathTool(session, metrics),
            "cp": lambda: CopyPathTool(session, metrics),
            "mv": lambda: MovePathTool(session, metrics),
            "insert_line": lambda: InsertLineTool(session, metrics),
            "edit": lambda: EditTextTool(session, metrics),
            "replace_range": lambda: ReplaceRangeTool(session, metrics),
        }
        return {name: builders[name]() for name in selected}


class _EditSession:
    def __init__(self, writer: WorkspaceWriter) -> None:
        self._writer = writer
        self._closed = False

    async def close(self) -> None:
        self._closed = True

    async def invoke(
        self, operation: Callable[[], Awaitable[WorkspaceMutation]]
    ) -> dict[str, bool]:
        if self._closed:
            raise FilesystemToolError("workspace_not_found")
        try:
            result = await operation()
            return WorkspaceChangeResult({"changed": result.changed}, result.modified)
        except asyncio.CancelledError:
            raise
        except FilesystemToolError:
            raise
        except ProjectPathError:
            raise FilesystemToolError("workspace_path_invalid") from None
        except WorkspaceStorageError as error:
            code = error.args[0] if error.args else "workspace_unavailable"
            if code not in {
                "binary_file_unsupported",
                "workspace_limit_exceeded",
                "workspace_not_found",
                "workspace_path_invalid",
                "workspace_type_conflict",
                "workspace_unavailable",
            }:
                code = "workspace_unavailable"
            raise FilesystemToolError(code) from None
        except Exception:
            raise FilesystemToolError("workspace_unavailable") from None


class _BaseEditTool:
    name: str
    description: str

    def __init__(self, session: _EditSession, metrics: ToolMetrics) -> None:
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
        return modified_observation(result)

    async def _invoke(
        self, operation: Callable[[], Awaitable[WorkspaceMutation]]
    ) -> dict[str, bool]:
        return await instrumented_call(
            RecordedToolCall(self._metrics, self.name, {}),
            self._session.invoke(operation),
            lambda result: result,
        )


class WriteFileTool(_BaseEditTool):
    name = "write_file"
    description = """Atomically create or replace a UTF-8 project workspace file.

    Args:
        path: Project-relative file path.
        content: Complete replacement text, without displayed line numbers.

    Returns:
        changed is true only when the workspace changed.
    """

    async def __call__(self, path: str, content: str) -> dict[str, bool]:
        return await self._invoke(lambda: self._session._writer.write_text(path, content))


class AppendFileTool(_BaseEditTool):
    name = "append_file"
    description = """Append UTF-8 text to an existing project workspace file.

    Preserves the file newline style and inserts a separating newline when needed.

    Args:
        path: Project-relative path of an existing text file.
        content: Text to append, without displayed line numbers.

    Returns:
        changed is true only when the workspace changed.
    """

    async def __call__(self, path: str, content: str) -> dict[str, bool]:
        def transform(current: str) -> str:
            _require_editable_text(current)
            style = newline_style(current)
            addition = _normalize_newlines(content, style)
            separator = style if current and addition and not _ends_newline(current) else ""
            return current + separator + addition

        return await self._invoke(lambda: self._session._writer.update_text(path, transform))


class MakeDirectoryTool(_BaseEditTool):
    name = "mkdir"
    description = """Create a project workspace directory.

    Args:
        path: Project-relative directory path.
        parents: Create missing parent directories too; defaults to false.

    Returns:
        changed is true only when the workspace changed.
    """

    async def __call__(self, path: str, parents: bool = False) -> dict[str, bool]:
        _require_bool(parents)
        return await self._invoke(
            lambda: self._session._writer.make_directory(path, parents=parents)
        )


class RemovePathTool(_BaseEditTool):
    name = "rm"
    description = """Remove a text file or directory from the project workspace.

    Args:
        path: Project-relative path to remove.
        recursive: Allow removal of a directory subtree; defaults to false.

    Returns:
        changed is true only when the workspace changed.
    """

    async def __call__(self, path: str, recursive: bool = False) -> dict[str, bool]:
        _require_bool(recursive)
        return await self._invoke(
            lambda: self._session._writer.delete_path(path, recursive=recursive)
        )


class _TransferError(FilesystemToolError, ToolResultDiagnostic):
    def __init__(self, code: str, tool: str) -> None:
        super().__init__(code)
        self.model_details = {}
        self.diagnostic_message = (
            "Check that the source and destination parent directory exist. "
            "Supply the full unused destination path including the new name "
            "(e.g. docs/file.txt). Existing paths cannot be overwritten."
        )
        if tool == "cp":
            self.diagnostic_message += " Copying a directory requires recursive=true."


class _TransferTool(_BaseEditTool):
    async def _invoke(
        self, operation: Callable[[], Awaitable[WorkspaceMutation]]
    ) -> dict[str, bool]:
        try:
            return await super()._invoke(operation)
        except FilesystemToolError as error:
            if error.code in {
                "workspace_type_conflict",
                "workspace_not_found",
                "workspace_path_invalid",
            }:
                raise _TransferError(error.code, self.name) from None
            raise


class CopyPathTool(_TransferTool):
    name = "cp"
    description = """Copy a text file or directory within the project workspace.

    Args:
        source: Project-relative source path.
        destination: Full new path including the name, e.g. docs/file.txt.
            The parent must exist and the destination must be unused.
        recursive: Allow copying a directory subtree; defaults to false.

    Returns:
        changed is true only when the workspace changed.
    """

    async def __call__(
        self, source: str, destination: str, recursive: bool = False
    ) -> dict[str, bool]:
        _require_bool(recursive)
        return await self._invoke(
            lambda: self._session._writer.copy_path(source, destination, recursive=recursive)
        )


class MovePathTool(_TransferTool):
    name = "mv"
    description = """Move a managed path within the project workspace.

    Args:
        source: Project-relative source path.
        destination: Full new path including the name, e.g. docs/file.txt.
            The parent must exist and the destination must be unused.

    Returns:
        changed is true only when the workspace changed.
    """

    async def __call__(self, source: str, destination: str) -> dict[str, bool]:
        return await self._invoke(lambda: self._session._writer.move_path(source, destination))


class InsertLineTool(_BaseEditTool):
    name = "insert_line"
    description = """Insert UTF-8 text before a line in an existing project file.

    Read the file first to obtain current line numbers. Preserves newline style.

    Args:
        path: Project-relative file path.
        line: 1-based insertion boundary; total line count plus 1 appends at EOF.
        content: Text to insert, without displayed line numbers.

    Returns:
        changed is true only when the workspace changed.
    """

    async def __call__(self, path: str, line: int, content: str) -> dict[str, bool]:
        _require_positive_line(line)

        def transform(current: str) -> str:
            _require_editable_text(current)
            lines = split_lines(current, keepends=True)
            if line > len(lines) + 1:
                raise FilesystemToolError("workspace_line_invalid")
            style = newline_style(current)
            addition = _normalize_newlines(content, style)
            if line <= len(lines) and addition and not _ends_newline(addition):
                addition += style
            elif line > len(lines) and addition and current and not _ends_newline(current):
                # Appending at EOF separates the text like append_file does.
                addition = style + addition
            lines.insert(line - 1, addition)
            return "".join(lines)

        return await self._invoke(lambda: self._session._writer.update_text(path, transform))


class EditTextTool(_BaseEditTool):
    name = "edit"
    description = """Replace an exact text fragment in an existing project file.

    Read the file first and include enough surrounding text to make old unique.
    Matching preserves whitespace and indentation. Line endings are normalized
    only in files with a uniform newline style. Mixed files use literal text.
    A missing match or ambiguous match fails unless replace_all allows ambiguity.

    Args:
        path: Project-relative file path.
        old: Non-empty literal text to find, without displayed line numbers.
        new: Replacement text; empty deletes the matched text.
        replace_all: Replace every occurrence; false requires exactly one match.

    Returns:
        changed is true only when the workspace changed.
    """

    async def __call__(
        self,
        path: str,
        old: str,
        new: str,
        replace_all: bool = False,
    ) -> dict[str, bool]:
        _require_bool(replace_all)
        if not isinstance(old, str) or old == "":
            raise FilesystemToolError("workspace_edit_match_invalid")

        def transform(current: str) -> str:
            _require_editable_text(current)
            style = _uniform_newline(current)
            needle = _normalize_newlines(old, style)
            replacement = _normalize_newlines(new, style)
            count = current.count(needle)
            if count == 0 or (not replace_all and current.find(needle) != current.rfind(needle)):
                raise FilesystemToolError("workspace_edit_match_invalid")
            if count > MAX_EDIT_REPLACEMENTS:
                raise FilesystemToolError("workspace_limit_exceeded")
            return current.replace(needle, replacement, -1 if replace_all else 1)

        return await self._invoke(lambda: self._session._writer.update_text(path, transform))


class ReplaceRangeTool(_BaseEditTool):
    name = "replace_range"
    description = """Replace an inclusive line range in an existing project file.

    Read the file first: line numbers refer to current content and shift after
    edits. Use edit for a unique text fragment. Preserves the file newline style.

    Args:
        path: Project-relative file path.
        start_line: First existing line to replace, 1-based and inclusive.
        end_line: Last existing line to replace, inclusive and at least start_line.
        content: Replacement text without displayed line numbers; empty deletes
            the selected lines.

    Returns:
        changed is true only when the workspace changed.
    """

    async def __call__(
        self,
        path: str,
        start_line: int,
        end_line: int,
        content: str,
    ) -> dict[str, bool]:
        _require_positive_line(start_line)
        _require_positive_line(end_line)
        if end_line < start_line:
            raise FilesystemToolError("workspace_line_invalid")

        def transform(current: str) -> str:
            _require_editable_text(current)
            lines = split_lines(current, keepends=True)
            if start_line > len(lines) or end_line > len(lines):
                raise FilesystemToolError("workspace_line_invalid")
            selected = "".join(lines[start_line - 1 : end_line])
            style = _uniform_newline(selected)
            if start_line == end_line and not _ends_newline(selected):
                style = newline_style(current)
            replacement = _normalize_newlines(content, style)
            # The last replaced line keeps its line break, including the
            # file's trailing newline when the range ends at EOF.
            if (
                replacement
                and _ends_newline(lines[end_line - 1])
                and not _ends_newline(replacement)
            ):
                replacement += newline_style(lines[end_line - 1])
            lines[start_line - 1 : end_line] = [replacement] if replacement else []
            return "".join(lines)

        return await self._invoke(lambda: self._session._writer.update_text(path, transform))


def _uniform_newline(text: str) -> str | None:
    """Normalizing a mixed file's needle could select an entirely different occurrence."""
    pairs = text.count("\r\n")
    if pairs:
        return "\r\n" if text.count("\r") == text.count("\n") == pairs else None
    if "\r" in text:
        return None if "\n" in text else "\r"
    return "\n"


def _normalize_newlines(value: str, newline: str | None) -> str:
    if not isinstance(value, str):
        raise FilesystemToolError("binary_file_unsupported")
    if newline is None:
        return value
    return value.replace("\r\n", "\n").replace("\r", "\n").replace("\n", newline)


def _ends_newline(value: str) -> bool:
    return value.endswith(("\n", "\r"))


def _require_editable_text(value: str) -> None:
    if len(value) > MAX_EDIT_INPUT_BYTES:
        raise FilesystemToolError("workspace_limit_exceeded")
    try:
        if len(value.encode("utf-8")) > MAX_EDIT_INPUT_BYTES:
            raise FilesystemToolError("workspace_limit_exceeded")
    except UnicodeError:
        raise FilesystemToolError("binary_file_unsupported") from None


def _require_bool(value: bool) -> None:
    if not isinstance(value, bool):
        raise FilesystemToolError("workspace_operation_invalid")


def _require_positive_line(value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise FilesystemToolError("workspace_line_invalid")
