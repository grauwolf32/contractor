"""Content-free workspace observations that model-visible tools report.

Workspace toolsets build one WorkspaceToolObservation per successful call; the
Worker's observation reducer (worker/observations.py) accumulates them.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from contractor_runtime.projectfs.paths import ProjectPathError, normalize_project_path


@dataclass(frozen=True, slots=True)
class WorkspaceToolObservation:
    """One content-free fact extracted from a successful model-visible call."""

    discovered: tuple[str, ...] = ()
    read: tuple[str, ...] = ()
    matched: tuple[str, ...] = ()
    modified: tuple[str, ...] = ()


def filesystem_tool_observation(
    tool_name: str,
    tool_args: Mapping[str, Any],
    result: Any,
) -> WorkspaceToolObservation | None:
    del tool_args
    document = _mapping(result)
    if tool_name == "ls":
        return WorkspaceToolObservation(discovered=_file_entry_paths(document, "entries"))
    if tool_name == "glob":
        return WorkspaceToolObservation(discovered=_file_entry_paths(document, "matches"))
    if tool_name == "read_file":
        return WorkspaceToolObservation(read=(_result_path(document),))
    if tool_name == "grep":
        return WorkspaceToolObservation(matched=_item_paths(document, "matches"))
    return None


class WorkspaceChangeResult(dict[str, Any]):
    """Keep the internal path list out of model responses and tool metrics."""

    def __init__(self, document: Mapping[str, Any], modified: tuple[str, ...]) -> None:
        super().__init__(document)
        self.modified = modified


def modified_observation(result: Any) -> WorkspaceToolObservation:
    if not isinstance(result, WorkspaceChangeResult):
        raise ValueError("missing workspace change information")
    return WorkspaceToolObservation(modified=result.modified)


def annotation_tool_observation(
    tool_args: Mapping[str, Any],
    result: Any,
) -> WorkspaceToolObservation:
    del tool_args
    document = _mapping(result)
    if document.get("changed") is not True:
        return WorkspaceToolObservation()
    return WorkspaceToolObservation(modified=(_result_path(document),))


def exact_observation_path(value: Any) -> str:
    """Return ``value`` if it is already a normalized project path, else raise ValueError."""

    if not isinstance(value, str):
        raise ValueError("workspace observation path is invalid")
    try:
        normalized = normalize_project_path(value, allow_root=False)
    except ProjectPathError:
        raise ValueError("workspace observation path is invalid") from None
    if normalized != value:
        raise ValueError("workspace observation path is not normalized")
    return normalized


def _mapping(value: Any) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("tool observation result is invalid")
    return value


def _file_entry_paths(document: Mapping[str, Any], field_name: str) -> tuple[str, ...]:
    items = document.get(field_name)
    if not isinstance(items, list):
        raise ValueError("tool observation entries are invalid")
    paths: list[str] = []
    for item in items:
        if not isinstance(item, Mapping) or not isinstance(item.get("type"), str):
            raise ValueError("tool observation entry is invalid")
        if item["type"] == "file":
            paths.append(_result_path(item))
    return tuple(paths)


def _item_paths(document: Mapping[str, Any], field_name: str) -> tuple[str, ...]:
    items = document.get(field_name)
    if not isinstance(items, list):
        raise ValueError("tool observation items are invalid")
    return tuple(_result_path(_mapping(item)) for item in items)


def _result_path(document: Mapping[str, Any]) -> str:
    return exact_observation_path(document.get("path"))
