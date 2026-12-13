"""Private source metadata for admitted Worker calls. Never retain result payloads."""

from collections import OrderedDict
from typing import Any

from pydantic import BaseModel, ConfigDict

from contractor_runtime.contracts import ArtifactRef
from contractor_runtime.toolsets.common.versions import (
    MAX_SELECTED_VERSION_BYTES,
    MAX_SELECTED_VERSIONS,
)


class WorkspaceWindow(BaseModel):
    model_config = ConfigDict(frozen=True)
    file: str
    digest: str
    start: int
    end: int


class CapturedRequest(BaseModel):
    model_config = ConfigDict(frozen=True)
    request_id: int


type OperationSource = ArtifactRef | WorkspaceWindow | CapturedRequest


class ObservedResult(dict[str, Any]):
    """A tool supplies its trusted descriptor outside the model-visible mapping."""

    __slots__ = ("source",)

    def __init__(self, result: dict[str, Any], source: OperationSource) -> None:
        super().__init__(result)
        self.source = source


class OperationSources:
    """One allocation counter, with observations scoped to a logical invocation."""

    def __init__(self) -> None:
        self._next = 1
        self._visible_before = 1
        self._entries: OrderedDict[int, tuple[OperationSource, int]] = OrderedDict()
        self._size = 0

    def admit(self) -> int:
        number = self._next
        self._next += 1
        return number

    def remember(self, number: int, source: OperationSource) -> None:
        size = len(source.model_dump_json().encode())
        if size > MAX_SELECTED_VERSION_BYTES:
            return
        while (
            len(self._entries) >= MAX_SELECTED_VERSIONS
            or self._size + size > MAX_SELECTED_VERSION_BYTES
        ):
            _, (_, expired) = self._entries.popitem(last=False)
            self._size -= expired
        self._entries[number] = (source.model_copy(deep=True), size)
        self._size += size

    def begin_response(self) -> None:
        # Even a correctly guessed sibling ID cannot select an unseen result.
        self._visible_before = self._next

    def lookup(self, number: int) -> OperationSource | None:
        entry = self._entries.get(number)
        if entry is None or number >= self._visible_before:
            return None
        return entry[0]

    def clear(self) -> None:
        # Shared ADK sessions may still contain prior numbers. Never recycle them.
        self._entries.clear()
        self._size = 0
