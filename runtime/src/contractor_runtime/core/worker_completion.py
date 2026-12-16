"""Trusted Worker completion decisions and lifecycle boundary."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from contractor_runtime.contracts.allocation import WorkerCompletionContract
from contractor_runtime.contracts.artifacts import ArtifactRef
from contractor_runtime.contracts.reports import WorkerCompletionDiagnostics
from contractor_runtime.contracts.settings import WorkerSummarizerConfig
from contractor_runtime.contracts.worker import StageContentRequest, WorkerFailure, WorkerResult

MAX_COMPLETION_REMINDER_BYTES = 16 * 1024


@dataclass(frozen=True, slots=True)
class ContinueCompletion:
    reminder: str
    kind: Literal["continue"] = "continue"

    def __post_init__(self):
        if (
            not isinstance(self.reminder, str)
            or not self.reminder
            or len(self.reminder.encode()) > MAX_COMPLETION_REMINDER_BYTES
            or self.kind != "continue"
        ):
            raise ValueError("completion reminder must be bounded Runtime-authored text")


@dataclass(frozen=True, slots=True)
class CompleteCompletion:
    result: WorkerResult
    kind: Literal["complete"] = "complete"

    def __post_init__(self):
        if self.kind != "complete" or not isinstance(self.result, WorkerResult):
            raise ValueError("complete boundary requires a trusted WorkerResult")


@dataclass(frozen=True, slots=True)
class FailCompletion:
    failure: WorkerFailure
    kind: Literal["fail"] = "fail"

    def __post_init__(self):
        if self.kind != "fail" or not isinstance(self.failure, WorkerFailure):
            raise ValueError("failed boundary requires a bounded WorkerFailure")


CompletionDecision = ContinueCompletion | CompleteCompletion | FailCompletion


class WorkerCompletionError(ValueError):
    """Implementation-owned failure with a bounded code and retryability."""

    code: str
    retryable: bool = False


class PreparedWorkerCompletion(ABC):
    """Trusted allocation binding invoked outside model-controlled tool calls."""

    contract: WorkerCompletionContract
    required_tools: frozenset[str]
    diagnostics: WorkerCompletionDiagnostics | None
    diagnostics_sink: Callable[[WorkerCompletionDiagnostics], None] | None
    phase_sink: Callable[[WorkerCompletionDiagnostics], Awaitable[None]] | None

    @abstractmethod
    def reset_diagnostics(self) -> None: ...

    @abstractmethod
    async def record_phase(self, phase: str, failure_code: str | None = None) -> None: ...

    @abstractmethod
    def begin(self, invocation_id: str) -> None: ...

    @abstractmethod
    async def end(self) -> None: ...

    @abstractmethod
    def validate_request(self, request: StageContentRequest) -> WorkerFailure | None: ...

    @abstractmethod
    def failure(self, error: Exception) -> WorkerFailure: ...

    @abstractmethod
    async def ready_to_finish(self) -> bool:
        """Read trusted completeness without sealing, publishing or spending a reminder."""
        ...

    @abstractmethod
    async def finish(
        self,
        *,
        request: StageContentRequest,
        deadline: float,
        check_active: Callable[[], None],
    ) -> CompletionDecision: ...


@dataclass(frozen=True, slots=True)
class TerminalWrite:
    """Trusted opt-in on one prepared writer, independent of model-facing text."""

    target: ArtifactRef
    slot: str
    receipt: str
    readers: frozenset[str]
    action_names: frozenset[str] = frozenset()
    # Typed alternatives sharing a single prepared publication owner.
    writer_names: frozenset[str] = frozenset()


def bind_terminal_write(tools: Mapping[str, Any], namespace: str) -> TerminalWrite | None:
    writers = [
        (name, spec)
        for name, tool in tools.items()
        if (spec := getattr(tool, "terminal_write", None)) is not None
    ]
    if not writers:
        return None
    name, spec = writers[0]
    names = frozenset(key for key, _ in writers)
    if (
        not isinstance(spec, TerminalWrite)
        or any(binding is not spec for _, binding in writers)
        or names != (spec.writer_names or {name})
        or (spec.writer_names and spec.action_names)
        or any(getattr(tools[key], "name", None) != key for key in spec.writer_names)
        or spec.target.namespace != namespace
        or spec.target.revision is not None
        or tools.keys() - names - spec.readers
    ):
        raise ValueError("Terminal write needs one owner and only its permitted readers")
    return spec


def bind_worker_completion(
    *,
    tools: Mapping[str, Any],
    contract: WorkerCompletionContract | None,
    summarizer: WorkerSummarizerConfig | None,
) -> PreparedWorkerCompletion | None:
    bindings = [
        binding
        for tool in tools.values()
        if (binding := getattr(tool, "completion_binding", None)) is not None
    ]
    if contract is None:
        if bindings:
            raise ValueError("Completion tools require a trusted completion contract")
        return None
    if not bindings or summarizer is not None:
        raise ValueError("Worker completion requires its trusted prepared tool binding")
    binding = bindings[0]
    if (
        not isinstance(binding, PreparedWorkerCompletion)
        or binding.contract != contract
        or not binding.required_tools
        or any(value is not binding for value in bindings)
        or any(
            getattr(tools.get(name), "completion_binding", None) is not binding
            for name in binding.required_tools
        )
    ):
        raise ValueError("Worker completion requires its trusted prepared tool binding")
    return binding
