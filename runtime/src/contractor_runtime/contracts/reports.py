"""Private Runtime protocol reports models and validation."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Any, Literal, Self

from pydantic import (
    Field,
    ModelWrapValidatorHandler,
    PrivateAttr,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)

from contractor_runtime.contracts.base import (
    _RUNTIME_ADAPTER_ERROR_CODES,
    MAX_EXACT_INTEGER,
    WORKER_FAILURE_CODE_PATTERN,
    RuntimeAdapterRef,
    VersionedWireModel,
    WireModel,
    WireTimestamp,
    _bounded_completion,
    _require_text,
    _require_tool_arguments,
)
from contractor_runtime.contracts.compaction import WorkerCompactionProgress, WorkerModelPhases
from contractor_runtime.contracts.llm_cost import CostPhase, LLMCost, valid_model_name

# Every integer of RuntimeResources and of ExecutionMetrics, with its tools,
# workerBudget and summarizer members, lies between 0 and MAX_EXACT_INTEGER
# (OBS-R111, LIM-OBS-17).
ReportInteger = Annotated[int, Field(ge=0, le=MAX_EXACT_INTEGER)]


class ExecutionError(WireModel):
    code: str
    message: str = Field(max_length=4096)
    retryable: bool | None = None

    @model_validator(mode="after")
    def validate_error(self) -> Self:
        _require_text("code", self.code)
        _require_text("message", self.message, max_bytes=4096)
        return self


class ToolMetrics(WireModel):
    calls: ReportInteger | None = None
    succeeded: ReportInteger | None = None
    failed: ReportInteger | None = None


class WorkerBudgetMetrics(WireModel):
    max_model_calls: int = Field(gt=0, le=1000)
    max_tool_calls: int = Field(gt=0, le=10_000)
    max_total_tokens: int = Field(gt=0, le=100_000_000)
    observed_model_calls: ReportInteger
    observed_tool_calls: ReportInteger
    observed_total_tokens: ReportInteger
    token_usage_unavailable: ReportInteger
    exhausted: Literal["model_calls", "tool_calls", "total_tokens"] | None = None

    @model_validator(mode="after")
    def validate_observations(self) -> Self:
        # Model/tool observations span all committed call windows (WRK-R185).
        if self.exhausted == "model_calls" and self.observed_model_calls < self.max_model_calls:
            raise ValueError("model-call exhaustion is inconsistent")
        if self.exhausted == "tool_calls" and self.observed_tool_calls < self.max_tool_calls:
            raise ValueError("tool-call exhaustion is inconsistent")
        if self.exhausted == "total_tokens" and self.observed_total_tokens < self.max_total_tokens:
            raise ValueError("token exhaustion is inconsistent")
        return self


class WorkerSummarizerMetrics(WireModel):
    attempts: int = Field(gt=0, le=MAX_EXACT_INTEGER)
    succeeded: ReportInteger
    failed: ReportInteger
    model_calls: ReportInteger
    input_tokens: ReportInteger
    output_tokens: ReportInteger
    total_tokens: ReportInteger
    token_usage_unavailable: ReportInteger
    failure_codes: dict[str, int] = Field(max_length=64)

    @model_validator(mode="after")
    def validate_aggregate(self) -> Self:
        if self.succeeded + self.failed != self.attempts:
            raise ValueError("Worker summarizer terminal counts are inconsistent")
        if self.model_calls > self.attempts:
            raise ValueError("Worker summarizer model calls exceed attempts")
        if self.token_usage_unavailable > self.model_calls:
            raise ValueError("Worker summarizer missing-usage count exceeds model calls")
        failure_total = 0
        for code, count in self.failure_codes.items():
            if WORKER_FAILURE_CODE_PATTERN.fullmatch(code) is None or count <= 0:
                raise ValueError("Worker summarizer failure aggregate is invalid")
            failure_total += count
        if failure_total != self.failed:
            raise ValueError("Worker summarizer failure aggregate is inconsistent")
        return self


class ToolCallOutcome(StrEnum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class WorkerCompletionDiagnostics(WireModel):
    """Latest invocation facts; publication is not Audit evidence acceptance."""

    kind: Literal["audit-check-results@1"]
    phase: Literal["collecting", "sealed", "publishing", "published", "failed"]
    accepted_count: int = Field(ge=0, le=64)
    total_count: int = Field(ge=1, le=64)
    reminder_count: int = Field(ge=0, le=2)
    failure_code: str | None = Field(
        default=None, pattern=r"^[a-z][a-z0-9_]{0,63}$", exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def validate_completion(self) -> Self:
        if self.accepted_count > self.total_count or (
            self.phase in {"sealed", "publishing", "published"}
            and self.accepted_count != self.total_count
        ):
            raise ValueError("inconsistent completion counts")
        if (self.phase == "failed") != (self.failure_code is not None):
            raise ValueError("inconsistent completion failure")
        return self


ResourceReason = Literal[
    "unsupported_platform", "read_failed", "sampling_gap", "counter_reset", "invalid_report"
]
ResourceNumber = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class PerformanceMetricsRequest(WireModel):
    version: Literal[1]
    interval_seconds: Literal[15]

    @model_validator(mode="before")
    @classmethod
    def reject_coerced_literals(cls, value: Any) -> Any:
        if isinstance(value, dict):
            for key in ("version", "intervalSeconds", "interval_seconds"):
                if key in value and type(value[key]) is not int:
                    raise ValueError("performance request fields must be integers")
        return value


class DroppedSpanCounts(WireModel):
    """Locally discarded spans by reason; delivery may be ambiguous on I/O failure."""

    queue_overflow: int = Field(default=0, strict=True, ge=0, le=2**64 - 1)
    encoding_failed: int = Field(default=0, strict=True, ge=0, le=2**64 - 1)
    non_retryable: int = Field(default=0, strict=True, ge=0, le=2**64 - 1)
    retry_exhausted: int = Field(default=0, strict=True, ge=0, le=2**64 - 1)
    collector_rejected: int = Field(default=0, strict=True, ge=0, le=2**64 - 1)
    deadline_exceeded: int = Field(default=0, strict=True, ge=0, le=2**64 - 1)
    cancelled: int = Field(default=0, strict=True, ge=0, le=2**64 - 1)
    shutdown: int = Field(default=0, strict=True, ge=0, le=2**64 - 1)


class RuntimeAdapterMetrics(WireModel):
    nullable_fields = frozenset(
        {"flush_attempted", "flush_succeeded", "last_error_code", "dropped_spans"}
    )

    operations: int = Field(ge=0, le=2**64 - 1)
    failed_operations: int = Field(ge=0, le=2**64 - 1)
    flush_attempted: bool | None = None
    flush_succeeded: bool | None = None
    last_error_code: str | None = None
    dropped_spans: DroppedSpanCounts | None = None

    @model_validator(mode="after")
    def validate_metrics(self) -> Self:
        if self.failed_operations > self.operations:
            raise ValueError("Runtime adapter failures exceed operations")
        if (self.flush_attempted is None) != (self.flush_succeeded is None):
            raise ValueError("Runtime adapter flush fields must be present together")
        if self.flush_attempted is False and self.flush_succeeded:
            raise ValueError("Runtime adapter flush cannot succeed when not attempted")
        if (
            self.last_error_code is not None
            and self.last_error_code not in _RUNTIME_ADAPTER_ERROR_CODES
        ):
            raise ValueError("Runtime adapter lastErrorCode is invalid")
        return self


def logical_model_calls(direct: int | None, summary: WorkerSummarizerMetrics | None) -> int:
    """Minimum known calls including independent terminal summarization (OBS-R120)."""
    return min(MAX_EXACT_INTEGER, (direct or 0) + (summary.model_calls if summary else 0))


class PromptCacheHits(WireModel):
    hits: ReportInteger
    cached_input_tokens: ReportInteger


class ExecutionMetrics(WireModel):
    prompt_cache: dict[CostPhase, PromptCacheHits] | None = Field(
        default=None, min_length=1, max_length=4
    )
    model_phases: WorkerModelPhases | None = None
    phase_models: dict[CostPhase, str] | None = Field(default=None, min_length=1, max_length=4)
    llm_cost: LLMCost | None = None
    duration_ms: ReportInteger | None = None
    model_calls: ReportInteger | None = None
    input_tokens: ReportInteger | None = None
    output_tokens: ReportInteger | None = None
    total_tokens: ReportInteger | None = None
    tools: dict[str, ToolMetrics]
    worker_budget: WorkerBudgetMetrics | None = None
    summarizer: WorkerSummarizerMetrics | None = None

    @model_validator(mode="after")
    def validate_cost_coverage(self) -> Self:
        for phase, cache in (self.prompt_cache or {}).items():
            usage = getattr(self.model_phases, phase) if self.model_phases else None
            if (
                not usage
                or not 0 < cache.hits <= usage.model_calls
                or not cache.hits <= cache.cached_input_tokens <= usage.input_tokens
            ):
                raise ValueError("Invalid prompt cache measurement")
        for phase, model in (self.phase_models or {}).items():
            if (
                not valid_model_name(model)
                or self.model_phases is None
                or not getattr(self.model_phases, phase).model_calls
            ):
                raise ValueError("Selected model must identify an observed phase")
        if self.llm_cost is not None and self.llm_cost.calls < logical_model_calls(
            self.model_calls, self.summarizer
        ):
            raise ValueError("LLM cost omits logical model calls")
        return self

    @field_validator("tools")
    @classmethod
    def validate_tools(cls, value: dict[str, ToolMetrics]) -> dict[str, ToolMetrics]:
        for name in value:
            _require_text("tool name", name)
        return value


class ToolCallRecord(WireModel):
    call_id: str
    tool: str
    arguments: dict[str, Any] | None = None
    arguments_truncated: bool
    outcome: ToolCallOutcome
    duration_ms: int | None = Field(default=None, ge=0)
    result_size_bytes: int | None = Field(default=None, ge=0)
    error: ExecutionError | None = None

    @field_validator("arguments")
    @classmethod
    def absent_when_empty(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        # The Server encodes an empty summary as an absent member; one form on
        # both sides keeps their record sizes equal (OBS-R42).
        return value or None

    @model_validator(mode="after")
    def validate_call(self) -> Self:
        _require_text("callId", self.call_id)
        _require_text("tool", self.tool)
        if self.arguments is None and self.arguments_truncated:
            raise ValueError("absent arguments cannot be marked truncated")
        if self.arguments is not None:
            _require_tool_arguments(self.arguments)
        if (self.outcome is ToolCallOutcome.SUCCEEDED) == (self.error is not None):
            raise ValueError("tool outcome and error are inconsistent")
        return self


class RuntimeResources(WireModel):
    version: Literal[1]
    scope: Literal["runtime_process"]
    status: Literal["complete", "partial", "unavailable"]
    reason: ResourceReason | None = None
    duration_seconds: ResourceNumber | None = None
    cpu_user_seconds: ResourceNumber | None = None
    cpu_system_seconds: ResourceNumber | None = None
    rss_start_bytes: ReportInteger | None = None
    rss_end_bytes: ReportInteger | None = None
    rss_peak_observed_bytes: ReportInteger | None = None
    rss_sample_count: ReportInteger | None = None
    max_sample_gap_seconds: ResourceNumber | None = None

    @model_validator(mode="before")
    @classmethod
    def reject_null_and_coerced_version(cls, value: Any) -> Any:
        if isinstance(value, dict):
            if any(item is None for item in value.values()):
                raise ValueError("unknown resource fields must be omitted, not null")
            if "version" in value and type(value["version"]) is not int:
                raise ValueError("resource version must be an integer")
        return value

    @model_validator(mode="after")
    def validate_resources(self) -> Self:
        if (
            self.max_sample_gap_seconds is not None
            and self.duration_seconds is not None
            and self.max_sample_gap_seconds > self.duration_seconds
        ):
            raise ValueError("resource sampling gap exceeds duration")
        has_samples = self.rss_sample_count is not None and self.rss_sample_count > 0
        if has_samples != (self.rss_peak_observed_bytes is not None):
            raise ValueError("resource peak and sample count are inconsistent")
        boundaries = [v for v in (self.rss_start_bytes, self.rss_end_bytes) if v is not None]
        if any(
            self.rss_peak_observed_bytes is None or value > self.rss_peak_observed_bytes
            for value in boundaries
        ):
            raise ValueError("resource boundary exceeds observed peak")
        if boundaries and (self.rss_sample_count or 0) < len(boundaries):
            raise ValueError("resource sample count omits boundaries")
        if self.status == "complete" and (
            self.reason is not None
            or self.duration_seconds is None
            or self.cpu_user_seconds is None
            or self.cpu_system_seconds is None
            or len(boundaries) != 2
            or self.max_sample_gap_seconds is None
            or self.max_sample_gap_seconds > 30
        ):
            raise ValueError(
                "complete resources require successful boundaries and bounded coverage"
            )
        return self


class ExecutionReport(WireModel):
    compaction: WorkerCompactionProgress | None = None
    report_id: str
    complete: bool
    metrics: ExecutionMetrics
    tool_calls: list[ToolCallRecord]
    errors: list[ExecutionError]
    truncated: bool
    completion: WorkerCompletionDiagnostics | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @field_validator("completion", mode="before")
    @classmethod
    def bounded_completion(cls, value):
        return _bounded_completion(value)

    @field_validator("report_id")
    @classmethod
    def validate_report_id(cls, value: str) -> str:
        return _require_text("reportId", value)


class RuntimeReport(WireModel):
    nullable_fields = frozenset({"duration_ms", "stop_reason"})

    complete: bool
    duration_ms: int | None = Field(default=None, ge=0)
    stop_reason: str | None = None
    resources: RuntimeResources | None = None
    _resources_error: ResourceReason | None = PrivateAttr(default=None)
    adapters: dict[RuntimeAdapterRef, RuntimeAdapterMetrics]

    @property
    def resources_error(self) -> ResourceReason | None:
        return self._resources_error

    @model_validator(mode="wrap")
    @classmethod
    def isolate_resources(cls, value: Any, handler: ModelWrapValidatorHandler[Self]) -> Self:
        try:
            result = handler(value)
        except ValidationError as error:
            if not isinstance(value, dict) or "resources" not in value:
                raise
            if not all(item["loc"] and item["loc"][0] == "resources" for item in error.errors()):
                raise
            result = handler({key: item for key, item in value.items() if key != "resources"})
            result._resources_error = "invalid_report"
        if isinstance(value, dict) and "resources" in value and value["resources"] is None:
            result._resources_error = "invalid_report"
        return result

    @field_validator("resources", mode="before")
    @classmethod
    def validate_resource_members(cls, value: Any, info: ValidationInfo) -> Any:
        if isinstance(value, dict) and (
            info.mode == "json"
            or (isinstance(info.context, dict) and info.context.get("private_wire"))
        ):
            names = {field.alias or name for name, field in RuntimeResources.model_fields.items()}
            if value.keys() - names:
                raise ValueError("resources contain an unknown member")
        return value

    @field_validator("stop_reason")
    @classmethod
    def validate_stop_reason(cls, value: str | None) -> str | None:
        if value is not None:
            _require_text("stopReason", value)
        return value

    @field_validator("adapters")
    @classmethod
    def validate_adapters(
        cls, value: dict[RuntimeAdapterRef, RuntimeAdapterMetrics]
    ) -> dict[RuntimeAdapterRef, RuntimeAdapterMetrics]:
        if len(value) > 64:
            raise ValueError("Runtime adapter metrics exceed 64 entries")
        return value


class AllocationFinalReport(WireModel):
    report_id: str
    allocation_id: str
    started_at: WireTimestamp
    finished_at: WireTimestamp
    worker: ExecutionReport
    runtime: RuntimeReport

    @model_validator(mode="after")
    def validate_report(self) -> Self:
        _require_text("reportId", self.report_id)
        _require_text("allocationId", self.allocation_id)
        if self.finished_at < self.started_at:
            raise ValueError("finishedAt must not precede startedAt")
        if (
            len(self.model_dump_json(by_alias=True, exclude_none=True).encode("utf-8"))
            > 1024 * 1024
        ):
            raise ValueError("allocation final report exceeds 1 MiB")
        return self


class AllocationFinalResponse(VersionedWireModel):
    report: AllocationFinalReport
