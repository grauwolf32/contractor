"""Small JSON logging setup that never serializes process settings."""

from __future__ import annotations

import json
import logging
import math
import re
from datetime import UTC, datetime

from contractor_runtime.contracts.base import MAX_EXACT_INTEGER, RESOURCE_ID_PATTERN

# Structured ``extra={...}`` fields a Runtime log record may carry. Each one is
# a reviewed, non-secret identifier, outcome or counter: capability probes,
# registration identity and the verified Podman policy. Any other extra is
# dropped so dependency records, and an accidental secret-bearing attribute,
# never reach the log sink. Add a field here only after checking every caller.
LOG_EXTRA_FIELDS = frozenset(
    {
        "archiveCacheHit",
        "archiveCacheMiss",
        "archiveCacheBypass",
        "archiveCacheCorruption",
        "archiveCacheSourceHit",
        "archiveCacheSkillHit",
        "archiveCacheChargedBytes",
        "capabilityKind",
        "capabilityRef",
        "durationMs",
        "instanceId",
        "podmanBindDiskQuotaEnforced",
        "podmanWorkspaceBytes",
        "podmanCPUs",
        "podmanImageDigest",
        "podmanImageState",
        "podmanImageCache",
        "podmanFetchBytes",
        "podmanMemoryBytes",
        "podmanNetwork",
        "podmanPids",
        "podmanSwapMaxBytes",
        "podmanTmpfsBytes",
        "probeOutcome",
    }
)
MAX_LOG_EXTRA_TEXT = 256
# Runtime-owned lifecycle metadata uses a narrower contract than historic
# capability fields. Never stringify an object or accept an arbitrary message.
DIAGNOSTIC_ID_FIELDS = frozenset(
    {
        "instanceId",
        "allocationId",
        "runId",
        "stageExecutionId",
        "logicalAgentName",
        "invocationId",
        "callId",
        "recoveryId",
    }
)
# These are response observations, not context bindings. Never carry a prior
# response ID into another physical request or logical model call.
DIAGNOSTIC_RESPONSE_ID_FIELDS = frozenset({"gatewayRequestId", "providerResponseId"})
DIAGNOSTIC_COUNT_FIELDS = frozenset(
    {
        "durationMs",
        "attempt",
        "recoveryPoll",
        "remainingMs",
        "requestTimeoutMs",
        "invocationRemainingMs",
        "cancellationCount",
        "pendingOperations",
        "inputBytes",
        "checkpointParts",
        "reusedBytes",
        "messageCount",
        "framingTokens",
        "outputReserve",
        "effectiveCeiling",
        "excessBytes",
        "documentBytes",
        "dispatchCount",
    }
)
DIAGNOSTIC_TEXT_FIELDS = frozenset({"phase", "ownerPhase", "outcome", "errorCode", "exceptionType"})
DIAGNOSTIC_ENUM_FIELDS = {
    "capacityRule": frozenset(
        {"document", "context", "request", "tail", "retained", "peak", "bounds"}
    ),
    "measurementScope": frozenset({"mandatory", "estimate", "document", "request"}),
}
DIAGNOSTIC_FIELDS = (
    frozenset(DIAGNOSTIC_ENUM_FIELDS)
    | DIAGNOSTIC_ID_FIELDS
    | DIAGNOSTIC_RESPONSE_ID_FIELDS
    | DIAGNOSTIC_COUNT_FIELDS
    | DIAGNOSTIC_TEXT_FIELDS
    | {"traceId", "ownedTaskFrames", "snapshotTruncated", "flushSettled", "flushSucceeded"}
)
LOG_EXTRA_FIELDS = LOG_EXTRA_FIELDS | DIAGNOSTIC_FIELDS
_DIAGNOSTIC_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]{0,95}")
_DIAGNOSTIC_FRAMES = re.compile(r"[A-Za-z0-9_.:>]{1,256}")
_UNSAFE = object()


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        event: dict[str, object] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname.lower(),
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info is not None and record.exc_info[0] is not None:
            event["exceptionType"] = record.exc_info[0].__name__
        for name in sorted(LOG_EXTRA_FIELDS):
            if name in record.__dict__:
                value = _diagnostic_scalar(name, record.__dict__[name])
                if value is not _UNSAFE:
                    event[name] = value
        return json.dumps(event, separators=(",", ":"), ensure_ascii=False)


def _diagnostic_scalar(name: str, value: object) -> object:
    if name not in DIAGNOSTIC_FIELDS:
        return _json_scalar(value)
    if name in DIAGNOSTIC_ID_FIELDS | DIAGNOSTIC_RESPONSE_ID_FIELDS:
        return value if type(value) is str and RESOURCE_ID_PATTERN.fullmatch(value) else _UNSAFE
    if name in DIAGNOSTIC_ENUM_FIELDS:
        return value if type(value) is str and value in DIAGNOSTIC_ENUM_FIELDS[name] else _UNSAFE
    if name in DIAGNOSTIC_COUNT_FIELDS:
        return value if type(value) is int and 0 <= value <= MAX_EXACT_INTEGER else _UNSAFE
    if name in DIAGNOSTIC_TEXT_FIELDS:
        return value if type(value) is str and _DIAGNOSTIC_WORD.fullmatch(value) else _UNSAFE
    if name == "traceId":
        return value if type(value) is str and re.fullmatch(r"[0-9a-f]{32}", value) else _UNSAFE
    if name == "ownedTaskFrames":
        return value if type(value) is str and _DIAGNOSTIC_FRAMES.fullmatch(value) else _UNSAFE
    return value if type(value) is bool else _UNSAFE


def safe_diagnostic_extra(values: dict[str, object]) -> dict[str, object]:
    """Project the closed lifecycle vocabulary without retaining unsafe values."""
    return {
        name: value
        for name, value in values.items()
        if name in DIAGNOSTIC_FIELDS | {"instanceId", "durationMs"}
        and _diagnostic_scalar(name, value) is not _UNSAFE
    }


def _json_scalar(value: object) -> object:
    """Keep only bounded JSON scalars; containers and objects are never rendered."""

    if value is None or type(value) in {bool, int}:
        return value
    if type(value) is float:
        return value if math.isfinite(value) else _UNSAFE
    if type(value) is str and len(value) <= MAX_LOG_EXTRA_TEXT:
        return value
    return _UNSAFE


class _RuntimeLogFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        # Enabling Runtime lifecycle DEBUG must not enable SDK request/event
        # dumps. Dependency WARNING+ follows the existing operator policy.
        return (
            record.name == "contractor_runtime"
            or record.name.startswith("contractor_runtime.")
            or record.levelno >= logging.WARNING
        )


def configure_logging(level: str) -> None:
    handler = logging.StreamHandler()
    handler.addFilter(_RuntimeLogFilter())
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level.upper())
    # Third-party INFO records include complete request/listener URLs. Runtime
    # Agent emits its own bounded lifecycle events, so keep dependency logs at
    # warning or above rather than publishing private endpoints incidentally.
    for dependency_logger in ("httpx", "httpcore", "uvicorn", "uvicorn.error"):
        logging.getLogger(dependency_logger).setLevel(logging.WARNING)
