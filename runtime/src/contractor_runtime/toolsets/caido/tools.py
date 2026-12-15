"""Bounded model-facing tools over one allocation-scoped Caido client."""

from __future__ import annotations

import asyncio
import base64
import binascii
import ipaddress
import json
import math
import secrets
import time
from array import array
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from types import MappingProxyType
from typing import Any
from urllib.parse import urlunsplit

from google.adk.tools.tool_context import ToolContext

from contractor_runtime import threads
from contractor_runtime.adapters import AdapterHandles
from contractor_runtime.adapters.caido_graphql import (
    MAX_CAIDO_RESPONSE_BYTES,
    MAX_CAIDO_RESPONSE_ITEMS,
    CaidoClientError,
    CaidoGraphQLClient,
)
from contractor_runtime.adapters.host import EMPTY_ADAPTER_HANDLES
from contractor_runtime.artifacts import (
    ArtifactClient,
    ArtifactClientError,
    ArtifactTransportError,
)
from contractor_runtime.contracts.artifacts import ArtifactRef
from contractor_runtime.contracts.settings import RuntimeSettings
from contractor_runtime.core.target_policy import (
    TargetDenied,
    TargetPolicy,
    TargetPolicyConfig,
    validate_host_syntax,
)
from contractor_runtime.core.tool_metrics import RecordedToolCall, ToolMetrics
from contractor_runtime.redaction import REDACTED, runtime_secrets, substring_values
from contractor_runtime.shared_config import artifact_payload_max_bytes
from contractor_runtime.toolsets.common.artifact_visibility import (
    ArtifactObservingTool,
)
from contractor_runtime.toolsets.common.artifacts import ArtifactClientFactory
from contractor_runtime.toolsets.common.credentials import (
    RUNTIME_CREDENTIAL,
    RUNTIME_TARGET_CREDENTIAL,
    gateway_authorization,
    proxy_authorization,
    target_authorization,
)
from contractor_runtime.toolsets.common.factory import require_metrics, require_selected_tools
from contractor_runtime.toolsets.common.http_capture import (
    RecentHTTPCaptures,
    allocation_http_captures,
)
from contractor_runtime.toolsets.common.http_observations import HTTPObservationSink
from contractor_runtime.toolsets.common.observation_metadata import normalize_http_observations
from contractor_runtime.toolsets.common.resources import ToolResources
from contractor_runtime.toolsets.common.subscribers import notify_subscriber
from contractor_runtime.workspace import AllocationWorkspace

MAX_PAGE_SIZE = 100
MAX_OFFSET = 1_000_000_000
MAX_ID_BYTES = 256
MAX_SHORT_TEXT_BYTES = 8192
MAX_TERM_BYTES = 2048
MAX_SCOPE_TERMS = 256
MAX_PREVIEW_CHARACTERS = 8192
MAX_BINARY_PREVIEW_BYTES = 6144
MAX_TOOL_RESULT_BYTES = 1024 * 1024
MAX_PAYLOADS_PER_RESULT = 32
MAX_RAW_REQUEST_BYTES = 1024 * 1024
MAX_AUTOMATE_TARGETS = 32
MAX_AUTOMATE_PAYLOADS = 1000
MAX_AUTOMATE_PAYLOAD_BYTES = 1024 * 1024
MAX_AUTOMATE_DELAY_MS = 60_000
MAX_SCOPE_NAME_BYTES = 256
MAX_POLL_SECONDS = 60.0
POLL_INTERVAL_SECONDS = 0.5
MAX_POLL_ATTEMPTS = 121
CAIDO_OUTPUT_ARTIFACT_PREFIX = "caido.output."
REQUEST_TAG_HEADER = b"X-Request-Id"


@dataclass(frozen=True, slots=True, repr=False)
class _SitemapSnapshot:
    cursor_id: str
    rows: bytes
    offsets: array

    def cursor_offset(self, cursor: str) -> int:
        identity, separator, index = cursor.partition(".")
        if (
            identity != self.cursor_id
            or not separator
            or not index.isascii()
            or not index.isdecimal()
        ):
            raise CaidoToolError("caido_request_invalid")
        offset = int(index)
        if str(offset) != index or not 0 < offset < len(self.offsets) - 1:
            raise CaidoToolError("caido_request_invalid")
        return offset

    def page(self, offset: int, limit: int) -> dict[str, Any]:
        total = len(self.offsets) - 1

        def envelope(end: int) -> dict[str, Any]:
            value: dict[str, Any] = {
                "total_entries": total,
                "offset": offset,
                "truncated": end < total,
            }
            if end < total:
                value["next_cursor"] = f"{self.cursor_id}.{end}"
            return value

        return _encoded_page(self.rows, self.offsets, offset, limit, "entries", envelope)


@dataclass(frozen=True, slots=True, repr=False)
class _EncodedRows:
    """Validated provider members, each encoded once as compact tool-result JSON."""

    rows: bytes
    offsets: array

    @classmethod
    def build(cls, members: Iterable[dict[str, Any]]) -> _EncodedRows:
        rows = bytearray()
        offsets = array("Q", [0])
        for member in members:
            encoded = _tool_result_json(member)
            if len(rows) + len(encoded) > MAX_CAIDO_RESPONSE_BYTES:
                raise CaidoToolError("caido_response_too_large")
            rows.extend(encoded)
            offsets.append(len(rows))
        return cls(bytes(rows), offsets)


def _encoded_page(
    rows: bytes,
    offsets: array,
    offset: int,
    limit: int,
    field: str,
    envelope: Callable[[int], dict[str, Any]],
) -> dict[str, Any]:
    """Return the longest run of at most limit rows from offset that fits LIM-HTP-35.

    offset is at most the row count. envelope(end) returns the result members
    other than field for a page that ends before row end; it adds a
    continuation only while end is below the row count.
    """

    total = len(offsets) - 1

    def size(count: int) -> int:
        end = offset + count
        value = {field: [], **envelope(end)}
        return len(_tool_result_json(value)) + offsets[end] - offsets[offset] + max(0, count - 1)

    count = min(limit, total - offset)
    if count and size(count) > MAX_TOOL_RESULT_BYTES:
        # Non-final prefixes all carry a continuation that grows with end, so
        # their exact encoded sizes increase monotonically. Each row was
        # encoded only once.
        low, high = 0, count - 1
        while low < high:
            middle = (low + high + 1) // 2
            if size(middle) <= MAX_TOOL_RESULT_BYTES:
                low = middle
            else:
                high = middle - 1
        count = low
        if count == 0:
            raise CaidoToolError("caido_response_too_large")
    value = {
        field: [
            json.loads(rows[offsets[index] : offsets[index + 1]])
            for index in range(offset, offset + count)
        ],
        **envelope(offset + count),
    }
    return _bounded_result(value)


CAIDO_TOOL_NAMES = frozenset(
    {
        "caido_automate_results",
        "caido_automate_run",
        "caido_history",
        "caido_replay",
        "caido_request_detail",
        "caido_scope",
        "caido_sitemap",
        "caido_workflow_findings",
        "caido_workflow_list",
        "caido_workflow_run",
    }
)
_AUTOMATE_SORT_FIELDS = frozenset(
    {"RESP_STATUS_CODE", "RESP_LENGTH", "RESP_ROUNDTRIP_TIME", "POSITION", "PAYLOAD_0"}
)
_WORKFLOW_KINDS = frozenset({"convert", "active", "passive"})
_SITEMAP_DEPTHS = frozenset({"DIRECT", "ALL"})
_AUTOMATE_STRATEGIES = frozenset({"SEQUENTIAL", "PARALLEL", "MATRIX", "ALL"})
_ERROR_RETRYABILITY = MappingProxyType(
    {
        "caido_not_configured": False,
        "caido_request_invalid": False,
        "caido_target_denied": False,
        "caido_request_failed": True,
        "caido_response_invalid": False,
        "caido_response_too_large": False,
    }
)
_CREDENTIAL_HEADER_NAMES = frozenset({b"authorization", b"proxy-authorization"})
_MAX_HEADER_NAME_BYTES = 64


class CaidoToolError(RuntimeError):
    """Stable content-free failure returned through the Worker tool boundary."""

    def __init__(self, code: str, *, retryable: bool | None = None) -> None:
        normalized = code if code in _ERROR_RETRYABILITY else "caido_request_failed"
        self.code = normalized
        self.retryable = _ERROR_RETRYABILITY[normalized] if retryable is None else bool(retryable)
        super().__init__(f"Caido operation failed ({normalized})")


@dataclass(frozen=True, slots=True)
class _CaidoRedaction:
    """Runtime credentials that Caido may have recorded, and their replacements.

    The tool-http, tool-subprocess and llm-gateway routes may use Caido as their
    forward proxy, and Caido stores every request as sent: with the
    Authorization and Proxy-Authorization values Runtime injected. A header
    line carrying one of those exact values becomes a marker at any length.
    Other Runtime secrets, and long injected values elsewhere in a message (an
    echoing response, for example), are replaced only when they are long enough
    to match as substrings under the shared policy.
    """

    credentials: Mapping[bytes, bytes] = field(default_factory=dict)
    substrings: tuple[str, ...] = ()

    @classmethod
    def from_settings(cls, settings: RuntimeSettings) -> _CaidoRedaction:
        credentials: dict[bytes, bytes] = {}
        derived: list[str] = []
        # The project target credential is listed last so its marker wins when
        # an infrastructure route happens to use the same value.
        for value, marker in (
            (gateway_authorization(settings), RUNTIME_CREDENTIAL),
            (proxy_authorization(settings), RUNTIME_CREDENTIAL),
            (target_authorization(settings), RUNTIME_TARGET_CREDENTIAL),
        ):
            if value is None:
                continue
            credentials[_credential_key(value.encode())] = marker.encode()
            # The complete header value and, for Basic, its base64 credential.
            derived.extend((value, value.partition(" ")[2]))
        return cls(
            credentials=MappingProxyType(credentials),
            substrings=substring_values((*runtime_secrets(settings), *derived)),
        )

    def message(self, raw: bytes) -> bytes:
        """Scrub one raw HTTP message, or other bytes returned by Caido."""

        if self.credentials:
            lines = raw.split(b"\n")
            for index, line in enumerate(lines):
                name, separator, value = line.partition(b":")
                if (
                    not separator
                    or len(name) > _MAX_HEADER_NAME_BYTES
                    or name.strip(b" \t").lower() not in _CREDENTIAL_HEADER_NAMES
                ):
                    continue
                marker = self.credentials.get(_credential_key(value))
                if marker is not None:
                    ending = b"\r" if line.endswith(b"\r") else b""
                    lines[index] = name + b": " + marker + ending
            raw = b"\n".join(lines)
        for secret in self.substrings:
            raw = raw.replace(secret.encode(), REDACTED.encode())
        return raw

    def result(self, value: Any) -> Any:
        """Replace long Runtime secrets in every string of a tool result."""

        if not self.substrings:
            return value
        if isinstance(value, str):
            for secret in self.substrings:
                value = value.replace(secret, REDACTED)
            return value
        if isinstance(value, dict):
            return {key: self.result(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self.result(item) for item in value]
        return value


def _credential_key(value: bytes) -> bytes:
    # Header values compare with optional whitespace removed and the
    # authentication scheme case-folded, as HTTP defines both.
    scheme, _, credentials = value.strip(b" \t\r").partition(b" ")
    return scheme.lower() + b" " + credentials.strip(b" \t")


class CaidoToolsetFactory:
    ref = "caido@1"
    exported_tools = CAIDO_TOOL_NAMES
    infrastructure_channels = MappingProxyType(
        {tool: frozenset({"caido-graphql-client"}) for tool in sorted(exported_tools)}
    )
    # Every tool's result carries captured HTTP traffic or HTTP session
    # material, including tools added later.

    def __init__(
        self,
        artifact_client_factory: ArtifactClientFactory | None = None,
        *,
        target_policy: TargetPolicyConfig | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._artifact_client_factory = artifact_client_factory or _unconfigured_client
        self._target_policy = target_policy or TargetPolicyConfig()
        self._sleep = sleep
        self._monotonic = monotonic

    async def probe(self) -> frozenset[str]:
        return CAIDO_TOOL_NAMES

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
        project_workspace: Any = None,
    ) -> Mapping[str, Any]:
        del run_id, workspace, project_workspace
        require_selected_tools(
            selected, CAIDO_TOOL_NAMES, description="unavailable selected Caido tools"
        )
        metrics = require_metrics(resources, "caido@1")
        handle = adapter_handles.caido_graphql
        if not isinstance(handle, CaidoGraphQLClient):
            raise CaidoToolError("caido_not_configured")
        policy = await self._target_policy.build(runtime_settings)
        session = _CaidoSession(
            handle=handle,
            artifact_client=self._artifact_client_factory(allocation_id, runtime_settings),
            namespace=namespace,
            metric_secrets=runtime_secrets(runtime_settings),
            redaction=_CaidoRedaction.from_settings(runtime_settings),
            target_policy=policy,
            sleep=self._sleep,
            monotonic=self._monotonic,
            captures=allocation_http_captures(resources),
            observation_sink=resources.caido_observation_sink,
        )
        builders: dict[str, Callable[[], _CaidoTool]] = {
            "caido_scope": lambda: CaidoScopeTool(session, metrics),
            "caido_history": lambda: CaidoHistoryTool(session, metrics),
            "caido_request_detail": lambda: CaidoRequestDetailTool(session, metrics),
            "caido_replay": lambda: CaidoReplayTool(session, metrics),
            "caido_automate_run": lambda: CaidoAutomateRunTool(session, metrics),
            "caido_automate_results": lambda: CaidoAutomateResultsTool(session, metrics),
            "caido_sitemap": lambda: CaidoSitemapTool(session, metrics),
            "caido_workflow_list": lambda: CaidoWorkflowListTool(session, metrics),
            "caido_workflow_run": lambda: CaidoWorkflowRunTool(session, metrics),
            "caido_workflow_findings": lambda: CaidoWorkflowFindingsTool(session, metrics),
        }
        return {name: builders[name]() for name in selected}


class _CaidoSession:
    def __init__(
        self,
        *,
        handle: CaidoGraphQLClient,
        artifact_client: ArtifactClient,
        namespace: str,
        metric_secrets: tuple[str, ...],
        redaction: _CaidoRedaction,
        target_policy: TargetPolicy,
        sleep: Callable[[float], Awaitable[None]],
        monotonic: Callable[[], float],
        captures: RecentHTTPCaptures,
        observation_sink: HTTPObservationSink | None = None,
    ) -> None:
        self._handle: CaidoGraphQLClient | None = handle
        self._artifact_client: ArtifactClient | None = artifact_client
        self._namespace = namespace
        self._metric_secrets = metric_secrets
        self._redaction = redaction
        self._target_policy = target_policy
        self._nonce = secrets.token_hex(8)
        self._next_artifact = 1
        self._next_action = 1
        self._sleep = sleep
        self._monotonic = monotonic
        self._lock = asyncio.Lock()
        self._closed = False
        self._captures = captures
        self._captures.bind_stored_reader(self._read_stored_exchange)
        self._observation_sink = observation_sink
        self._sitemap_snapshot: _SitemapSnapshot | None = None

    @property
    def metric_secrets(self) -> tuple[str, ...]:
        return self._metric_secrets

    @property
    def artifact_client(self) -> ArtifactClient | None:
        return self._artifact_client

    def redact_result(self, value: Any) -> Any:
        return self._redaction.result(value)

    async def _notify_observations(self, observations: Callable[[], list[dict]]) -> None:
        sink = self._observation_sink
        if sink is None:
            return

        async def prepare_and_notify() -> None:
            accepted, gaps = await threads.to_thread_until_done(
                lambda: normalize_http_observations(observations()),
                name="caido-observation-metadata",
            )
            if gaps:
                await sink.receive(accepted, gaps=gaps)
            elif accepted:
                await sink.receive(accepted)

        await notify_subscriber(prepare_and_notify, name="caido-observation")

    def _require_target(self, host: str, port: int) -> None:
        try:
            self._target_policy.check_host(host, port)
        except TargetDenied:
            raise CaidoToolError("caido_target_denied") from None

    async def scopes(self, limit: int, offset: int) -> dict[str, Any]:
        selected_limit, selected_offset = _page(limit, offset)
        async with self._lock:
            data = await self._execute("scopes")
            return await threads.to_thread_until_done(
                _catalog_page,
                data,
                "scopes",
                _scope,
                selected_offset,
                selected_limit,
                name="caido-scope-catalog",
            )

    async def create_scope(
        self, name: str, allowlist: Sequence[str], denylist: Sequence[str]
    ) -> dict[str, Any]:
        selected_name = _request_text(name, maximum=MAX_SCOPE_NAME_BYTES)
        selected_allow = _request_string_list(
            allowlist, maximum=MAX_SCOPE_TERMS, item_bytes=MAX_TERM_BYTES
        )
        selected_deny = _request_string_list(
            denylist, maximum=MAX_SCOPE_TERMS, item_bytes=MAX_TERM_BYTES
        )
        if len(selected_allow) + len(selected_deny) > MAX_SCOPE_TERMS:
            raise CaidoToolError("caido_request_invalid")
        async with self._lock:
            data = await self._execute_mutation(
                "create_scope",
                {
                    "input": {
                        "name": selected_name,
                        "allowlist": selected_allow,
                        "denylist": selected_deny,
                    }
                },
            )
            selected = _exact_object(data, {"createScope"})
            result = _exact_object(selected["createScope"], {"error", "scope"})
            domain_error = _domain_error(result["error"])
            if domain_error is not None:
                return {"status": "rejected", "error_code": domain_error}
            if result["scope"] is None:
                raise CaidoToolError("caido_response_invalid")
            scope = _scope(result["scope"])
            if scope["name"] != selected_name:
                raise CaidoToolError("caido_response_invalid")
            return _bounded_result({"status": "created", "scope": scope})

    async def history(self, filter_text: str, limit: int, offset: int) -> dict[str, Any]:
        selected_filter = _filter(filter_text)
        selected_limit, selected_offset = _page(limit, offset)
        variables: dict[str, Any] = {
            "limit": selected_limit,
            "offset": selected_offset,
            "order": {"by": "ID", "ordering": "DESC"},
        }
        if selected_filter:
            variables["filter"] = {"code": selected_filter}
        async with self._lock:
            data = await self._execute("requests_by_offset", variables)
            connection = _connection(data, "requestsByOffset", selected_limit)
            requests = [_request_summary(node) for node in connection["nodes"]]
            result = _bounded_result(
                {
                    "count": connection["count"],
                    "offset": selected_offset,
                    "requests": requests,
                }
            )
            if self._observation_sink is not None:
                await self._notify_observations(
                    lambda: [_request_observation(row, row["status_code"]) for row in requests],
                )
            return result

    async def _read_stored_exchange(self, source: str, request_id: str, invocation_id: str) -> None:
        if source != "caido":
            raise ValueError("stored exchange is unavailable for this source")
        await self.request_detail(request_id, invocation_id)

    async def request_detail(
        self, request_id: str, invocation_id: str | None = None
    ) -> dict[str, Any]:
        selected_id = _request_identifier(request_id)
        async with self._lock:
            data = await self._execute("request_detail", {"id": selected_id})
            _exact_object(data, {"request"})
            if data["request"] is None:
                return {"request_id": selected_id, "status": "not_found"}
            request, raw_request, raw_response = await threads.to_thread_until_done(
                _request_detail_exchange,
                data["request"],
                self._redaction,
                name="caido-request-detail",
            )
            if request["id"] != selected_id:
                raise CaidoToolError("caido_response_invalid")
            response = request["response"]
            if self._observation_sink is not None:
                await self._notify_observations(
                    lambda: [
                        _request_observation(request, response["status_code"] if response else None)
                    ],
                )
            await self._remember_exchange(
                request["id"],
                request["method"],
                _captured_url(
                    request["host"],
                    request["port"],
                    request["is_tls"],
                    request["path"],
                    request["query"],
                ),
                raw_request,
                raw_response,
                response["status_code"] if response is not None else None,
                invocation_id,
            )
            return _bounded_result(request)

    async def replay(
        self,
        *,
        request_id: str,
        raw_request: str,
        host: str,
        port: int,
        is_tls: bool,
        wait: bool,
        timeout_seconds: int | float,
        invocation_id: str | None = None,
    ) -> dict[str, Any]:
        selected_request_id = _optional_identifier(request_id)
        if type(wait) is not bool or type(is_tls) is not bool:
            raise CaidoToolError("caido_request_invalid")
        timeout = _request_number(timeout_seconds, minimum=1.0, maximum=MAX_POLL_SECONDS)
        if selected_request_id:
            if raw_request or host:
                raise CaidoToolError("caido_request_invalid")
        else:
            if not isinstance(raw_request, str) or not raw_request or not host:
                raise CaidoToolError("caido_request_invalid")
            if _request_utf8_size(raw_request) > MAX_RAW_REQUEST_BYTES:
                raise CaidoToolError("caido_request_invalid")
            self._require_target(
                _connection_host(host), _integer(port, minimum=1, maximum=65535, request=True)
            )

        async with self._lock:
            if selected_request_id:
                detail_data = await self._execute("request_detail", {"id": selected_request_id})
                _exact_object(detail_data, {"request"})
                if detail_data["request"] is None:
                    return {"request_id": selected_request_id, "status": "not_found"}
                detail, raw_bytes = await threads.to_thread_until_done(
                    _stored_request,
                    detail_data["request"],
                    selected_request_id,
                    name="caido-stored-request",
                )
                connection = {
                    "host": _connection_host(detail["host"]),
                    "port": _required_integer(detail["port"], minimum=1, maximum=65535),
                    "isTLS": detail["is_tls"],
                }
                self._require_target(connection["host"], connection["port"])
                source: dict[str, Any] = {"id": selected_request_id}
            else:
                raw_bytes = raw_request.encode()
                connection = {"host": host, "port": port, "isTLS": is_tls}
                source = {
                    "raw": {
                        "connectionInfo": connection,
                        "raw": "",
                    }
                }

            request_tag = self._next_request_tag()
            raw_blob, _ = await threads.to_thread_until_done(
                _tagged_request_blob, raw_bytes, request_tag, (), name="caido-request-tag"
            )
            if "raw" in source:
                source["raw"]["raw"] = raw_blob

            created = await self._execute_mutation(
                "create_replay_session", {"input": {"requestSource": source}}
            )
            session = _replay_session(created)
            started = await self._execute_mutation(
                "start_replay_task",
                {
                    "sessionId": session["id"],
                    "input": {
                        "raw": raw_blob,
                        "connection": connection,
                        "settings": {
                            "placeholders": [],
                            "updateContentLength": True,
                            "connectionClose": False,
                        },
                    },
                },
            )
            start = _replay_start(started)
            if start["error_code"] is not None:
                return {
                    "session_id": session["id"],
                    "request_tag": request_tag,
                    "status": "rejected",
                    "error_code": start["error_code"],
                }
            entry_id = start["entry_id"] or session["entry_id"]
            base_result = {
                "session_id": session["id"],
                "entry_id": entry_id,
                "task_id": start["task_id"],
                "request_tag": request_tag,
            }
            if not wait or entry_id is None:
                return _bounded_result({**base_result, "status": "started"})
            deadline = self._monotonic() + timeout
            attempts = min(MAX_POLL_ATTEMPTS, math.ceil(timeout / POLL_INTERVAL_SECONDS) + 1)
            for _attempt in range(attempts):
                try:
                    polled = await self._execute("replay_entry", {"id": entry_id})
                except CaidoToolError as error:
                    raise CaidoToolError(error.code, retryable=False) from None
                observation = await threads.to_thread_until_done(
                    _replay_exchange,
                    polled,
                    entry_id,
                    self._redaction,
                    name="caido-replay-observation",
                )
                if observation is not None:
                    if observation["status"] == "failed":
                        return _bounded_result({**base_result, "status": "failed"})
                    raw_response = observation.pop("_raw_response")
                    raw_replayed_request = observation.pop("_raw_request")
                    created_at = observation.pop("_created_at")
                    if self._observation_sink is not None:
                        await self._notify_observations(
                            lambda observation=observation, created_at=created_at: [
                                _request_observation(
                                    {
                                        "method": observation["method"],
                                        "host": connection["host"],
                                        "port": connection["port"],
                                        "is_tls": connection["isTLS"],
                                        "path": observation["path"],
                                        "query": observation["query"],
                                        "created_at": created_at,
                                    },
                                    observation["status_code"],
                                )
                            ],
                        )
                    await self._remember_exchange(
                        observation["request_id"],
                        observation["method"],
                        _captured_url(
                            connection["host"],
                            connection["port"],
                            connection["isTLS"],
                            observation["path"],
                            observation["query"],
                        ),
                        raw_replayed_request,
                        raw_response,
                        observation["status_code"],
                        invocation_id,
                    )
                    return _bounded_result({**base_result, **observation})
                remaining = deadline - self._monotonic()
                if remaining <= 0:
                    break
                await self._sleep(min(POLL_INTERVAL_SECONDS, remaining))
            return _bounded_result({**base_result, "status": "timeout"})

    async def automate_run(
        self,
        *,
        request_id: str,
        targets: Sequence[str],
        payloads: Sequence[str],
        strategy: str,
        workers: int,
        delay_ms: int,
    ) -> dict[str, Any]:
        selected_request_id = _request_identifier(request_id)
        selected_targets = _request_string_list(
            targets,
            maximum=MAX_AUTOMATE_TARGETS,
            item_bytes=MAX_SHORT_TEXT_BYTES,
            allow_controls=True,
        )
        selected_payloads = _request_string_list(
            payloads,
            maximum=MAX_AUTOMATE_PAYLOADS,
            item_bytes=MAX_SHORT_TEXT_BYTES,
            allow_empty=True,
            allow_controls=True,
        )
        if not selected_targets or len(selected_targets) != len(set(selected_targets)):
            raise CaidoToolError("caido_request_invalid")
        if not selected_payloads:
            raise CaidoToolError("caido_request_invalid")
        if sum(len(item.encode()) for item in selected_payloads) > MAX_AUTOMATE_PAYLOAD_BYTES:
            raise CaidoToolError("caido_request_invalid")
        if not isinstance(strategy, str) or strategy not in _AUTOMATE_STRATEGIES:
            raise CaidoToolError("caido_request_invalid")
        selected_workers = _integer(workers, minimum=1, maximum=50, request=True)
        selected_delay = _integer(delay_ms, minimum=0, maximum=MAX_AUTOMATE_DELAY_MS, request=True)

        async with self._lock:
            detail_data = await self._execute("request_detail", {"id": selected_request_id})
            _exact_object(detail_data, {"request"})
            if detail_data["request"] is None:
                return {"request_id": selected_request_id, "status": "not_found"}
            detail, raw_bytes = await threads.to_thread_until_done(
                _stored_request,
                detail_data["request"],
                selected_request_id,
                name="caido-stored-request",
            )
            connection = {
                "host": _connection_host(detail["host"]),
                "port": _required_integer(detail["port"], minimum=1, maximum=65535),
                "isTLS": detail["is_tls"],
            }
            self._require_target(connection["host"], connection["port"])
            request_tag = self._next_request_tag()
            raw_blob, placeholders = await threads.to_thread_until_done(
                _tagged_request_blob,
                raw_bytes,
                request_tag,
                selected_targets,
                name="caido-request-tag",
            )

            created = await self._execute_mutation(
                "create_automate_session",
                {"input": {"requestSource": {"id": selected_request_id}}},
            )
            session = _automate_create(created)
            settings = {
                "closeConnection": False,
                "updateContentLength": True,
                "strategy": strategy,
                "concurrency": {"workers": selected_workers, "delay": selected_delay},
                "placeholders": placeholders,
                "payloads": [
                    {
                        "options": {"simpleList": {"list": selected_payloads}},
                        "preprocessors": [],
                    }
                ],
                "redirect": {"strategy": "NEVER", "max": 0},
                "retryOnFailure": {"maximumRetries": 0, "backoff": 0},
            }
            updated = await self._execute_mutation(
                "update_automate_session",
                {
                    "id": session["id"],
                    "input": {
                        "raw": raw_blob,
                        "connection": connection,
                        "settings": settings,
                    },
                },
            )
            update = _automate_update(updated, session["id"], placeholders, strategy)
            if update["error_code"] is not None:
                return _bounded_result(
                    {
                        "session_id": session["id"],
                        "request_tag": request_tag,
                        "status": "rejected",
                        "error_code": update["error_code"],
                    }
                )
            started = await self._execute_mutation(
                "start_automate_task", {"automateSessionId": session["id"]}
            )
            task = _automate_start(started)
            return _bounded_result(
                {
                    "session_id": session["id"],
                    "task_id": task["task_id"],
                    "entry_id": task["entry_id"],
                    "entry_name": task["entry_name"],
                    "request_tag": request_tag,
                    "target_count": len(selected_targets),
                    "payload_count": len(selected_payloads),
                    "strategy": strategy,
                    "status": "started",
                }
            )

    async def automate_results(
        self,
        session_id: str,
        entry_id: str,
        limit: int,
        offset: int,
        sort_by: str,
        ascending: bool,
    ) -> dict[str, Any]:
        selected_session = _request_identifier(session_id)
        selected_entry = _optional_identifier(entry_id)
        selected_limit, selected_offset = _page(limit, offset)
        if not isinstance(sort_by, str) or sort_by not in _AUTOMATE_SORT_FIELDS:
            raise CaidoToolError("caido_request_invalid")
        if type(ascending) is not bool:
            raise CaidoToolError("caido_request_invalid")
        async with self._lock:
            data = await self._execute("automate_session", {"id": selected_session})
            _exact_object(data, {"automateSession"})
            if data["automateSession"] is None:
                return {"session_id": selected_session, "status": "not_found"}
            # The whole entry list is validated and searched off the loop: an
            # explicit or newest entry may follow any number of others.
            found = await threads.to_thread_until_done(
                _automate_session_entry,
                data["automateSession"],
                selected_session,
                selected_entry,
                name="caido-automate-session",
            )
            if found is None:
                if not selected_entry:
                    return {"session_id": selected_session, "status": "no_entries"}
                return {
                    "session_id": selected_session,
                    "entry_id": selected_entry,
                    "status": "not_found",
                }
            selected_entry = found
            data = await self._execute(
                "automate_entry_requests",
                {
                    "id": selected_entry,
                    "limit": selected_limit,
                    "offset": selected_offset,
                    "order": {
                        "by": sort_by,
                        "ordering": "ASC" if ascending else "DESC",
                    },
                },
            )
            _exact_object(data, {"automateEntry"})
            if data["automateEntry"] is None:
                return {
                    "session_id": selected_session,
                    "entry_id": selected_entry,
                    "status": "not_found",
                }
            entry = await threads.to_thread_until_done(
                _automate_entry,
                data["automateEntry"],
                selected_entry,
                selected_limit,
                name="caido-automate-results",
            )
            return _bounded_result(
                {
                    "session_id": selected_session,
                    "entry_id": selected_entry,
                    "total_results": entry["count"],
                    "offset": selected_offset,
                    "results": entry["results"],
                }
            )

    async def sitemap(
        self, parent_id: str, scope_id: str, depth: str, cursor: str, limit: int
    ) -> dict[str, Any]:
        selected_parent = _optional_identifier(parent_id)
        selected_scope = _optional_identifier(scope_id)
        if not isinstance(depth, str) or depth not in _SITEMAP_DEPTHS:
            raise CaidoToolError("caido_request_invalid")
        if not isinstance(cursor, str) or len(cursor) > MAX_ID_BYTES:
            raise CaidoToolError("caido_request_invalid")
        selected_limit, _ = _page(limit, 0)
        if cursor and (selected_parent or selected_scope or depth != "DIRECT"):
            raise CaidoToolError("caido_request_invalid")
        async with self._lock:
            if self._closed or self._handle is None:
                raise CaidoToolError("caido_request_failed")
            if self._handle.closed:
                raise CaidoToolError("caido_request_invalid")
            if cursor:
                snapshot = self._sitemap_snapshot
                if snapshot is None:
                    raise CaidoToolError("caido_request_invalid")
                offset = snapshot.cursor_offset(cursor)
                return await threads.to_thread_until_done(
                    snapshot.page, offset, selected_limit, name="caido-sitemap-page"
                )
            # A new browse or refresh replaces the sole retained snapshot.
            self._sitemap_snapshot = None
            if selected_parent:
                data = await self._execute(
                    "sitemap_descendants",
                    {"parentId": selected_parent, "depth": depth},
                )
                field = "sitemapDescendantEntries"
                include_parent = True
            else:
                variables = {} if not selected_scope else {"scopeId": selected_scope}
                data = await self._execute("sitemap_root", variables)
                field = "sitemapRootEntries"
                include_parent = False
            _exact_object(data, {field})
            connection = _exact_object(data[field], {"nodes"})
            snapshot = await threads.to_thread_until_done(
                lambda: _sitemap_snapshot(connection["nodes"], include_parent=include_parent),
                name="caido-sitemap-snapshot",
            )
            result = await threads.to_thread_until_done(
                snapshot.page, 0, selected_limit, name="caido-sitemap-page"
            )
            self._sitemap_snapshot = snapshot
            return result

    async def workflow_list(self, kind: str, limit: int, offset: int) -> dict[str, Any]:
        if not isinstance(kind, str):
            raise CaidoToolError("caido_request_invalid")
        selected_kind = kind.strip().lower()
        if selected_kind and selected_kind not in _WORKFLOW_KINDS:
            raise CaidoToolError("caido_request_invalid")
        selected_limit, selected_offset = _page(limit, offset)

        def member(value: object) -> dict[str, Any] | None:
            # Every member is validated, including those the kind filter skips.
            workflow = _workflow(value)
            if selected_kind and workflow["kind"] != selected_kind:
                return None
            return workflow

        async with self._lock:
            data = await self._execute("workflows")
            return await threads.to_thread_until_done(
                _catalog_page,
                data,
                "workflows",
                member,
                selected_offset,
                selected_limit,
                name="caido-workflow-catalog",
            )

    async def workflow_run(
        self, workflow_id: str, input_text: str, request_id: str
    ) -> dict[str, Any]:
        selected_workflow = _request_identifier(workflow_id)
        selected_request = _optional_identifier(request_id)
        if selected_request:
            if input_text:
                raise CaidoToolError("caido_request_invalid")
        elif (
            not isinstance(input_text, str)
            or not input_text
            or _request_utf8_size(input_text) > MAX_RAW_REQUEST_BYTES
        ):
            raise CaidoToolError("caido_request_invalid")

        async with self._lock:
            if selected_request:
                detail_data = await self._execute("request_detail", {"id": selected_request})
                _exact_object(detail_data, {"request"})
                if detail_data["request"] is None:
                    return {
                        "kind": "active",
                        "workflow_id": selected_workflow,
                        "request_id": selected_request,
                        "status": "not_found",
                    }
                detail = _request_detail(detail_data["request"])
                if detail["id"] != selected_request:
                    raise CaidoToolError("caido_response_invalid")
                self._require_target(
                    _connection_host(detail["host"]),
                    _required_integer(detail["port"], minimum=1, maximum=65535),
                )
                data = await self._execute_mutation(
                    "run_active_workflow",
                    {"id": selected_workflow, "input": {"requestId": selected_request}},
                )
                result = _active_workflow_result(data, selected_workflow)
                if result["error_code"] is not None:
                    return {
                        "kind": "active",
                        "workflow_id": selected_workflow,
                        "request_id": selected_request,
                        "status": "rejected",
                        "error_code": result["error_code"],
                    }
                return _bounded_result(
                    {
                        "kind": "active",
                        "workflow_id": selected_workflow,
                        "request_id": selected_request,
                        "task_id": result["task_id"],
                        "status": "started",
                    }
                )

            encoded_input = input_text.encode()
            if len(encoded_input) > MAX_RAW_REQUEST_BYTES:
                raise CaidoToolError("caido_request_invalid")
            data = await self._execute_mutation(
                "run_convert_workflow",
                {"id": selected_workflow, "input": base64.b64encode(encoded_input).decode("ascii")},
            )
            result = _convert_workflow_result(data)
            if result["error_code"] is not None:
                return {
                    "kind": "convert",
                    "workflow_id": selected_workflow,
                    "status": "rejected",
                    "error_code": result["error_code"],
                }
            output, text_output = await threads.to_thread_until_done(
                _convert_output,
                result["output"],
                self._redaction,
                name="caido-convert-output",
            )
            if text_output is None:
                try:
                    artifact = await self._write_artifact(
                        CAIDO_OUTPUT_ARTIFACT_PREFIX,
                        output,
                        "application/octet-stream",
                    )
                except CaidoToolError as error:
                    raise CaidoToolError(error.code, retryable=False) from None
                selected = output[:MAX_BINARY_PREVIEW_BYTES]
                return _bounded_result(
                    {
                        "kind": "convert",
                        "workflow_id": selected_workflow,
                        "output_kind": "binary",
                        "output_b64": base64.b64encode(selected).decode("ascii"),
                        "output_size": len(output),
                        "output_truncated": len(selected) < len(output),
                        "output_artifact": artifact.model_dump(by_alias=True),
                    }
                )
            if len(text_output) <= MAX_PREVIEW_CHARACTERS:
                return _bounded_result(
                    {
                        "kind": "convert",
                        "workflow_id": selected_workflow,
                        "output_kind": "text",
                        "output": text_output,
                        "output_size": len(output),
                        "output_truncated": False,
                        "output_artifact": None,
                    }
                )
            try:
                artifact = await self._write_artifact(
                    CAIDO_OUTPUT_ARTIFACT_PREFIX,
                    output,
                    "text/plain",
                )
            except CaidoToolError as error:
                raise CaidoToolError(error.code, retryable=False) from None
            return _bounded_result(
                {
                    "kind": "convert",
                    "workflow_id": selected_workflow,
                    "output_kind": "text",
                    "output": text_output[:MAX_PREVIEW_CHARACTERS],
                    "output_size": len(output),
                    "output_truncated": True,
                    "output_artifact": artifact.model_dump(by_alias=True),
                }
            )

    async def workflow_findings(self, limit: int, offset: int) -> dict[str, Any]:
        selected_limit, selected_offset = _page(limit, offset)
        async with self._lock:
            data = await self._execute(
                "findings_by_offset",
                {
                    "limit": selected_limit,
                    "offset": selected_offset,
                    "order": {"by": "ID", "ordering": "DESC"},
                },
            )
            connection = _connection(data, "findingsByOffset", selected_limit)
            findings = [_finding(item) for item in connection["nodes"]]
            return _bounded_result(
                {
                    "count": connection["count"],
                    "offset": selected_offset,
                    "findings": findings,
                }
            )

    async def _remember_exchange(
        self,
        request_id: str,
        method: str,
        url: str,
        raw_request: bytes,
        raw_response: bytes,
        status: int | None,
        invocation_id: str | None,
    ) -> None:
        def encode() -> dict[str, Any]:
            return self._capture_exchange(
                request_id, method, url, raw_request, raw_response, status
            )

        capture = await threads.to_thread_until_done(encode, name="caido-exchange-capture")
        try:
            await self._captures.put(capture, invocation_id)
        except ValueError:
            raise CaidoToolError("caido_response_invalid") from None

    @staticmethod
    def _capture_exchange(
        request_id: str,
        method: str,
        url: str,
        raw_request: bytes,
        raw_response: bytes,
        status: int | None,
    ) -> dict[str, Any]:
        attempt: dict[str, Any] = {
            "request": {
                "method": method,
                "url": url,
                "message": {
                    "kind": "raw",
                    "data_base64": base64.b64encode(raw_request).decode("ascii"),
                },
            }
        }
        if raw_response and status is not None:
            attempt["response"] = {
                "status": status,
                "message": {
                    "kind": "raw",
                    "data_base64": base64.b64encode(raw_response).decode("ascii"),
                },
                "complete": True,
            }
        else:
            attempt["error"] = "response_unavailable"
        return {"source": "caido", "request_id": request_id, "attempts": [attempt]}

    async def _write_artifact(self, prefix: str, data: bytes, media_type: str) -> ArtifactRef:
        if len(data) > artifact_payload_max_bytes():
            raise CaidoToolError("caido_response_too_large")
        client = self._artifact_client
        if client is None:
            raise CaidoToolError("caido_request_failed")
        artifact_number = self._next_artifact
        self._next_artifact += 1
        try:
            written = await client.write_artifact(
                ArtifactRef(
                    namespace=self._namespace,
                    name=f"{prefix}{self._nonce}.{artifact_number:06d}",
                ),
                data=data,
                media_type=media_type,
                expected_revision=None,
            )
        except ArtifactClientError:
            # Only the Artifact client's own failures are classified; any
            # other exception is an implementation failure and keeps its type.
            raise CaidoToolError("caido_request_failed") from None
        return written.artifact.require_exact()

    def _next_request_tag(self) -> str:
        action = self._next_action
        self._next_action += 1
        return f"r{self._nonce}-c{action:06d}"

    async def close(self) -> None:
        async with self._lock:
            if self._closed:
                return
            self._handle = None
            self._artifact_client = None
            self._namespace = ""
            self._nonce = ""
            self._metric_secrets = ()
            self._redaction = _CaidoRedaction()
            self._sleep = _closed_sleep
            self._monotonic = _closed_monotonic
            self._closed = True
            self._captures.clear("caido")
            self._captures.bind_stored_reader(None)
            self._observation_sink = None
            self._sitemap_snapshot = None

    async def _execute(
        self, operation: str, variables: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        handle = self._handle
        if self._closed or handle is None:
            raise CaidoToolError("caido_request_failed")
        try:
            return await handle.execute(operation, variables)
        except CaidoClientError as error:
            # The adapter classifies transport, HTTP status, JSON, GraphQL and
            # bound failures. Any other exception is an implementation failure:
            # it keeps its type for the Worker's tool-error handling instead of
            # becoming a retryable transport failure.
            raise CaidoToolError(error.code, retryable=error.retryable) from None

    async def _execute_mutation(
        self, operation: str, variables: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        try:
            return await self._execute(operation, variables)
        except asyncio.CancelledError:
            raise
        except CaidoToolError as error:
            # A transport failure can happen after Caido committed the
            # mutation. Retrying the model-visible action would be unsafe.
            raise CaidoToolError(error.code, retryable=False) from None


class _CaidoTool(ArtifactObservingTool):
    name: str
    description: str

    def __init__(self, session: _CaidoSession, metrics: ToolMetrics) -> None:
        self._session = session
        self._metrics = metrics
        self.__name__ = self.name
        self.__doc__ = self.description

    def _observed_artifact_client(self) -> object:
        return self._session.artifact_client

    async def close(self) -> None:
        await self._session.close()

    def _provider_request_id(self, request_id: int | None, *, optional=False) -> str:
        if optional and request_id is None:
            return ""
        try:
            return self._session._captures.resolve(request_id, source="caido")[1]
        except ValueError:
            raise CaidoToolError("caido_request_invalid") from None

    def _localize_requests(self, result: dict[str, Any]) -> dict[str, Any]:
        # Translate only adapter-owned request fields, never arbitrary workflow
        # output or IDs of sessions, entries, findings and workflows.
        identity_rows = []
        if self.name == "caido_history":
            identity_rows = result["requests"]
        elif self.name == "caido_request_detail" and "id" in result:
            identity_rows = [result]
        for row in identity_rows:
            row["request_id"] = self._session._captures.local_id("caido", row.pop("id"))
        rows = []
        if self.name in {
            "caido_replay",
            "caido_request_detail",
            "caido_workflow_run",
            "caido_automate_run",
        }:
            if "request_id" in result and not identity_rows:
                rows = [result]
        elif self.name == "caido_automate_results":
            rows = result.get("results", [])
        elif self.name == "caido_workflow_findings":
            rows = result["findings"]
        for row in rows:
            if row.get("request_id") is not None:
                row["request_id"] = self._session._captures.local_id("caido", row["request_id"])
        return result

    async def _call(
        self,
        arguments: Mapping[str, Any],
        summary: Callable[[Any], Mapping[str, Any]],
        operation: Callable[[], Any],
    ) -> Any:
        # CaidoToolError carries a stable code. An unexpected exception
        # propagates unchanged to the Worker's tool-error handling, which
        # answers with a bounded non-retryable failure (OBS-R32).
        with RecordedToolCall(
            self._metrics,
            self.name,
            arguments,
            secrets=self._session.metric_secrets,
        ) as call:
            provider_result = await operation()
            try:
                result = self._localize_requests(provider_result)
            except ValueError:
                raise CaidoToolError("caido_request_invalid") from None
            result = self._session.redact_result(result)
            result = _bounded_result(result)
            call.succeed(summary(result))
            return result


class CaidoScopeTool(_CaidoTool):
    name = "caido_scope"
    description = """List or create Caido proxy scopes.

    Args:
        action: "list" to inspect scopes or "create" to create one; defaults to list.
        name: Non-empty scope name for create; leave empty for list.
        allowlist: Allowed host patterns for create, such as "*.example.com";
            omit for list.
        denylist: Excluded host patterns for create; omit for list.
        limit: Maximum scopes on a list page, 1 through 100; defaults to 100.
            Leave the default for create.
        offset: Zero-based position of the first listed scope; defaults to 0.
            Leave 0 for create.

    Returns:
        A page of existing scopes with total_scopes, offset and truncated; when
        truncated, list again with offset=next_offset. Or the creation status
        and created scope.
    """

    async def __call__(
        self,
        action: str = "list",
        name: str = "",
        allowlist: list[str] | None = None,
        denylist: list[str] | None = None,
        limit: int = MAX_PAGE_SIZE,
        offset: int = 0,
    ) -> dict[str, Any]:
        arguments = {
            "action": (
                action if isinstance(action, str) and action in {"list", "create"} else "invalid"
            ),
            "allowCount": len(allowlist) if isinstance(allowlist, list) else 0,
            "denyCount": len(denylist) if isinstance(denylist, list) else 0,
            "hasName": bool(name) if isinstance(name, str) else False,
            "limit": limit if type(limit) is int else -1,
            "offset": offset if type(offset) is int else -1,
        }

        async def operation() -> dict[str, Any]:
            if action == "list":
                if name or allowlist is not None or denylist is not None:
                    raise CaidoToolError("caido_request_invalid")
                return await self._session.scopes(limit, offset)
            if action == "create":
                if type(limit) is not int or limit != MAX_PAGE_SIZE:
                    raise CaidoToolError("caido_request_invalid")
                if type(offset) is not int or offset != 0:
                    raise CaidoToolError("caido_request_invalid")
                return await self._session.create_scope(
                    name,
                    [] if allowlist is None else allowlist,
                    [] if denylist is None else denylist,
                )
            else:
                raise CaidoToolError("caido_request_invalid")

        return await self._call(
            arguments,
            lambda result: {
                "status": result.get("status", "listed"),
                "count": len(result.get("scopes", [])),
            },
            operation,
        )


class CaidoHistoryTool(_CaidoTool):
    name = "caido_history"
    description = """Query a page of Caido proxy history, newest first.

    Args:
        filter: HTTPQL expression; empty matches all requests. Examples:
            req.host.cont:"example.com" or req.method.eq:"POST" AND resp.code.gte:400.
        limit: Maximum requests per page, from 1 to 100; defaults to 20.
        offset: Zero-based pagination offset; defaults to 0.

    Returns:
        Request summaries and pagination metadata. Use their IDs with
        caido_request_detail to inspect request and response content.
    """

    async def __call__(self, filter: str = "", limit: int = 20, offset: int = 0) -> dict[str, Any]:
        arguments = {
            "hasFilter": bool(filter) if isinstance(filter, str) else False,
            "limit": limit if type(limit) is int else -1,
            "offset": offset if type(offset) is int else -1,
        }
        return await self._call(
            arguments,
            lambda result: {"count": len(result["requests"])},
            lambda: self._session.history(filter, limit, offset),
        )


class CaidoRequestDetailTool(_CaidoTool):
    name = "caido_request_detail"
    description = """Read a captured Caido request and response.

    Call this after caido_history to inspect an exchange before replay or automate.

    Args:
        request_id: Local integer request_id from Caido history or another Caido result.

    Returns:
        Request/response metadata and bounded raw previews. Use finding with
        request_id to retain this exchange as durable evidence.
    """

    async def __call__(
        self, request_id: int, tool_context: ToolContext | None = None
    ) -> dict[str, Any]:
        arguments = {"hasRequestId": bool(request_id) if type(request_id) is int else False}
        return await self._call(
            arguments,
            lambda result: {
                "status": result.get("status", "found"),
                "hasResponse": result.get("response") is not None,
            },
            lambda: self._session.request_detail(
                self._provider_request_id(request_id),
                tool_context.invocation_id if tool_context else None,
            ),
        )


class CaidoReplayTool(_CaidoTool):
    name = "caido_replay"
    description = """Send an existing or raw request through Caido Replay without mutation retries.

    Choose either request_id or raw_request with connection details.

    Args:
        request_id: Local integer request_id to replay; omit for a raw request.
        raw_request: Full HTTP request text, including headers and blank line;
            leave empty when using request_id. Limited to 1 MiB.
        host: Target host for raw_request; leave empty when using request_id.
        port: Target port for raw_request, from 1 to 65535; defaults to 80.
        is_tls: Use TLS for raw_request; defaults to false.
        wait: Poll for a response before returning; defaults to true.
        timeout_seconds: Polling deadline from 1 to 60 seconds; defaults to 15.

    Returns:
        Replay status and session identifiers, with request details when available.
        Status is started when wait is false, or timeout when polling expires.
    """

    async def __call__(
        self,
        request_id: int | None = None,
        raw_request: str = "",
        host: str = "",
        port: int = 80,
        is_tls: bool = False,
        wait: bool = True,
        timeout_seconds: int | float = 15,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        arguments = {
            "source": "id" if type(request_id) is int and request_id else "raw",
            "rawBytes": len(raw_request.encode(errors="replace"))
            if isinstance(raw_request, str)
            else -1,
            "port": port if type(port) is int else -1,
            "isTLS": is_tls if type(is_tls) is bool else False,
            "wait": wait if type(wait) is bool else False,
        }
        return await self._call(
            arguments,
            lambda result: {"status": result["status"]},
            lambda: self._session.replay(
                request_id=self._provider_request_id(request_id, optional=True),
                raw_request=raw_request,
                host=host,
                port=port,
                is_tls=is_tls,
                wait=wait,
                timeout_seconds=timeout_seconds,
                invocation_id=tool_context.invocation_id if tool_context else None,
            ),
        )


class CaidoAutomateRunTool(_CaidoTool):
    name = "caido_automate_run"
    description = """Create and start a Caido Automate session without mutation retries.

    Inspect the raw request with caido_request_detail first. After starting, use
    caido_automate_results to inspect responses.

    Args:
        request_id: Local integer request_id to use as the template.
        targets: From 1 to 32 literal substrings marking injection points.
            Only the first occurrence of each is selected; spans must not overlap.
        payloads: From 1 to 1000 string values to inject.
        strategy: ALL, SEQUENTIAL, PARALLEL or MATRIX; defaults to ALL.
        workers: Concurrent workers, from 1 to 50; defaults to 5.
        delay_ms: Delay between requests, from 0 to 60000 milliseconds; defaults to 0.

    Returns:
        Start status, session_id, entry_id and task_id for subsequent result queries.
    """

    async def __call__(
        self,
        request_id: int,
        targets: list[str],
        payloads: list[str],
        strategy: str = "ALL",
        workers: int = 5,
        delay_ms: int = 0,
    ) -> dict[str, Any]:
        arguments = {
            "hasRequestId": bool(request_id) if type(request_id) is int else False,
            "targetCount": len(targets) if isinstance(targets, list) else 0,
            "payloadCount": len(payloads) if isinstance(payloads, list) else 0,
            "strategy": (
                strategy
                if isinstance(strategy, str) and strategy in _AUTOMATE_STRATEGIES
                else "invalid"
            ),
            "workers": workers if type(workers) is int else -1,
            "delayMs": delay_ms if type(delay_ms) is int else -1,
        }
        return await self._call(
            arguments,
            lambda result: {"status": result["status"]},
            lambda: self._session.automate_run(
                request_id=self._provider_request_id(request_id),
                targets=targets,
                payloads=payloads,
                strategy=strategy,
                workers=workers,
                delay_ms=delay_ms,
            ),
        )


class CaidoAutomateResultsTool(_CaidoTool):
    name = "caido_automate_results"
    description = """Read a page of results from a Caido Automate session.

    Compare status codes, response lengths and roundtrip times across payloads.

    Args:
        session_id: Session ID returned by caido_automate_run.
        entry_id: Entry ID of this session; empty selects its newest entry.
        limit: Maximum results per page, from 1 to 100; defaults to 50.
        offset: Zero-based pagination offset; defaults to 0.
        sort_by: RESP_STATUS_CODE, RESP_LENGTH, RESP_ROUNDTRIP_TIME, POSITION
            or PAYLOAD_0; defaults to RESP_STATUS_CODE.
        ascending: Sort in ascending order; defaults to true.

    Returns:
        Payload values and response metadata with status and pagination information.
    """

    async def __call__(
        self,
        session_id: str,
        entry_id: str = "",
        limit: int = 50,
        offset: int = 0,
        sort_by: str = "RESP_STATUS_CODE",
        ascending: bool = True,
    ) -> dict[str, Any]:
        arguments = {
            "hasSessionId": bool(session_id) if isinstance(session_id, str) else False,
            "hasEntryId": bool(entry_id) if isinstance(entry_id, str) else False,
            "limit": limit if type(limit) is int else -1,
            "offset": offset if type(offset) is int else -1,
            "sortBy": (
                sort_by
                if isinstance(sort_by, str) and sort_by in _AUTOMATE_SORT_FIELDS
                else "invalid"
            ),
            "ascending": ascending if type(ascending) is bool else False,
        }
        return await self._call(
            arguments,
            lambda result: {
                "status": result.get("status", "found"),
                "count": len(result.get("results", [])),
            },
            lambda: self._session.automate_results(
                session_id, entry_id, limit, offset, sort_by, ascending
            ),
        )


class CaidoSitemapTool(_CaidoTool):
    name = "caido_sitemap"
    description = """Browse Caido's passive sitemap of previously proxied traffic.

    Start at the root, then pass an entry ID to expand a subtree. The sitemap
    reflects captured traffic and does not discover URLs by crawling the target.

    Args:
        parent_id: Parent entry ID to expand; empty selects root entries.
        scope_id: Scope ID to filter by; empty includes all scopes.
        depth: DIRECT for immediate children or ALL for descendants; default DIRECT.
        cursor: Copy next_cursor to continue the same snapshot; leave empty to
            start or refresh. With a cursor, omit parent_id, scope_id and depth.
        limit: Maximum entries on this page, 1 through 100; defaults to 100.

    Returns:
        Entries, total_entries, offset and truncation metadata. If truncated,
        call again with next_cursor alone. Refreshing or changing the selection
        invalidates earlier cursors. Pages may be shorter to fit the byte bound.
    """

    async def __call__(
        self,
        parent_id: str = "",
        scope_id: str = "",
        depth: str = "DIRECT",
        cursor: str = "",
        limit: int = 100,
    ) -> dict[str, Any]:
        arguments = {
            "hasParentId": bool(parent_id) if isinstance(parent_id, str) else False,
            "hasScopeId": bool(scope_id) if isinstance(scope_id, str) else False,
            "depth": (depth if isinstance(depth, str) and depth in _SITEMAP_DEPTHS else "invalid"),
            "hasCursor": bool(cursor) if isinstance(cursor, str) else False,
            "limit": limit if type(limit) is int and 1 <= limit <= MAX_PAGE_SIZE else 0,
        }
        return await self._call(
            arguments,
            lambda result: {"count": len(result["entries"])},
            lambda: self._session.sitemap(parent_id, scope_id, depth, cursor, limit),
        )


class CaidoWorkflowListTool(_CaidoTool):
    name = "caido_workflow_list"
    description = """List installed Caido workflows and their IDs.

    Convert workflows transform text, active workflows process captured requests,
    and passive workflows run on traffic and report through caido_workflow_findings.

    Args:
        kind: "convert", "active" or "passive"; empty lists all kinds.
        limit: Maximum workflows on this page, 1 through 100; defaults to 100.
        offset: Zero-based position of the first listed workflow among those
            of the selected kind; defaults to 0.

    Returns:
        A page of workflows with IDs, names, kinds and enabled state, plus
        total_workflows, offset and truncated; when truncated, call again with
        the same kind and offset=next_offset.
    """

    async def __call__(
        self, kind: str = "", limit: int = MAX_PAGE_SIZE, offset: int = 0
    ) -> dict[str, Any]:
        selected = kind if isinstance(kind, str) and kind.lower() in _WORKFLOW_KINDS else ""
        arguments = {
            "kind": selected or ("all" if kind == "" else "invalid"),
            "limit": limit if type(limit) is int else -1,
            "offset": offset if type(offset) is int else -1,
        }
        return await self._call(
            arguments,
            lambda result: {"count": len(result["workflows"])},
            lambda: self._session.workflow_list(kind, limit, offset),
        )


class CaidoWorkflowRunTool(_CaidoTool):
    name = "caido_workflow_run"
    description = """Run a Caido convert or active workflow without mutation retries.

    Discover IDs with caido_workflow_list. Passive workflows cannot run on demand.

    Args:
        workflow_id: Exact installed workflow ID.
        input: Text for a convert workflow; leave empty for an active workflow.
        request_id: Local integer request_id for an active workflow; omit to select convert.

    Returns:
        Convert output with bounded preview and artifact reference when needed,
        or active task status and ID. Read findings with caido_workflow_findings.
    """

    async def __call__(
        self, workflow_id: str, input: str = "", request_id: int | None = None
    ) -> dict[str, Any]:
        arguments = {
            "mode": "active" if type(request_id) is int and request_id else "convert",
            "inputBytes": len(input.encode(errors="replace")) if isinstance(input, str) else -1,
            "hasWorkflowId": bool(workflow_id) if isinstance(workflow_id, str) else False,
        }
        return await self._call(
            arguments,
            lambda result: {
                "kind": result["kind"],
                "status": result.get("status", "completed"),
                "hasArtifact": result.get("output_artifact") is not None,
            },
            lambda: self._session.workflow_run(
                workflow_id, input, self._provider_request_id(request_id, optional=True)
            ),
        )


class CaidoWorkflowFindingsTool(_CaidoTool):
    name = "caido_workflow_findings"
    description = """Read findings reported in Caido, newest first.

    The reporter identifies the workflow or other source that raised each finding.

    Args:
        limit: Maximum findings per page, from 1 to 100; defaults to 20.
        offset: Zero-based pagination offset; defaults to 0.

    Returns:
        Finding records with associated requests, reporters and pagination metadata.
    """

    async def __call__(self, limit: int = 20, offset: int = 0) -> dict[str, Any]:
        arguments = {
            "limit": limit if type(limit) is int else -1,
            "offset": offset if type(offset) is int else -1,
        }
        return await self._call(
            arguments,
            lambda result: {"count": len(result["findings"])},
            lambda: self._session.workflow_findings(limit, offset),
        )


def _scope(value: object) -> dict[str, Any]:
    scope = _exact_object(value, {"id", "name", "allowlist", "denylist"})
    allowlist = _string_list(scope["allowlist"], maximum=MAX_SCOPE_TERMS, item_bytes=MAX_TERM_BYTES)
    denylist = _string_list(scope["denylist"], maximum=MAX_SCOPE_TERMS, item_bytes=MAX_TERM_BYTES)
    if len(allowlist) + len(denylist) > MAX_SCOPE_TERMS:
        raise CaidoToolError("caido_response_invalid")
    return {
        "id": _identifier(scope["id"]),
        "name": _text(scope["name"]),
        "allowlist": allowlist,
        "denylist": denylist,
    }


def _domain_error(value: object) -> str | None:
    """Return a user error's code, or its __typename for a type without a code.

    Every error selection includes __typename, so a user error type the
    operation has no fragment for is still a bounded rejection, not an empty
    object that fails as an invalid response.
    """

    if value is None:
        return None
    error = _object(value)
    _exact_object(error, {"__typename", "code"} if "code" in error else {"__typename"})
    selected_typename = _safe_enum(error["__typename"])
    if "code" not in error or error["code"] is None:
        return selected_typename
    return _safe_enum(error["code"])


def _replay_session(data: object) -> dict[str, Any]:
    selected = _exact_object(data, {"createReplaySession"})
    payload = _exact_object(selected["createReplaySession"], {"session"})
    if payload["session"] is None:
        raise CaidoToolError("caido_response_invalid")
    session = _exact_object(payload["session"], {"id", "name", "activeEntry"})
    _text(session["name"])
    entry_id = None
    if session["activeEntry"] is not None:
        entry = _exact_object(session["activeEntry"], {"id"})
        entry_id = _identifier(entry["id"])
    return {"id": _identifier(session["id"]), "entry_id": entry_id}


def _replay_start(data: object) -> dict[str, Any]:
    selected = _exact_object(data, {"startReplayTask"})
    payload = _exact_object(selected["startReplayTask"], {"error", "task"})
    error_code = _domain_error(payload["error"])
    if error_code is not None:
        return {"error_code": error_code, "task_id": None, "entry_id": None}
    if payload["task"] is None:
        raise CaidoToolError("caido_response_invalid")
    task = _exact_object(payload["task"], {"id", "replayEntry"})
    entry_id = None
    if task["replayEntry"] is not None:
        entry = _exact_object(task["replayEntry"], {"id"})
        entry_id = _identifier(entry["id"])
    return {
        "error_code": None,
        "task_id": _identifier(task["id"]),
        "entry_id": entry_id,
    }


def _replay_observation(data: object, expected_entry_id: str) -> dict[str, Any] | None:
    selected = _exact_object(data, {"replayEntry"})
    if selected["replayEntry"] is None:
        return None
    entry = _exact_object(selected["replayEntry"], {"id", "raw", "error", "request"})
    if _identifier(entry["id"]) != expected_entry_id:
        raise CaidoToolError("caido_response_invalid")
    raw_request = _blob(entry["raw"])
    if entry["error"] is not None:
        _text(entry["error"])
        return {"status": "failed"}
    if entry["request"] is None:
        return None
    request = _exact_object(
        entry["request"], {"id", "method", "host", "path", "query", "createdAt", "response"}
    )
    if request["response"] is None:
        return None
    response = _exact_object(request["response"], {"statusCode", "length", "roundtripTime", "raw"})
    return {
        "status": "completed",
        "request_id": _identifier(request["id"]),
        "method": _text(request["method"]),
        "host": _text(request["host"]),
        "path": _text(request["path"]),
        "query": _text(request["query"]),
        "status_code": _nullable_integer(response["statusCode"], minimum=100, maximum=999),
        "response_length": _nullable_integer(response["length"], minimum=0),
        "roundtrip_ms": _nullable_number(response["roundtripTime"], minimum=0),
        "_created_at": _timestamp(request["createdAt"]),
        "_raw_request": raw_request,
        "_raw_response": _blob(response["raw"]),
    }


def _automate_create(data: object) -> dict[str, Any]:
    selected = _exact_object(data, {"createAutomateSession"})
    payload = _exact_object(selected["createAutomateSession"], {"session"})
    if payload["session"] is None:
        raise CaidoToolError("caido_response_invalid")
    session = _exact_object(payload["session"], {"id", "name", "settings"})
    _text(session["name"])
    settings = _exact_object(session["settings"], {"strategy"})
    if _text(settings["strategy"]) not in _AUTOMATE_STRATEGIES:
        raise CaidoToolError("caido_response_invalid")
    return {"id": _identifier(session["id"])}


def _automate_update(
    data: object,
    expected_session_id: str,
    placeholders: list[dict[str, int]],
    strategy: str,
) -> dict[str, Any]:
    selected = _exact_object(data, {"updateAutomateSession"})
    payload = _exact_object(selected["updateAutomateSession"], {"error", "session"})
    error_code = _domain_error(payload["error"])
    if error_code is not None:
        return {"error_code": error_code}
    if payload["session"] is None:
        raise CaidoToolError("caido_response_invalid")
    session = _exact_object(payload["session"], {"id", "name", "settings"})
    if _identifier(session["id"]) != expected_session_id:
        raise CaidoToolError("caido_response_invalid")
    _text(session["name"])
    settings = _exact_object(session["settings"], {"placeholders", "strategy"})
    observed: list[dict[str, int]] = []
    for raw in _list(settings["placeholders"], maximum=MAX_AUTOMATE_TARGETS):
        item = _exact_object(raw, {"start", "end"})
        observed.append(
            {
                "start": _integer(item["start"], minimum=0),
                "end": _integer(item["end"], minimum=0),
            }
        )
    if observed != placeholders or settings["strategy"] != strategy:
        raise CaidoToolError("caido_response_invalid")
    return {"error_code": None}


def _automate_start(data: object) -> dict[str, Any]:
    selected = _exact_object(data, {"startAutomateTask"})
    payload = _exact_object(selected["startAutomateTask"], {"automateTask"})
    if payload["automateTask"] is None:
        raise CaidoToolError("caido_response_invalid")
    task = _exact_object(payload["automateTask"], {"id", "paused", "entry"})
    _boolean(task["paused"])
    if task["entry"] is None:
        raise CaidoToolError("caido_response_invalid")
    entry = _exact_object(task["entry"], {"id", "name"})
    return {
        "task_id": _identifier(task["id"]),
        "entry_id": _identifier(entry["id"]),
        "entry_name": _text(entry["name"]),
    }


def _convert_workflow_result(data: object) -> dict[str, Any]:
    selected = _exact_object(data, {"runConvertWorkflow"})
    payload = _exact_object(selected["runConvertWorkflow"], {"output", "error"})
    error_code = _domain_error(payload["error"])
    if payload["output"] is not None and not isinstance(payload["output"], str):
        raise CaidoToolError("caido_response_invalid")
    if error_code is None and payload["output"] is None:
        raise CaidoToolError("caido_response_invalid")
    return {"output": payload["output"], "error_code": error_code}


def _active_workflow_result(data: object, expected_workflow_id: str) -> dict[str, Any]:
    selected = _exact_object(data, {"runActiveWorkflow"})
    payload = _exact_object(selected["runActiveWorkflow"], {"task", "error"})
    error_code = _domain_error(payload["error"])
    if error_code is not None:
        return {"task_id": None, "error_code": error_code}
    if payload["task"] is None:
        raise CaidoToolError("caido_response_invalid")
    task = _exact_object(payload["task"], {"id", "createdAt", "workflow"})
    _timestamp(task["createdAt"])
    workflow = _exact_object(task["workflow"], {"id", "name"})
    if _identifier(workflow["id"]) != expected_workflow_id:
        raise CaidoToolError("caido_response_invalid")
    _text(workflow["name"])
    return {"task_id": _identifier(task["id"]), "error_code": None}


def _inject_request_tag(raw: bytes, tag: str) -> tuple[bytes, tuple[int, int]]:
    if not raw or len(raw) > MAX_RAW_REQUEST_BYTES:
        raise CaidoToolError("caido_request_invalid")
    # The head ends at whichever terminator comes first; the body may contain
    # either sequence.
    terminators = [
        (index, separator)
        for separator in (b"\r\n", b"\n")
        if (index := raw.find(separator + separator)) >= 0
    ]
    if not terminators:
        raise CaidoToolError("caido_request_invalid")
    index, separator = min(terminators)
    head, body = raw[:index], raw[index + 2 * len(separator) :]
    lines = head.split(separator)
    forbidden_line_byte = b"\n" if separator == b"\r\n" else b"\r"
    if (
        not lines[0]
        or b"\x00" in head
        or any(forbidden_line_byte in line for line in lines)
        or any(not line or b":" not in line for line in lines[1:])
    ):
        raise CaidoToolError("caido_request_invalid")
    tag_line = REQUEST_TAG_HEADER + b": " + tag.encode("ascii")
    selected: list[bytes] = [lines[0], tag_line]
    for line in lines[1:]:
        name, _value = line.split(b":", 1)
        if name.lower() == REQUEST_TAG_HEADER.lower():
            continue
        selected.append(line)
    result = separator.join(selected) + separator + separator + body
    if len(result) > MAX_RAW_REQUEST_BYTES:
        raise CaidoToolError("caido_request_invalid")
    tag_start = len(lines[0]) + len(separator)
    return result, (tag_start, tag_start + len(tag_line))


def _placeholder_offsets(
    raw: bytes,
    targets: Sequence[str],
    *,
    excluded: Sequence[tuple[int, int]] = (),
) -> list[dict[str, int]]:
    result: list[dict[str, int]] = []
    for target in targets:
        encoded = target.encode()
        start = raw.find(encoded)
        while start >= 0:
            end = start + len(encoded)
            if not any(
                start < excluded_end and excluded_start < end
                for excluded_start, excluded_end in excluded
            ):
                break
            start = raw.find(encoded, start + 1)
        if start < 0:
            raise CaidoToolError("caido_request_invalid")
        result.append({"start": start, "end": start + len(encoded)})
    ordered = sorted((item["start"], item["end"]) for item in result)
    if any(current[0] < previous[1] for previous, current in pairwise(ordered)):
        raise CaidoToolError("caido_request_invalid")
    return result


def _request_summary(value: object) -> dict[str, Any]:
    node = _exact_object(
        value,
        {
            "id",
            "method",
            "host",
            "path",
            "port",
            "query",
            "isTls",
            "source",
            "createdAt",
            "response",
        },
    )
    response = _request_response_summary(node["response"])
    return {
        "id": _identifier(node["id"]),
        "method": _text(node["method"]),
        "host": _text(node["host"]),
        "path": _text(node["path"]),
        "port": _nullable_integer(node["port"], minimum=1, maximum=65535),
        "query": _text(node["query"]),
        "is_tls": _boolean(node["isTls"]),
        "source": _text(node["source"]),
        "created_at": _timestamp(node["createdAt"]),
        "status_code": None if response is None else response["status_code"],
        "response_length": None if response is None else response["length"],
        "roundtrip_ms": None if response is None else response["roundtrip_ms"],
    }


def _request_response_summary(value: object) -> dict[str, Any] | None:
    if value is None:
        return None
    response = _exact_object(value, {"statusCode", "length", "roundtripTime"})
    return {
        "status_code": _nullable_integer(response["statusCode"], minimum=100, maximum=999),
        "length": _nullable_integer(response["length"], minimum=0),
        "roundtrip_ms": _nullable_number(response["roundtripTime"], minimum=0),
    }


def _captured_url(host: str, port: int | None, is_tls: bool, path: str, query: str) -> str:
    selected_host = f"[{host}]" if ":" in host and not host.startswith("[") else host
    default_port = 443 if is_tls else 80
    authority = selected_host if port in {None, default_port} else f"{selected_host}:{port}"
    return urlunsplit(
        ("https" if is_tls else "http", authority, path or "/", query.lstrip("?"), "")
    )


def _request_observation(request: Mapping[str, Any], status: int | None) -> dict[str, Any]:
    """Select provider facts for local normalization before output redaction."""
    try:
        # Caido supplies a connection host separately. Do not reinterpret an
        # invalid host containing '@' as URL userinfo and invent another origin.
        host = _connection_host(request["host"])
        url = _captured_url(
            host, request["port"], request["is_tls"], request["path"], request["query"]
        )
    except CaidoToolError:
        url = ""
    return {
        "url": url,
        "method": request["method"],
        "outcome": "attempt" if status is None else "response",
        "status": 0 if status is None else status,
        "at": request["created_at"],
    }


def _request_detail(value: object) -> dict[str, Any]:
    request = _exact_object(
        value,
        {
            "id",
            "method",
            "host",
            "path",
            "port",
            "query",
            "isTls",
            "raw",
            "createdAt",
            "source",
            "response",
        },
    )
    response: dict[str, Any] | None = None
    if request["response"] is not None:
        raw_response = _exact_object(
            request["response"],
            {"id", "statusCode", "length", "roundtripTime", "raw"},
        )
        response = {
            "id": _nullable_identifier(raw_response["id"]),
            "status_code": _nullable_integer(raw_response["statusCode"], minimum=100, maximum=999),
            "length": _nullable_integer(raw_response["length"], minimum=0),
            "roundtrip_ms": _nullable_number(raw_response["roundtripTime"], minimum=0),
            "_raw": raw_response["raw"],
        }
    return {
        "id": _identifier(request["id"]),
        "method": _text(request["method"]),
        "host": _text(request["host"]),
        "path": _text(request["path"]),
        "port": _nullable_integer(request["port"], minimum=1, maximum=65535),
        "query": _text(request["query"]),
        "is_tls": _boolean(request["isTls"]),
        "created_at": _timestamp(request["createdAt"]),
        "source": _text(request["source"]),
        "response": response,
        "_raw": request["raw"],
    }


# The payload helpers below are pure and run in a joined worker thread
# (threads.to_thread_until_done) while the caller holds the session lock. The
# adapter's complete-response bound (LIM-HTP-19) bounds the decoded Blobs.


def _request_detail_exchange(
    value: object, redaction: _CaidoRedaction
) -> tuple[dict[str, Any], bytes, bytes]:
    """Validate request detail, scrub both raw messages and add their previews."""

    request = _request_detail(value)
    raw_request = redaction.message(_blob(request.pop("_raw")))
    response = request["response"]
    raw_response = b""
    if response is not None:
        raw_response = redaction.message(_blob(response.pop("_raw")))
        response["raw"] = _raw_preview(raw_response)
    request["raw"] = _raw_preview(raw_request)
    return request, raw_request, raw_response


def _stored_request(value: object, expected_id: str) -> tuple[dict[str, Any], bytes]:
    """Validate a stored request used as a mutation source and decode its raw bytes."""

    detail = _request_detail(value)
    if detail["id"] != expected_id:
        raise CaidoToolError("caido_response_invalid")
    raw = _blob(detail["_raw"])
    if not raw or len(raw) > MAX_RAW_REQUEST_BYTES:
        raise CaidoToolError("caido_request_invalid")
    return detail, raw


def _tagged_request_blob(
    raw: bytes, tag: str, targets: Sequence[str]
) -> tuple[str, list[dict[str, int]]]:
    """Return the tagged request as a Blob and placeholder offsets in its exact bytes."""

    tagged, tag_span = _inject_request_tag(raw, tag)
    placeholders = _placeholder_offsets(tagged, targets, excluded=(tag_span,))
    return base64.b64encode(tagged).decode("ascii"), placeholders


def _replay_exchange(
    data: object, expected_entry_id: str, redaction: _CaidoRedaction
) -> dict[str, Any] | None:
    """Validate one Replay poll and scrub a completed exchange with its previews."""

    observation = _replay_observation(data, expected_entry_id)
    if observation is None or observation["status"] != "completed":
        return observation
    raw_request = redaction.message(observation["_raw_request"])
    raw_response = redaction.message(observation["_raw_response"])
    observation["_raw_request"] = raw_request
    observation["_raw_response"] = raw_response
    observation["raw"] = _raw_preview(raw_request)
    observation["response_raw"] = _raw_preview(raw_response)
    return observation


def _convert_output(value: object, redaction: _CaidoRedaction) -> tuple[bytes, str | None]:
    """Decode and scrub convert output; the text is None when it is not UTF-8."""

    output = redaction.message(_blob(value))
    try:
        return output, output.decode()
    except UnicodeDecodeError:
        return output, None


def _automate_session_entry(value: object, session_id: str, entry_id: str) -> str | None:
    """Validate a complete Automate session and select one of its entries.

    The provider lists every entry of the session without pagination, bounded
    only by LIM-HTP-19 and LIM-HTP-34. entry_id selects that entry; an empty
    one selects the last listed, newest entry. None means no such entry.
    """

    session = _exact_object(value, {"id", "name", "entries", "settings"})
    if _identifier(session["id"]) != session_id:
        raise CaidoToolError("caido_response_invalid")
    _text(session["name"])
    selected: str | None = None
    for raw in _list(session["entries"], maximum=MAX_CAIDO_RESPONSE_ITEMS):
        entry = _exact_object(raw, {"id", "name", "createdAt"})
        identifier = _identifier(entry["id"])
        _text(entry["name"])
        _timestamp(entry["createdAt"])
        if not entry_id or identifier == entry_id:
            selected = identifier
    settings = _exact_object(session["settings"], {"strategy", "placeholders"})
    _text(settings["strategy"])
    for raw in _list(settings["placeholders"], maximum=32):
        placeholder = _exact_object(raw, {"start", "end"})
        start = _integer(placeholder["start"], minimum=0)
        end = _integer(placeholder["end"], minimum=0)
        if end < start:
            raise CaidoToolError("caido_response_invalid")
    return selected


def _automate_entry(value: object, entry_id: str, limit: int) -> dict[str, Any]:
    entry = _exact_object(value, {"id", "name", "requestsByOffset"})
    if _identifier(entry["id"]) != entry_id:
        raise CaidoToolError("caido_response_invalid")
    _text(entry["name"])
    connection = _raw_connection(entry["requestsByOffset"], limit)
    results: list[dict[str, Any]] = []
    for raw in connection["nodes"]:
        node = _exact_object(raw, {"sequenceId", "error", "payloads", "request"})
        error = node["error"]
        if error is not None and not isinstance(error, (str, bool)):
            raise CaidoToolError("caido_response_invalid")
        payloads: list[str] = []
        for raw_payload in _list(node["payloads"], maximum=MAX_PAYLOADS_PER_RESULT):
            payload = _exact_object(raw_payload, {"position", "raw"})
            _integer(payload["position"], minimum=0)
            decoded = _blob(payload["raw"])
            try:
                text = decoded.decode()
            except UnicodeDecodeError:
                raise CaidoToolError("caido_response_invalid") from None
            if len(text.encode()) > MAX_SHORT_TEXT_BYTES:
                raise CaidoToolError("caido_response_invalid")
            payloads.append(text)
        request: dict[str, Any] = {}
        if node["request"] is not None:
            raw_request = _exact_object(
                node["request"], {"id", "method", "host", "path", "query", "response"}
            )
            response = _request_response_summary(raw_request["response"])
            request = {
                "request_id": _identifier(raw_request["id"]),
                "method": _text(raw_request["method"]),
                "host": _text(raw_request["host"]),
                "path": _text(raw_request["path"]),
                "query": _text(raw_request["query"]),
                "status_code": None if response is None else response["status_code"],
                "response_length": None if response is None else response["length"],
                "roundtrip_ms": None if response is None else response["roundtrip_ms"],
            }
        results.append(
            {
                "sequence_id": _nullable_integer(node["sequenceId"], minimum=0),
                "payloads": payloads,
                "failed": error is not None and error is not False,
                **request,
            }
        )
    return {"count": connection["count"], "results": results}


def _sitemap_entry(value: object, *, include_parent: bool) -> dict[str, Any]:
    expected = {"id", "label", "kind", "hasDescendants", "metadata"}
    if include_parent:
        expected.add("parentId")
    node = _exact_object(value, expected)
    metadata = node["metadata"]
    if metadata is not None:
        selected = _object(metadata)
        if selected:
            _exact_object(selected, {"isTls", "port"})
            _boolean(selected["isTls"])
            _nullable_integer(selected["port"], minimum=1, maximum=65535)
    result = {
        "id": _identifier(node["id"]),
        "label": _text(node["label"]),
        "kind": _text(node["kind"]),
        "has_children": _boolean(node["hasDescendants"]),
    }
    if include_parent:
        result["parent_id"] = _nullable_identifier(node["parentId"])
    return result


def _sitemap_snapshot(value: object, *, include_parent: bool) -> _SitemapSnapshot:
    # The adapter's existing structural-value bound dominates the number of
    # nodes. Validate the complete provider selection, even beyond page one.
    encoded = _EncodedRows.build(
        _sitemap_entry(node, include_parent=include_parent)
        for node in _list(value, maximum=MAX_CAIDO_RESPONSE_ITEMS)
    )
    return _SitemapSnapshot(secrets.token_urlsafe(24), encoded.rows, encoded.offsets)


def _catalog_page(
    data: object,
    field: str,
    member: Callable[[object], dict[str, Any] | None],
    offset: int,
    limit: int,
) -> dict[str, Any]:
    """Validate a complete flat Caido catalog and return one bounded page of it.

    The provider returns scopes and workflows without pagination, so every
    call reads and strictly validates the whole selection under LIM-HTP-19
    and LIM-HTP-34 (HTP-R147); member returns None for a valid member that a
    filter leaves out. Offsets index the selected members of this read.
    """

    _exact_object(data, {field})
    encoded = _EncodedRows.build(
        selected
        for selected in map(member, _list(data[field], maximum=MAX_CAIDO_RESPONSE_ITEMS))
        if selected is not None
    )
    total = len(encoded.offsets) - 1
    if offset >= total:
        # A catalog that shrank between pages, or an offset past its end.
        return _bounded_result(
            {field: [], f"total_{field}": total, "offset": offset, "truncated": False}
        )

    def envelope(end: int) -> dict[str, Any]:
        value: dict[str, Any] = {
            f"total_{field}": total,
            "offset": offset,
            "truncated": end < total,
        }
        if end < total:
            value["next_offset"] = end
        return value

    return _encoded_page(encoded.rows, encoded.offsets, offset, limit, field, envelope)


def _workflow(value: object) -> dict[str, Any]:
    item = _exact_object(value, {"id", "name", "kind", "enabled", "global"})
    kind = _text(item["kind"]).lower()
    if kind not in _WORKFLOW_KINDS:
        raise CaidoToolError("caido_response_invalid")
    return {
        "id": _identifier(item["id"]),
        "name": _text(item["name"]),
        "kind": kind,
        "enabled": _boolean(item["enabled"]),
        "global": _boolean(item["global"]),
    }


def _finding(value: object) -> dict[str, Any]:
    item = _exact_object(
        value,
        {"id", "title", "description", "host", "path", "reporter", "createdAt", "request"},
    )
    request_id = None
    if item["request"] is not None:
        request = _exact_object(item["request"], {"id", "method", "host", "path"})
        request_id = _identifier(request["id"])
        _text(request["method"])
        _text(request["host"])
        _text(request["path"])
    return {
        "id": _identifier(item["id"]),
        "title": _text(item["title"]),
        "description": _text(item["description"]),
        "reporter": _text(item["reporter"]),
        "host": _text(item["host"]),
        "path": _text(item["path"]),
        "created_at": _timestamp(item["createdAt"]),
        "request_id": request_id,
    }


def _connection(data: object, field: str, limit: int) -> dict[str, Any]:
    selected = _exact_object(data, {field})
    return _raw_connection(selected[field], limit)


def _raw_connection(value: object, limit: int) -> dict[str, Any]:
    connection = _exact_object(value, {"count", "nodes"})
    count_object = _exact_object(connection["count"], {"value"})
    count = _integer(count_object["value"], minimum=0)
    nodes = _list(connection["nodes"], maximum=limit)
    if count < len(nodes):
        raise CaidoToolError("caido_response_invalid")
    return {"count": count, "nodes": nodes}


def _raw_preview(value: bytes) -> dict[str, Any] | None:
    if not value:
        return None
    try:
        text = value.decode()
    except UnicodeDecodeError:
        selected = value[:MAX_BINARY_PREVIEW_BYTES]
        return {
            "kind": "binary",
            "size": len(value),
            "data_b64": base64.b64encode(selected).decode("ascii"),
            "truncated": len(selected) < len(value),
        }
    selected_text = text[:MAX_PREVIEW_CHARACTERS]
    return {
        "kind": "text",
        "size": len(value),
        "data": selected_text,
        "truncated": len(selected_text) < len(text),
    }


def _blob(value: object) -> bytes:
    if value is None or value == "":
        return b""
    if not isinstance(value, str) or len(value) > ((artifact_payload_max_bytes() + 2) // 3) * 4:
        raise CaidoToolError("caido_response_invalid")
    try:
        decoded = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError):
        raise CaidoToolError("caido_response_invalid") from None
    if (
        len(decoded) > artifact_payload_max_bytes()
        or base64.b64encode(decoded).decode("ascii") != value
    ):
        raise CaidoToolError("caido_response_invalid")
    return decoded


def _page(limit: object, offset: object) -> tuple[int, int]:
    selected_limit = _integer(limit, minimum=1, maximum=MAX_PAGE_SIZE, request=True)
    selected_offset = _integer(offset, minimum=0, maximum=MAX_OFFSET, request=True)
    return selected_limit, selected_offset


def _request_text(value: object, *, maximum: int) -> str:
    if (
        not isinstance(value, str)
        or not value
        or _request_utf8_size(value) > maximum
        or any(ord(character) < 32 for character in value)
    ):
        raise CaidoToolError("caido_request_invalid")
    return value


def _request_string_list(
    value: object,
    *,
    maximum: int,
    item_bytes: int,
    allow_empty: bool = False,
    allow_controls: bool = False,
) -> list[str]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise CaidoToolError("caido_request_invalid")
    result = list(value)
    if len(result) > maximum:
        raise CaidoToolError("caido_request_invalid")
    selected: list[str] = []
    for item in result:
        if (
            not isinstance(item, str)
            or (not allow_empty and not item)
            or _request_utf8_size(item) > item_bytes
            or (not allow_controls and any(ord(character) < 32 for character in item))
        ):
            raise CaidoToolError("caido_request_invalid")
        selected.append(item)
    return selected


def _request_utf8_size(value: str) -> int:
    try:
        return len(value.encode("utf-8"))
    except UnicodeError:
        raise CaidoToolError("caido_request_invalid") from None


def _request_number(value: object, *, minimum: float, maximum: float) -> float:
    if type(value) not in {int, float}:
        raise CaidoToolError("caido_request_invalid")
    try:
        selected = float(value)
    except (OverflowError, ValueError):
        raise CaidoToolError("caido_request_invalid") from None
    if not math.isfinite(selected) or selected < minimum or selected > maximum:
        raise CaidoToolError("caido_request_invalid")
    return selected


def _connection_host(value: object) -> str:
    selected = _request_text(value, maximum=MAX_SHORT_TEXT_BYTES)
    # A connection host may be an IPv6 literal in brackets; the address inside
    # follows the shared host rule like every other host.
    bracketed = selected.startswith("[") and selected.endswith("]")
    host = selected[1:-1] if bracketed else selected
    try:
        validate_host_syntax(host)
        if bracketed:
            ipaddress.IPv6Address(host)
    except ValueError:
        raise CaidoToolError("caido_request_invalid") from None
    return selected


def _safe_enum(value: object) -> str:
    if (
        not isinstance(value, str)
        or not value
        or len(value) > 128
        or not all(
            character.isascii() and (character.isalnum() or character == "_") for character in value
        )
    ):
        raise CaidoToolError("caido_response_invalid")
    return value


def _filter(value: object) -> str:
    if not isinstance(value, str) or _request_utf8_size(value) > MAX_SHORT_TEXT_BYTES:
        raise CaidoToolError("caido_request_invalid")
    if any(ord(character) < 32 for character in value):
        raise CaidoToolError("caido_request_invalid")
    return value


def _request_identifier(value: object) -> str:
    try:
        return _identifier(value)
    except (CaidoToolError, UnicodeError):
        raise CaidoToolError("caido_request_invalid") from None


def _identifier(value: object) -> str:
    if (
        not isinstance(value, str)
        or not value
        or len(value.encode()) > MAX_ID_BYTES
        or any(ord(character) < 32 for character in value)
    ):
        raise CaidoToolError("caido_response_invalid")
    return value


def _optional_identifier(value: object) -> str:
    if value == "":
        return ""
    return _request_identifier(value)


def _nullable_identifier(value: object) -> str | None:
    return None if value is None else _identifier(value)


def _text(value: object) -> str:
    if not isinstance(value, str) or len(value.encode()) > MAX_SHORT_TEXT_BYTES:
        raise CaidoToolError("caido_response_invalid")
    return value


def _timestamp(value: object) -> str:
    # Caido's Timestamp scalar is milliseconds since the Unix epoch.
    # Retain supported textual responses while normalizing actual numeric scalars.
    if isinstance(value, str):
        return _text(value)
    if type(value) is not int or value < 0:
        raise CaidoToolError("caido_response_invalid")
    try:
        instant = datetime(1970, 1, 1, tzinfo=UTC) + timedelta(milliseconds=value)
    except OverflowError:
        raise CaidoToolError("caido_response_invalid") from None
    return instant.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _string_list(value: object, *, maximum: int, item_bytes: int) -> list[str]:
    result = _list(value, maximum=maximum)
    if any(not isinstance(item, str) or len(item.encode()) > item_bytes for item in result):
        raise CaidoToolError("caido_response_invalid")
    return list(result)


def _object(value: object) -> dict[str, Any]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise CaidoToolError("caido_response_invalid")
    return value


def _exact_object(value: object, keys: set[str]) -> dict[str, Any]:
    result = _object(value)
    if set(result) != keys:
        raise CaidoToolError("caido_response_invalid")
    return result


def _list(value: object, *, maximum: int) -> list[Any]:
    if not isinstance(value, list) or len(value) > maximum:
        raise CaidoToolError("caido_response_invalid")
    return value


def _boolean(value: object) -> bool:
    if type(value) is not bool:
        raise CaidoToolError("caido_response_invalid")
    return value


def _integer(
    value: object,
    *,
    minimum: int,
    maximum: int | None = None,
    request: bool = False,
) -> int:
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        raise CaidoToolError("caido_request_invalid" if request else "caido_response_invalid")
    return value


def _nullable_integer(value: object, *, minimum: int, maximum: int | None = None) -> int | None:
    return None if value is None else _integer(value, minimum=minimum, maximum=maximum)


def _required_integer(value: object, *, minimum: int, maximum: int | None = None) -> int:
    if value is None:
        raise CaidoToolError("caido_response_invalid")
    return _integer(value, minimum=minimum, maximum=maximum)


def _nullable_number(value: object, *, minimum: float) -> int | float | None:
    if value is None:
        return None
    if type(value) not in {int, float} or not math.isfinite(value) or value < minimum:
        raise CaidoToolError("caido_response_invalid")
    return value


def _tool_result_json(value: Any) -> bytes:
    try:
        return json.dumps(
            value, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode()
    except (TypeError, ValueError, UnicodeError):
        raise CaidoToolError("caido_response_invalid") from None


def _bounded_result(value: dict[str, Any]) -> dict[str, Any]:
    if len(_tool_result_json(value)) > MAX_TOOL_RESULT_BYTES:
        raise CaidoToolError("caido_response_too_large")
    return value


async def _closed_sleep(_seconds: float) -> None:
    raise CaidoToolError("caido_request_failed")


def _closed_monotonic() -> float:
    raise CaidoToolError("caido_request_failed")


class _UnavailableArtifactTransport:
    async def request(self, *_args: Any, **_kwargs: Any) -> Any:
        raise ArtifactTransportError("Artifact transport is not configured")


def _unconfigured_client(allocation_id: str, runtime_settings: RuntimeSettings) -> ArtifactClient:
    del runtime_settings
    return ArtifactClient(allocation_id, _UnavailableArtifactTransport())
