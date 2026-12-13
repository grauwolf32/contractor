"""Allocation-local OpenAI-compatible LLM Gateway client construction."""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from asyncio import sleep
from dataclasses import dataclass, field
from email.utils import mktime_tz, parsedate_tz
from math import isfinite
from random import random
from time import time
from typing import TYPE_CHECKING, Any

import httpx

from contractor_runtime.adapters.http_proxy import ProxyHTTPClient
from contractor_runtime.contracts.settings import (
    GatewayFailureSignatures,
    default_gateway_failure_signatures,
)
from contractor_runtime.core.async_tasks import join_owned_task
from contractor_runtime.core.diagnostics import bind_correlation, correlation_fields, event, phase
from contractor_runtime.http_body import BOUNDED_ACCEPT_ENCODING, BodyTooLarge, read_limited_body
from contractor_runtime.llm.cost import CostObserver, ProviderCost, decode_provider_response
from contractor_runtime.llm.errors import GatewayFailure, classify_response
from contractor_runtime.llm.recovery import (
    TERMINAL_RECOVERY_ACTIONS,
    GatewayRecoveryClient,
    RecoveryStoppedError,
)
from contractor_runtime.llm.request import encode_request
from contractor_runtime.strict_json import strict_json_loads
from contractor_runtime.threads import consume_task_exception, to_thread_until_done

if TYPE_CHECKING:
    from contractor_runtime.factories import WorkerBuildContext

GATEWAY_MAX_RETRIES = 3
GATEWAY_RETRY_GRACE_SECONDS = 60.0
MAX_GATEWAY_RESPONSE_BYTES = 4 * 1024 * 1024  # LIM-WRK-37
# Bound on the best-effort probe release sent when a granted model call is
# abandoned; the Server's own probe timeout covers a release that is lost.
RECOVERY_RELEASE_TIMEOUT_SECONDS = 5.0
_MAX_RETRY_AFTER_SECONDS = 120.0
_STATUS_ERROR_TYPES = {
    400: "BadRequestError",
    401: "AuthenticationError",
    403: "PermissionDeniedError",
    404: "NotFoundError",
    409: "ConflictError",
    422: "UnprocessableEntityError",
    429: "RateLimitError",
}


class GatewayClientClosedError(RuntimeError):
    """Raised without connection details when an allocation client is closed."""


class GatewayRequestError(RuntimeError):
    """Retain only the classified failure, never provider headers or bodies."""

    def __init__(
        self,
        provider_error_type: str,
        *,
        retryable: bool,
        failure: GatewayFailure | None = None,
        retry_after_seconds: float = 0,
        response_received: bool = False,
    ) -> None:
        self.provider_error_type = provider_error_type
        self.retryable = retryable
        self.response_received = response_received
        self.transport_retry_allowed = True
        # The Gateway received the request but did not answer in time; see
        # _abandoned_request_error.
        self.abandoned = False
        self.failure = failure
        self.retry_after_seconds = retry_after_seconds
        super().__init__(f"LLM gateway request failed ({provider_error_type})")


@dataclass(frozen=True, slots=True, repr=False)
class _EncodedRequest:
    model: str
    content: bytes


@dataclass(slots=True)
class GatewayClientHandle:
    """Send non-streaming Chat Completions over one allocation's HTTP route."""

    _client: httpx.AsyncClient | None
    _completion_url: httpx.URL | None
    _api_key: str
    _owns_http_client: bool
    request_timeout_seconds: float
    operation_timeout_seconds: float
    max_retries: int = GATEWAY_MAX_RETRIES
    recovery: GatewayRecoveryClient | None = None
    cost_observer: CostObserver | None = None
    failure_signatures: GatewayFailureSignatures = field(
        default_factory=default_gateway_failure_signatures
    )

    @property
    def closed(self) -> bool:
        return self._client is None

    def __repr__(self) -> str:
        return (
            "GatewayClientHandle("
            f"closed={self.closed!r}, owns_http_client={self._owns_http_client!r}, "
            f"operation_timeout_seconds={self.operation_timeout_seconds!r})"
        )

    async def complete(self, payload: dict[str, Any]) -> Any:
        """Return one response after a bounded series of physical attempts."""

        with bind_correlation(callId=correlation_fields().get("callId") or uuid.uuid4().hex):
            if self.closed:
                raise GatewayClientClosedError("LLM Gateway client is closed")
            # Validate before acquiring a recovery probe. Rebuild only the
            # attempt-specific HTTP metadata after a transport failure.
            model = payload["model"] if self.recovery is not None else str(payload.get("model", ""))
            encoded = _EncodedRequest(
                model,
                await to_thread_until_done(
                    encode_request, payload, name="gateway-request-encoding"
                ),
            )
            if self.recovery is not None:
                return await self._complete_with_recovery(encoded)
            return await self._complete_transport(
                encoded, self.max_retries, self.request_timeout_seconds
            )

    async def _complete_transport(self, payload, max_retries, request_timeout_seconds):
        for attempt in range(max_retries + 1):
            client = self._client
            url = self._completion_url
            if client is None or url is None:
                raise GatewayClientClosedError("LLM Gateway client is closed")
            credential = self._api_key
            request = client.build_request(
                "POST",
                url,
                content=payload.content,
                headers={
                    "content-type": "application/json",
                    "authorization": f"Bearer {credential}",
                    "accept": "application/json",
                    "x-stainless-retry-count": str(attempt),
                    "x-stainless-read-timeout": str(request_timeout_seconds),
                },
                timeout=request_timeout_seconds,
            )
            response: httpx.Response | None = None
            error: GatewayRequestError | None = None
            should_retry = True
            retry_after: float | None = None
            body = b""
            try:
                with phase(
                    "transport_headers",
                    attempt=attempt + 1,
                    requestTimeoutMs=int(request_timeout_seconds * 1000),
                ):
                    response = await client.send(request, stream=True)
                    with contextlib.suppress(Exception):
                        event(
                            "transport_headers",
                            "observed",
                            attempt=attempt + 1,
                            gatewayRequestId=_observed_response_id(
                                response.headers.get("x-litellm-call-id"), credential
                            ),
                        )
                with phase("transport_body", attempt=attempt + 1):
                    body = await read_limited_body(response, MAX_GATEWAY_RESPONSE_BYTES)
            except (BodyTooLarge, httpx.DecodingError):
                error = GatewayRequestError("InvalidGatewayResponse", retryable=False)
                should_retry = False
            except asyncio.CancelledError:
                try:
                    await self._observe_cost(payload, response, body)
                finally:
                    if response is not None:
                        await _close_response(response, interrupted_read=True)
                raise
            except (httpx.ConnectTimeout, httpx.PoolTimeout, httpx.WriteTimeout):
                # The Gateway never received the whole request.
                error = GatewayRequestError(
                    "APITimeoutError",
                    retryable=True,
                    failure=GatewayFailure("gateway_timeout", True),
                )
            except httpx.TimeoutException:
                error = _abandoned_request_error()
                should_retry = False
            except Exception:
                # Includes allocation proxy failures; cancellation is a
                # BaseException and propagates without another attempt.
                error = GatewayRequestError(
                    "APIConnectionError",
                    retryable=True,
                    failure=GatewayFailure("gateway_unavailable", True),
                )
            if response is not None:
                try:
                    combined = (
                        error is None
                        and response.is_success
                        and self.cost_observer is not None
                        and payload.model.startswith("openrouter/")
                    )
                    if not combined:
                        await self._observe_cost(payload, response, body)
                    if error is None and response.is_success:
                        try:
                            with phase("response_decode", attempt=attempt + 1):
                                if combined:
                                    decoded = await to_thread_until_done(
                                        self._decode_priced_response,
                                        payload.model,
                                        self._cost_headers(response),
                                        body,
                                        name="gateway-response-json",
                                    )
                                else:
                                    decoded = await to_thread_until_done(
                                        strict_json_loads, body, name="gateway-response-json"
                                    )
                                with contextlib.suppress(Exception):
                                    event(
                                        "response_decode",
                                        "observed",
                                        attempt=attempt + 1,
                                        providerResponseId=_observed_response_id(
                                            decoded.get("id")
                                            if isinstance(decoded, dict)
                                            else None,
                                            credential,
                                        ),
                                    )
                                return decoded
                        except (ValueError, RecursionError):
                            error = GatewayRequestError(
                                "InvalidGatewayResponse", retryable=False, response_received=True
                            )
                        should_retry = False
                    elif error is None:
                        with phase("response_decode", attempt=attempt + 1):
                            failure = await to_thread_until_done(
                                _classify_error_response,
                                body,
                                response.status_code,
                                response.headers.get("x-should-retry"),
                                self.failure_signatures,
                                name="gateway-error-json",
                            )
                        error = _status_error(response, failure)
                        retry_after = _retry_after_seconds(response.headers)
                        should_retry = _should_retry(response, retry_after, failure)
                        if response.headers.get("x-should-retry") == "false":
                            error.transport_retry_allowed = False
                        if retry_after is not None and isfinite(retry_after):
                            error.retry_after_seconds = max(0, retry_after)
                finally:
                    await _close_response(response)
            else:
                await self._observe_cost(payload, response, body)
            # Release request/response buffers before a retry delay or failure.
            del request, response, body
            if error is None:
                raise RuntimeError("LLM gateway attempt produced no response")
            event(
                "transport_attempt",
                "failed",
                attempt=attempt + 1,
                errorCode=error.failure.code
                if error.failure is not None
                else "gateway_request_failed",
            )
            if not should_retry or attempt >= max_retries:
                # Outside the except suite so a provider exception cannot keep
                # credentials or response data alive through __context__.
                raise error from None
            with phase("transport_retry_wait", attempt=attempt + 1):
                await sleep(_retry_delay(attempt, retry_after))
        raise RuntimeError("LLM gateway retry limit is invalid")

    def _decode_priced_response(self, model, headers, body):
        # The same owned thread settles the attempt even if its caller is
        # cancelled during decoding. Invalid envelopes retain header evidence.
        cost = ProviderCost()
        try:
            document, cost = decode_provider_response(body)
            return document
        finally:
            with contextlib.suppress(Exception), phase("cost_observation"):
                if self.cost_observer is not None:
                    self.cost_observer(model, headers, cost)

    @staticmethod
    def _cost_headers(response: httpx.Response | None) -> dict[str, str]:
        return {
            name: response.headers[name]
            for name in ("llm_provider-x-litellm-response-cost", "x-litellm-response-cost")
            if response is not None and name in response.headers
        }

    async def _observe_cost(self, payload, response, body) -> None:
        if self.cost_observer is None:
            return
        # Accounting must never fail or retry an inference request.
        with contextlib.suppress(Exception), phase("cost_observation"):
            await to_thread_until_done(
                self.cost_observer,
                payload.model,
                self._cost_headers(response),
                body,
                name="gateway-cost-observation",
            )

    async def _complete_with_recovery(self, payload: _EncodedRequest) -> Any:
        """Keep one logical model call alive; previously executed tools never replay."""
        recovery = self.recovery
        if recovery is None:
            raise RuntimeError("model recovery requires an authority client")
        model = payload.model
        request_id = uuid.uuid4().hex
        attempt = 0
        try:
            while True:
                attempt += 1
                with phase("recovery_acquire", recoveryPoll=attempt, recoveryId=request_id):
                    decision = await recovery.update(model, request_id, "acquire")
                if not decision.allowed:
                    with phase("recovery_wait", recoveryPoll=attempt, recoveryId=request_id):
                        await sleep(decision.retry_after_seconds)
                    continue
                # A grant exists from here until its update is delivered.
                # Cancellation or an unexpected failure anywhere in between,
                # including while reporting the outcome, re-delivers that
                # update's redelivery so the Server does not hold the probe
                # until it times out. An attempt without an observed outcome
                # reports "released" so it cannot reopen a blocked route.
                terminal = _attempt_update(None, cancelled=True)
                error = None
                try:
                    try:
                        with (
                            bind_correlation(recoveryId=request_id),
                            phase(
                                "transport_attempt",
                                recoveryPoll=attempt,
                                recoveryId=request_id,
                                deadline=asyncio.get_running_loop().time()
                                + self.request_timeout_seconds,
                                requestTimeoutMs=int(self.request_timeout_seconds * 1000),
                            ),
                        ):
                            async with asyncio.timeout(self.request_timeout_seconds):
                                result = await self._complete_transport(
                                    payload, 0, self.request_timeout_seconds
                                )
                    except GatewayRequestError as caught:
                        error = caught
                    except TimeoutError:
                        error = _abandoned_request_error()
                    terminal = _attempt_update(error)
                    with phase("recovery_update", recoveryPoll=attempt, recoveryId=request_id):
                        await recovery.update(model, request_id, *terminal)
                        event(
                            "recovery_update",
                            terminal[0],
                            recoveryPoll=attempt,
                            recoveryId=request_id,
                            errorCode=terminal[1],
                        )
                except RecoveryStoppedError:
                    raise
                except (asyncio.CancelledError, Exception):
                    release = asyncio.create_task(
                        _release_probe(recovery, model, request_id, *_redelivery(terminal)),
                        name="gateway-probe-release",
                    )
                    with phase("probe_release_join", recoveryPoll=attempt, recoveryId=request_id):
                        await join_owned_task(release)
                    consume_task_exception(release)
                    raise
                if error is None:
                    return result
                if terminal[0] != "failed":
                    raise error from None
                request_id = uuid.uuid4().hex
        except RecoveryStoppedError:
            # Losing the authority is not a provider failure: report it under
            # its own permanent code instead of the exception's class name.
            raise GatewayRequestError(
                "RecoveryAuthorityUnavailable",
                retryable=False,
                failure=GatewayFailure("recovery_authority_unavailable", False),
            ) from None

    async def close(self) -> None:
        """Erase the credential and close only a directly owned HTTP client."""

        client = self._client
        owns_http_client = self._owns_http_client
        self._client = None
        self._completion_url = None
        self._api_key = ""
        self._owns_http_client = False
        if client is None:
            return
        if owns_http_client:
            await client.aclose()


def _observed_response_id(value: object, credential: str) -> object:
    # A syntactically valid provider ID must not reflect the allocation key.
    # Preserve the credential used for this request even if close erased the
    # handle while it was in flight; the formatter owns the remaining grammar.
    return None if type(value) is str and credential and credential in value else value


RecoveryUpdateArguments = tuple[str, str | None, float]


def _attempt_update(
    error: GatewayRequestError | None, *, cancelled: bool = False
) -> RecoveryUpdateArguments:
    """Return the action, code and retry hint that report one granted attempt.

    succeeded reports a model response and released an attempt that ended
    without an observed outcome (cancelled, or abandoned by a Gateway that
    received the request), so a slow model neither blocks nor reopens the
    route. A retryable failure reports failed with its code and hint and is
    resent; any other failure reports finished (SCH-R108, SCH-R109, SCH-R112).
    The Server's gatewayrecovery attemptUpdate applies the same rule;
    api/testdata/v1alpha1/gateway-recovery-participant-cases.json pins both.
    """

    if cancelled:
        return ("released", None, 0)
    if error is None:
        return ("succeeded", None, 0)
    if error.abandoned:
        return ("released", None, 0)
    if error.retryable and error.transport_retry_allowed:
        failure = error.failure or GatewayFailure("gateway_unavailable", True)
        return ("failed", failure.code, error.retry_after_seconds)
    return ("finished", None, 0)


def _redelivery(update: RecoveryUpdateArguments) -> RecoveryUpdateArguments:
    """Return the update re-delivered when the invocation ends before update is acknowledged.

    A terminal update is re-delivered itself and failed is replaced by
    released: the Server accepts only terminal updates from an ending Stage,
    and an ending invocation must relinquish its probe without making its Run
    wait (SCH-R108).
    """

    if update[0] in TERMINAL_RECOVERY_ACTIONS:
        return update
    return ("released", None, 0)


def _abandoned_request_error() -> GatewayRequestError:
    """Fail a request the Gateway received but did not answer in time.

    The failure is transient, so the invocation may be retried as a whole. The
    request itself is not resent: an OpenAI-compatible proxy does not cancel
    upstream inference when its client disconnects, so a local model would keep
    generating the abandoned answer and queue every resend behind it.
    """

    error = GatewayRequestError(
        "APITimeoutError", retryable=True, failure=GatewayFailure("gateway_timeout", True)
    )
    error.transport_retry_allowed = False
    error.abandoned = True
    return error


async def _release_probe(
    recovery: GatewayRecoveryClient,
    model: str,
    request_id: str,
    action: str = "released",
    code: str | None = None,
    retry_after_seconds: float = 0,
) -> None:
    # Terminal updates are idempotent on the Server, so re-delivering one whose
    # first attempt may already have arrived is safe.
    try:
        with phase("recovery_release", recoveryId=request_id):
            async with asyncio.timeout(RECOVERY_RELEASE_TIMEOUT_SECONDS):
                await recovery.update(model, request_id, action, code, retry_after_seconds)
    except Exception:
        # Best effort: transport loss, a stopped authority or the bound
        # expiring must not replace the error that abandoned the call.
        pass


def new_gateway_client(
    *,
    base_url: str,
    api_key: str | None,
    timeout_seconds: float,
    http_client: httpx.AsyncClient | None = None,
    recovery: GatewayRecoveryClient | None = None,
    failure_signatures: GatewayFailureSignatures | None = None,
) -> GatewayClientHandle:
    """Construct a bounded-retry client for one immutable allocation route."""

    base = httpx.URL(base_url)
    path, separator, query = base.raw_path.partition(b"?")
    completion_url = base.copy_with(
        raw_path=path.rstrip(b"/") + b"/chat/completions" + separator + query
    )
    owns_http_client = http_client is None
    if http_client is None:
        # Process-global HTTP(S)_PROXY and trust-store variables are not an
        # allocation configuration channel. Explicit Runtime adapters supply
        # their own client when proxy routing is selected.
        http_client = httpx.AsyncClient(
            timeout=timeout_seconds,
            trust_env=False,
            headers={"Accept-Encoding": BOUNDED_ACCEPT_ENCODING},
        )
    return GatewayClientHandle(
        recovery=recovery,
        failure_signatures=(
            failure_signatures
            if failure_signatures is not None
            else default_gateway_failure_signatures()
        ),
        _client=http_client,
        _completion_url=completion_url,
        _api_key=api_key or "contractor-no-token",
        _owns_http_client=owns_http_client,
        request_timeout_seconds=timeout_seconds,
        operation_timeout_seconds=timeout_seconds + GATEWAY_RETRY_GRACE_SECONDS,
    )


async def _close_response(response: httpx.Response, *, interrupted_read: bool = False) -> None:
    # HTTPX marks a response closed before awaiting the stream's close at EOF.
    # If cancellation interrupted that await, finish the underlying close too.
    close = response.stream.aclose if interrupted_read and response.is_closed else response.aclose

    async def close_owned() -> None:
        with phase("response_close"):
            await close()

    task = asyncio.create_task(close_owned(), name="gateway-response-close")
    with phase("response_close_join"):
        if await join_owned_task(task):
            consume_task_exception(task)
            raise asyncio.CancelledError
    task.result()


def _classify_error_response(
    body: bytes, status: int, retry_hint: str | None, signatures: GatewayFailureSignatures
) -> GatewayFailure:
    # The admitted body is already decoded. Keep only the classification
    # header, so HTTPX cannot decode it again or retain provider credentials.
    headers = {} if retry_hint is None else {"x-should-retry": retry_hint}
    return classify_response(httpx.Response(status, headers=headers, content=body), signatures)


def _status_error(response: httpx.Response, failure: GatewayFailure) -> GatewayRequestError:
    provider_error_type = _STATUS_ERROR_TYPES.get(
        response.status_code,
        "InternalServerError" if response.status_code >= 500 else "APIStatusError",
    )
    return GatewayRequestError(provider_error_type, retryable=failure.retryable, failure=failure)


def _retry_after_seconds(headers: httpx.Headers) -> float | None:
    try:
        return float(headers["retry-after-ms"]) / 1000
    except (KeyError, ValueError):
        pass
    retry_after = headers.get("retry-after")
    try:
        return float(retry_after)
    except (TypeError, ValueError):
        pass
    try:
        parsed = parsedate_tz(retry_after)
        return mktime_tz(parsed) - time() if parsed is not None else None
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def _should_retry(
    response: httpx.Response, retry_after: float | None, failure: GatewayFailure
) -> bool:
    if not failure.retryable:
        return False
    if retry_after is not None and isfinite(retry_after) and retry_after > _MAX_RETRY_AFTER_SECONDS:
        return False
    override = response.headers.get("x-should-retry")
    if override in {"true", "false"}:
        return override == "true"
    return failure.retryable


def _retry_delay(attempt: int, retry_after: float | None) -> float:
    if (
        retry_after is not None
        and isfinite(retry_after)
        and 0 < retry_after <= _MAX_RETRY_AFTER_SECONDS
    ):
        return retry_after
    return min(0.5 * 2 ** min(attempt, 4), 8.0) * (1 - 0.25 * random())


def build_gateway_client(context: WorkerBuildContext) -> GatewayClientHandle:
    """Resolve the exact allocation settings into an isolated client handle."""

    settings = context.runtime_settings
    token = settings.llm_gateway_token
    token_value = token.get_secret_value() if token is not None else None
    timeout = float(settings.request_timeout_seconds)
    signatures = settings.llm_gateway_failure_signatures
    adapter_handle = context.adapter_handles.model_http
    if adapter_handle is None:
        return new_gateway_client(
            base_url=settings.llm_gateway_url,
            api_key=token_value,
            timeout_seconds=timeout,
            recovery=context.gateway_recovery,
            failure_signatures=signatures,
        )
    if not isinstance(adapter_handle, ProxyHTTPClient):
        raise TypeError("llm-gateway proxy handle has an invalid type")
    return new_gateway_client(
        base_url=settings.llm_gateway_url,
        api_key=token_value,
        timeout_seconds=timeout,
        http_client=adapter_handle.async_client,
        recovery=context.gateway_recovery,
        failure_signatures=signatures,
    )
