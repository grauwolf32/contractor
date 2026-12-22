"""Bounded, endpoint-only HTTPX transport underneath the official SDK."""

from __future__ import annotations

import asyncio
import re
import ssl
from collections.abc import AsyncIterator, Sequence
from http.cookies import CookieError, SimpleCookie

import httpx

from contractor_runtime.adapters.http_proxy import ProxyHTTPClient
from contractor_runtime.contracts.settings import MCPSettings
from contractor_runtime.http_body import HTTP_TRANSPORT_ERRORS
from contractor_runtime.mcp_client.errors import MCPError

MAX_MESSAGE_BYTES = 2 * 1024 * 1024
MAX_DISCOVERY_BYTES = 8 * 1024 * 1024
MAX_COOKIES = 32
MAX_COOKIE_BYTES = 8 * 1024
MAX_PRIVATE_VALUES = 64
MAX_PRIVATE_VALUE_BYTES = 32 * 1024


def _origin(url: httpx.URL) -> tuple[str, int]:
    return url.host.lower().rstrip("."), url.port or (443 if url.scheme == "https" else 80)


class _BoundedStream(httpx.AsyncByteStream):
    def __init__(self, stream: httpx.AsyncByteStream, owner: MCPHTTPTransport, sse: bool) -> None:
        self._stream, self._owner, self._sse = stream, owner, sse

    async def __aiter__(self) -> AsyncIterator[bytes]:
        size = 0
        tail = b""
        try:
            async for chunk in self._stream:
                self._owner.observe_bytes(len(chunk))
                # Account for event boundaries before passing any bytes to the SSE
                # decoder. A single unterminated line/event cannot grow its buffer.
                if self._sse:
                    data = tail + chunk
                    size -= len(tail)
                    previous = 0
                    for boundary in re.finditer(rb"\r\n\r\n|\n\n|\r\r", data):
                        size += boundary.end() - previous
                        if size > MAX_MESSAGE_BYTES:
                            self._owner.reject("message_too_large")
                        previous = boundary.end()
                        size = 0
                    size += len(data) - previous
                    if size > MAX_MESSAGE_BYTES:
                        self._owner.reject("message_too_large")
                    tail = data[max(previous, len(data) - 3) :]
                else:
                    size += len(chunk)
                    if size > MAX_MESSAGE_BYTES:
                        self._owner.reject("message_too_large")
                yield chunk
        except HTTP_TRANSPORT_ERRORS as error:
            # The SDK reads the body after handle_async_request has returned.
            raise self._owner.transport_failure(error) from None

    async def aclose(self) -> None:
        await self._stream.aclose()


class MCPHTTPTransport(httpx.AsyncBaseTransport):
    def __init__(
        self,
        endpoint: str,
        inner: httpx.AsyncBaseTransport,
        *,
        forbidden_origins: Sequence[str] = (),
    ) -> None:
        self._endpoint = httpx.URL(endpoint)
        self._inner = inner
        self._forbidden_origins = frozenset(
            _origin(httpx.URL(value)) for value in forbidden_origins
        )
        self._get_started = False
        self._session_id: str | None = None
        self._private_values: set[str] = set()
        self.deadline: float | None = None
        self.discovery = True
        self.discovery_bytes = 0
        self.closed = False
        self.failure: MCPError | None = None

    def private_values(self) -> tuple[str, ...]:
        return tuple(sorted(self._private_values))

    def _remember(self, values: Sequence[str]) -> None:
        candidate = self._private_values | {value for value in values if value}
        if (
            len(candidate) > MAX_PRIVATE_VALUES
            or sum(len(value.encode()) for value in candidate) > MAX_PRIVATE_VALUE_BYTES
        ):
            self.reject("session_state_too_large")
        self._private_values = candidate

    def validate_cookie_jar(self, cookies: httpx.Cookies) -> None:
        values = list(cookies.jar)
        size = sum(
            len(part.encode())
            for cookie in values
            for part in (cookie.name, cookie.value or "", cookie.domain, cookie.path)
        )
        if len(values) > MAX_COOKIES or size > MAX_COOKIE_BYTES:
            self.reject("session_state_too_large")
        self._remember([cookie.value or "" for cookie in values])

    def observe_bytes(self, count: int) -> None:
        if self.discovery:
            self.discovery_bytes += count
            if self.discovery_bytes > MAX_DISCOVERY_BYTES:
                self.reject("discovery_too_large")

    def reject(self, code: str) -> None:
        self.failure = MCPError(code)
        raise self.failure

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        try:
            return await self._send(request)
        except MCPError as error:
            self.failure = MCPError(error.code, retryable=error.retryable)
            raise self.failure from None
        except HTTP_TRANSPORT_ERRORS as error:
            raise self.transport_failure(error) from None
        except Exception:
            self.reject("protocol_error")

    def transport_failure(self, error: Exception) -> MCPError:
        if not self.discovery:
            self.failure = MCPError("outcome_unknown")
            return self.failure
        cause = error
        tls_rejection = False
        for _ in range(8):
            tls_rejection = tls_rejection or isinstance(cause, ssl.SSLCertVerificationError)
            if cause.__cause__ is None:
                break
            cause = cause.__cause__
        self.failure = MCPError(
            "tls_rejected" if tls_rejection else "transport_error", retryable=not tls_rejection
        )
        return self.failure

    async def _send(self, request: httpx.Request) -> httpx.Response:
        if (
            self.closed
            or request.url != self._endpoint
            or request.method not in {"POST", "GET", "DELETE"}
            or _origin(request.url) in self._forbidden_origins
        ):
            raise MCPError("destination_forbidden")
        if request.method == "GET":
            if self._get_started or "last-event-id" in request.headers:
                raise MCPError("reconnect_forbidden")
            self._get_started = True
        if self.deadline is not None:
            remaining = self.deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise MCPError("deadline_exceeded")
            timeout = dict(request.extensions.get("timeout", {}))
            for key, value in timeout.items():
                if value is not None:
                    timeout[key] = min(value, remaining)
            request.extensions["timeout"] = timeout
        if len(request.headers.get("cookie", "").encode()) > MAX_COOKIE_BYTES:
            self.reject("session_state_too_large")
        request.headers["Accept-Encoding"] = "identity"
        response = await self._inner.handle_async_request(request)
        try:
            if request.method == "POST" and response.status_code >= 400:
                self.reject(
                    "authentication_failed"
                    if response.status_code in {401, 403}
                    else "protocol_error"
                )
            # The SDK implements redirects itself, even with follow_redirects
            # disabled on HTTPX. Reject here before it can inspect Location.
            if response.is_redirect:
                raise MCPError("redirect_forbidden")
            if response.headers.get("content-encoding", "identity").lower() != "identity":
                raise MCPError("unsupported_encoding")
            session_ids = response.headers.get_list("mcp-session-id")
            if session_ids and (
                len(session_ids) != 1
                or not session_ids[0]
                or len(session_ids[0]) > 2048
                or any(not 0x21 <= ord(char) <= 0x7E for char in session_ids[0])
            ):
                raise MCPError("invalid_session")
            if session_ids:
                if self._session_id is not None and self._session_id != session_ids[0]:
                    raise MCPError("invalid_session")
                self._session_id = session_ids[0]
                self._remember(session_ids)
            cookie_fields = response.headers.get_list("set-cookie")
            if (
                len(cookie_fields) > MAX_COOKIES
                or sum(len(value.encode()) for value in cookie_fields) > MAX_COOKIE_BYTES
            ):
                self.reject("session_state_too_large")
            for field in cookie_fields:
                try:
                    parsed = SimpleCookie()
                    parsed.load(field)
                except CookieError:
                    self.reject("invalid_session")
                self._remember([item.value for item in parsed.values()])
            content_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
            if (
                request.method == "POST"
                and response.status_code == 200
                and content_type not in {"application/json", "text/event-stream"}
            ):
                raise MCPError("protocol_error")
            sse = content_type == "text/event-stream"
            length = response.headers.get("content-length")
            if length is not None and (
                not length.isdecimal() or (not sse and int(length) > MAX_MESSAGE_BYTES)
            ):
                raise MCPError("message_too_large")
            response.stream = _BoundedStream(response.stream, self, sse)
            return response
        except BaseException:
            await response.aclose()
            raise

    async def aclose(self) -> None:
        await self._inner.aclose()
        self._private_values.clear()
        self._session_id = None
        self.closed = True

    def __repr__(self) -> str:
        return f"MCPHTTPTransport(closed={self.closed!r})"


def create_mcp_http_client(
    settings: MCPSettings,
    *,
    request_timeout_seconds: float,
    proxy: ProxyHTTPClient | None = None,
    forbidden_origins: Sequence[str] = (),
    transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[httpx.AsyncClient, MCPHTTPTransport]:
    if proxy is not None and transport is not None:
        raise MCPError("invalid_transport")
    if proxy is not None:
        transport = proxy.new_isolated_transport(settings.ca_bundle_pem)
    elif transport is None:
        tls = ssl.create_default_context()
        if settings.ca_bundle_pem is not None:
            tls.load_verify_locations(cadata=settings.ca_bundle_pem)
        transport = httpx.AsyncHTTPTransport(verify=tls, trust_env=False, retries=0)
    bounded = MCPHTTPTransport(settings.endpoint, transport, forbidden_origins=forbidden_origins)
    timeout = httpx.Timeout(
        connect=min(settings.connect_timeout_seconds, request_timeout_seconds),
        pool=min(settings.connect_timeout_seconds, request_timeout_seconds),
        read=request_timeout_seconds,
        write=request_timeout_seconds,
    )

    async def guard_cookie_state(response: httpx.Response) -> None:
        bounded.validate_cookie_jar(client.cookies)

    client = httpx.AsyncClient(
        transport=bounded,
        trust_env=False,
        follow_redirects=False,
        timeout=timeout,
        headers={"x-litellm-api-key": "Bearer " + settings.token.get_secret_value()},
        event_hooks={"response": [guard_cookie_state]},
    )
    return client, bounded
