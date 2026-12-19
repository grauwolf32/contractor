"""Allocation-owned fail-closed HTTP proxy clients and subprocess launcher."""

from __future__ import annotations

import asyncio
import os
import ssl
import subprocess
import tempfile
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from urllib.parse import quote, urlsplit, urlunsplit

import httpx

from contractor_runtime.adapters.host import (
    AdapterFactoryError,
    AdapterHandles,
    AdapterSettings,
    RuntimeAdapterBuildContext,
    RuntimeAdapterMetricsState,
)
from contractor_runtime.contracts.base import RuntimeAdapterRef
from contractor_runtime.contracts.settings import HTTPProxySettings
from contractor_runtime.core.process import (
    ProcessOutputLimitError,
    ProcessTimeoutError,
    run_command,
)
from contractor_runtime.core.target_policy import TargetDenied, TargetPolicy
from contractor_runtime.http_body import BOUNDED_ACCEPT_ENCODING, HTTP_TRANSPORT_ERRORS

MAX_SUBPROCESS_ARGUMENTS = 128
MAX_SUBPROCESS_ARGUMENT_BYTES = 4096
MAX_SUBPROCESS_INPUT_BYTES = 4 * 1024 * 1024
MAX_SUBPROCESS_OUTPUT_BYTES = 8 * 1024 * 1024
MAX_CHILD_ENVIRONMENT_BYTES = 64 * 1024
MAX_CHILD_ENVIRONMENT_VALUE_BYTES = 32 * 1024
MAX_COMBINED_CA_BYTES = 2 * 1024 * 1024
_ALLOWED_CHILD_ENV = frozenset(
    {
        "CI",
        "LANG",
        "LC_ALL",
        "NO_COLOR",
        "NO_UPDATE_NOTIFIER",
        "PATH",
        "PYTHONIOENCODING",
    }
)


class ProxyRequestError(RuntimeError):
    def __init__(self, *, timed_out: bool = False) -> None:
        super().__init__("allocation proxy request failed")
        self.timed_out = timed_out


class ProxyTargetDenied(ProxyRequestError):
    """The target policy refused the destination before any network I/O."""


class ProxySubprocessError(RuntimeError):
    code = "proxy_subprocess_failed"
    retryable = True

    def __init__(self) -> None:
        super().__init__("proxied subprocess failed")


class ProxyCloseError(RuntimeError):
    def __init__(self) -> None:
        super().__init__("allocation proxy close failed")


class _ObservedProxyTransport(httpx.AsyncBaseTransport):
    def __init__(
        self,
        transport: httpx.AsyncBaseTransport,
        metrics: RuntimeAdapterMetricsState,
    ) -> None:
        self._transport: httpx.AsyncBaseTransport | None = transport
        self._metrics = metrics

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        transport = self._transport
        if transport is None:
            self._metrics.record_operation(succeeded=False, error_code="request_failed")
            raise ProxyRequestError from None
        try:
            response = await transport.handle_async_request(request)
        except asyncio.CancelledError:
            raise
        except httpx.TimeoutException:
            self._metrics.record_operation(succeeded=False, error_code="request_failed")
            raise ProxyRequestError(timed_out=True) from None
        except Exception:
            self._metrics.record_operation(succeeded=False, error_code="request_failed")
            raise ProxyRequestError from None
        # A target 4xx/5xx is application data for model-facing HTTP tools.
        # Tunnel/routing failures surface as transport exceptions above.
        if _proxy_rejected(request, response):
            self._metrics.record_operation(succeeded=False, error_code="request_failed")
            await response.aclose()
            raise ProxyRequestError from None
        self._metrics.record_operation(succeeded=True)
        return response

    async def aclose(self) -> None:
        transport = self._transport
        self._transport = None
        if transport is not None:
            await transport.aclose()


class ProxyHTTPClient:
    """Narrow allocation handle; callers cannot change proxy routing.

    Tool requests name the allocation's shared target policy. The proxy resolves
    target names itself, so the route applies the policy's name, literal-address
    and Runtime endpoint checks before any network I/O; loopback is reachable
    only where that policy allows it (project target or operator network).
    """

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        metrics: RuntimeAdapterMetricsState | None = None,
        isolated_transport: Callable[[str | None], httpx.AsyncBaseTransport] | None = None,
    ) -> None:
        self._isolated_transport = isolated_transport
        self._client: httpx.AsyncClient | None = client
        self._metrics = metrics

    @property
    def async_client(self) -> httpx.AsyncClient:
        client = self._client
        if client is None:
            raise ProxyRequestError
        return client

    def _require_permitted(self, request: httpx.Request, target_policy: TargetPolicy) -> None:
        try:
            # The built URL is IDNA-encoded exactly as the proxy transport sees
            # it. Checking raw caller text can miss a protected destination.
            target_policy.check_url(str(request.url))
        except TargetDenied:
            if self._metrics is not None:
                self._metrics.record_operation(succeeded=False, error_code="request_failed")
            raise ProxyTargetDenied from None

    async def stream_request(
        self,
        method: str,
        url: str,
        *,
        target_policy: TargetPolicy,
        request_observer: Callable[[httpx.Request], None] | None = None,
        **kwargs: object,
    ) -> httpx.Response:
        """Send one routed request without buffering its response body."""

        # A detached route raises ProxyRequestError. Building the request is
        # not routing: input that cannot form a request (httpx.InvalidURL,
        # idna.IDNAError, UnicodeEncodeError) and an implementation failure
        # keep their types, exactly as on the direct route.
        client = self.async_client
        request = client.build_request(method, url, **kwargs)
        self._require_permitted(request, target_policy)
        if request_observer is not None:
            # The caller inspects the exact request before any network I/O;
            # its refusal propagates unchanged.
            request_observer(request)
        try:
            response = await client.send(request, stream=True, follow_redirects=False)
            if _proxy_rejected(request, response):
                await response.aclose()
                raise ProxyRequestError
            return response
        except asyncio.CancelledError:
            raise
        except ProxyRequestError:
            raise
        except HTTP_TRANSPORT_ERRORS as error:
            # Any other exception is an implementation failure outside the
            # route transport and keeps its type. Inside the route transport,
            # which the model Gateway shares, every failure is a route failure.
            raise ProxyRequestError(timed_out=isinstance(error, httpx.TimeoutException)) from None

    def new_isolated_transport(self, ca_bundle_pem: str | None) -> httpx.AsyncBaseTransport:
        """Create an owned route for the allocation's isolated MCP client.

        The caller owns its returned transport and cookies; this shared handle
        remains borrowed and its ordinary tool target checks remain unchanged.
        """
        if self._client is None or self._isolated_transport is None:
            raise ProxyRequestError
        return self._isolated_transport(ca_bundle_pem)

    def clear_cookies(self) -> None:
        """Erase allocation-session cookies retained by httpx."""

        self.async_client.cookies.clear()

    def detach(self) -> None:
        self._client = None
        self._metrics = None
        self._isolated_transport = None

    def __repr__(self) -> str:
        return f"ProxyHTTPClient(active={self._client is not None!r})"


class ProxySubprocessLauncher:
    """Synchronous bounded launcher intended to run in a Worker thread."""

    def __init__(
        self,
        *,
        proxy_url: str,
        basic_auth: tuple[str, str] | None,
        bearer_token: str | None,
        combined_ca_bundle: bytes | None,
        bypass_hosts: Sequence[str],
        timeout_seconds: float,
        metrics: RuntimeAdapterMetricsState,
    ) -> None:
        self._proxy_url = proxy_url
        self._basic_auth = basic_auth
        self._bearer_token = bearer_token
        self._combined_ca_bundle = combined_ca_bundle
        self._bypass_hosts = tuple(bypass_hosts)
        self._timeout_seconds = timeout_seconds
        self._metrics = metrics
        self._temporary_roots: set[Path] = set()
        self._lock = threading.Lock()
        self._closed = False
        self._async_tasks: set[asyncio.Task] = set()

    async def run_async(
        self,
        command: Sequence[str],
        *,
        input: bytes | None = None,
        cwd: Path | str | None = None,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_output_bytes: int = MAX_SUBPROCESS_OUTPUT_BYTES,
    ) -> subprocess.CompletedProcess[bytes]:
        """Run with the same private route and own cancellation through child exit.

        The child's own outcome reaches the caller unchanged: a completed process
        with any exit code, ProcessTimeoutError or ProcessOutputLimitError. Only
        failures to prepare, launch or clean up the route are adapter failures
        and become ProxySubprocessError.
        """
        selected_command = _validate_command(command)
        if input is not None and not isinstance(input, bytes):
            raise ProxySubprocessError
        if len(input or b"") > MAX_SUBPROCESS_INPUT_BYTES:
            raise ProxySubprocessError
        if not 1 <= max_output_bytes <= MAX_SUBPROCESS_OUTPUT_BYTES:
            raise ProxySubprocessError
        selected_timeout = min(
            self._timeout_seconds,
            self._timeout_seconds if timeout is None else max(0.001, timeout),
        )
        with self._lock:
            if self._closed:
                raise ProxySubprocessError
            try:
                child_env, ca_root = self._child_environment(env)
            except Exception:
                self._metrics.record_operation(succeeded=False, error_code="request_failed")
                raise ProxySubprocessError from None
            # The child runs in its own task: close() stops it without
            # cancelling the calling tool's task, which may own other work.
            child = asyncio.create_task(
                run_command(
                    selected_command,
                    input=input,
                    cwd=cwd,
                    env=child_env,
                    timeout=selected_timeout,
                    max_output_bytes=max_output_bytes,
                ),
                name="proxy-subprocess",
            )
            self._async_tasks.add(child)
            child.add_done_callback(self._forget_task)
        try:
            # Cancelling the caller cancels the awaited child; the caller resumes
            # only after run_command has stopped the process group.
            result = await child
        except asyncio.CancelledError:
            self._metrics.record_operation(succeeded=False, error_code="request_failed")
            # A root that cannot be removed stays tracked; close() retries it.
            # Its failure never replaces the caller's cancellation.
            self._remove_temporary_root(ca_root)
            caller = asyncio.current_task()
            if caller is not None and caller.cancelling():
                raise
            # close() stopped the child while the caller itself runs on.
            raise ProxySubprocessError from None
        except (ProcessTimeoutError, ProcessOutputLimitError):
            # The route launched and supervised the child; its outcome is the caller's.
            self._finish(ca_root)
            raise
        except Exception:
            self._metrics.record_operation(succeeded=False, error_code="request_failed")
            self._remove_temporary_root(ca_root)
            raise ProxySubprocessError from None
        # Any exit code is the child's answer (a validator exits 1 for issues).
        self._finish(ca_root)
        return result

    async def aclose(self) -> None:
        with self._lock:
            self._closed = True
            tasks = tuple(self._async_tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        with self._lock:
            self._async_tasks.difference_update(tasks)
        self.close()

    def _forget_task(self, task: asyncio.Task) -> None:
        with self._lock:
            self._async_tasks.discard(task)

    def _finish(self, ca_root: Path | None) -> None:
        if not self._remove_temporary_root(ca_root):
            self._metrics.record_operation(succeeded=False, error_code="request_failed")
            raise ProxySubprocessError from None
        self._metrics.record_operation(succeeded=True)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            if self._async_tasks:
                raise ProxyCloseError
            roots = tuple(self._temporary_roots)
            self._temporary_roots.clear()
            self._proxy_url = ""
            self._basic_auth = None
            self._bearer_token = None
            self._combined_ca_bundle = None
            self._bypass_hosts = ()
        for root in roots:
            if not _remove_private_root(root):
                raise ProxyCloseError from None

    @property
    def active_temporary_roots(self) -> tuple[Path, ...]:
        with self._lock:
            return tuple(sorted(self._temporary_roots))

    def _child_environment(
        self,
        source: Mapping[str, str] | None,
    ) -> tuple[dict[str, str], Path | None]:
        if self._bearer_token is not None:
            # Generic proxy environment variables cannot express bearer proxy
            # authentication. Fail closed instead of silently sending direct or
            # downgrading it to Basic authentication.
            raise ProxySubprocessError
        environment: dict[str, str] = {}
        total_environment_bytes = 0
        for name, value in (source or {}).items():
            if (
                name not in _ALLOWED_CHILD_ENV
                or not isinstance(value, str)
                or "\x00" in value
                or len(value.encode("utf-8")) > MAX_CHILD_ENVIRONMENT_VALUE_BYTES
            ):
                raise ProxySubprocessError
            environment[name] = value
            total_environment_bytes += len(name) + len(value.encode("utf-8"))
        if total_environment_bytes > MAX_CHILD_ENVIRONMENT_BYTES:
            raise ProxySubprocessError
        environment.setdefault("PATH", os.defpath)
        proxy_url = _proxy_environment_url(self._proxy_url, self._basic_auth)
        environment.update(
            {
                "HTTP_PROXY": proxy_url,
                "HTTPS_PROXY": proxy_url,
                "NO_PROXY": ",".join(self._bypass_hosts),
            }
        )
        if (
            any(
                len(value.encode("utf-8")) > MAX_CHILD_ENVIRONMENT_VALUE_BYTES
                for value in environment.values()
            )
            or sum(len(name) + len(value.encode("utf-8")) for name, value in environment.items())
            > MAX_CHILD_ENVIRONMENT_BYTES
        ):
            raise ProxySubprocessError
        ca_root: Path | None = None
        if self._combined_ca_bundle is not None:
            ca_root = Path(tempfile.mkdtemp(prefix="contractor-proxy-ca-"))
            os.chmod(ca_root, 0o700)
            bundle = ca_root / "ca-bundle.pem"
            try:
                with bundle.open("xb") as stream:
                    os.chmod(bundle, 0o600)
                    stream.write(self._combined_ca_bundle)
                self._temporary_roots.add(ca_root)
            except Exception:
                _remove_private_root(ca_root)
                raise
            environment["SSL_CERT_FILE"] = str(bundle)
        return environment, ca_root

    def _remove_temporary_root(self, root: Path | None) -> bool:
        with self._lock:
            if root is None or root not in self._temporary_roots:
                # close() already removed every root it owned.
                return True
        removed = _remove_private_root(root)
        if removed:
            with self._lock:
                self._temporary_roots.discard(root)
        return removed

    def __repr__(self) -> str:
        with self._lock:
            return (
                "ProxySubprocessLauncher("
                f"active_roots={len(self._temporary_roots)}, closed={self._closed!r})"
            )


class HTTPProxyAdapterFactory:
    ref = "http-proxy@1"

    async def probe(self) -> bool:
        client: httpx.AsyncClient | None = None
        try:
            context = ssl.create_default_context()
            transport = httpx.AsyncHTTPTransport(verify=context, trust_env=False, retries=0)
            client = httpx.AsyncClient(
                transport=transport,
                trust_env=False,
                headers={"Accept-Encoding": BOUNDED_ACCEPT_ENCODING},
            )
        except Exception:
            return False
        finally:
            if client is not None:
                await client.aclose()
        return True

    async def create(
        self,
        context: RuntimeAdapterBuildContext,
        settings: AdapterSettings,
    ) -> HTTPProxyAdapter:
        if not isinstance(settings, HTTPProxySettings):
            raise AdapterFactoryError(retryable=False)
        try:
            return HTTPProxyAdapter(context, settings)
        except Exception:
            raise AdapterFactoryError(retryable=False) from None

    def __repr__(self) -> str:
        return "HTTPProxyAdapterFactory(ref='http-proxy@1')"


class HTTPProxyAdapter:
    ref: RuntimeAdapterRef = "http-proxy@1"

    def __init__(
        self,
        context: RuntimeAdapterBuildContext,
        settings: HTTPProxySettings,
    ) -> None:
        self.metrics = RuntimeAdapterMetricsState()
        basic_auth: tuple[str, str] | None = None
        if settings.basic_auth is not None:
            basic_auth = (
                settings.basic_auth.username.get_secret_value(),
                settings.basic_auth.password.get_secret_value(),
            )
        bearer_token = (
            settings.bearer_token.get_secret_value() if settings.bearer_token is not None else None
        )
        tls_context = ssl.create_default_context()
        if settings.ca_bundle_pem is not None:
            tls_context.load_verify_locations(cadata=settings.ca_bundle_pem)
        proxy = _httpx_proxy(settings.proxy_url, tls_context, basic_auth, bearer_token)
        timeout = httpx.Timeout(float(context.request_timeout_seconds))
        limits = httpx.Limits(max_connections=4, max_keepalive_connections=2)

        self._proxy_ca_bundle = settings.ca_bundle_pem
        self._clients: list[ProxyHTTPClient] = []
        model_http = (
            self._new_http_client(proxy, tls_context, timeout, limits)
            if "llm-gateway" in settings.targets
            else None
        )
        tool_http = (
            self._new_http_client(proxy, tls_context, timeout, limits)
            if "tool-http" in settings.targets
            else None
        )

        combined_ca = (
            _combined_ca_bundle(tls_context, settings.ca_bundle_pem)
            if settings.ca_bundle_pem is not None and "tool-subprocess" in settings.targets
            else None
        )
        tool_subprocess = (
            ProxySubprocessLauncher(
                proxy_url=settings.proxy_url,
                basic_auth=basic_auth,
                bearer_token=bearer_token,
                combined_ca_bundle=combined_ca,
                bypass_hosts=context.private_bypass_hosts,
                timeout_seconds=float(context.request_timeout_seconds),
                metrics=self.metrics,
            )
            if "tool-subprocess" in settings.targets
            else None
        )
        self._launcher = tool_subprocess
        self.handles = AdapterHandles(
            model_http=model_http,
            tool_http=tool_http,
            tool_subprocess=tool_subprocess,
        )
        self._closed = False

    def _new_http_client(
        self,
        proxy: httpx.Proxy,
        tls_context: ssl.SSLContext,
        timeout: httpx.Timeout,
        limits: httpx.Limits,
    ) -> ProxyHTTPClient:
        transport = httpx.AsyncHTTPTransport(
            verify=tls_context,
            trust_env=False,
            limits=limits,
            proxy=proxy,
            retries=0,
        )
        observed = _ObservedProxyTransport(transport, self.metrics)

        def isolated_transport(extra_ca: str | None) -> httpx.AsyncBaseTransport:
            tls = ssl.create_default_context()
            if self._proxy_ca_bundle is not None:
                tls.load_verify_locations(cadata=self._proxy_ca_bundle)
            if extra_ca is not None:
                tls.load_verify_locations(cadata=extra_ca)
            return _ObservedProxyTransport(
                httpx.AsyncHTTPTransport(
                    verify=tls, trust_env=False, limits=limits, proxy=proxy, retries=0
                ),
                self.metrics,
            )

        handle = ProxyHTTPClient(
            httpx.AsyncClient(
                headers={"Accept-Encoding": BOUNDED_ACCEPT_ENCODING},
                transport=observed,
                trust_env=False,
                follow_redirects=False,
                timeout=timeout,
                limits=limits,
            ),
            metrics=self.metrics,
            isolated_transport=isolated_transport,
        )
        self._clients.append(handle)
        return handle

    async def flush(self) -> None:
        return

    async def close(self) -> None:
        if self._closed:
            return
        failed = False
        clients = tuple(self._clients)
        launcher = self._launcher
        try:
            for handle in clients:
                try:
                    await handle.async_client.aclose()
                except asyncio.CancelledError:
                    raise
                except Exception:
                    failed = True
        finally:
            for handle in clients:
                handle.detach()
            self._clients.clear()
            if launcher is not None:
                try:
                    await launcher.aclose()
                except Exception:
                    failed = True
            self._launcher = None
            self._proxy_ca_bundle = None
            self.handles = AdapterHandles()
            self._closed = True
        if failed:
            raise ProxyCloseError from None

    def __repr__(self) -> str:
        return f"HTTPProxyAdapter(ref={self.ref!r}, closed={self._closed!r})"


def _proxy_rejected(request: httpx.Request, response: httpx.Response) -> bool:
    """Whether a response is the forward proxy refusing the request.

    A plain-HTTP request is forwarded, so its 407 may come from the proxy and
    fails closed. An HTTPS request tunnels through CONNECT, where httpcore
    raises for any non-2xx proxy answer; a 407 response is the target's.
    """

    return response.status_code == 407 and request.url.scheme == "http"


def _httpx_proxy(
    proxy_url: str,
    tls_context: ssl.SSLContext,
    basic_auth: tuple[str, str] | None,
    bearer_token: str | None,
) -> httpx.Proxy:
    headers: dict[str, str] = {}
    auth = basic_auth
    if bearer_token is not None:
        headers["Proxy-Authorization"] = f"Bearer {bearer_token}"
    return httpx.Proxy(
        proxy_url,
        ssl_context=(tls_context if urlsplit(proxy_url).scheme == "https" else None),
        auth=auth,
        headers=headers,
    )


def _proxy_environment_url(
    proxy_url: str,
    basic_auth: tuple[str, str] | None,
) -> str:
    if basic_auth is None:
        return proxy_url
    parsed = urlsplit(proxy_url)
    username, password = basic_auth
    hostname = parsed.hostname or ""
    if ":" in hostname and not hostname.startswith("["):
        hostname = f"[{hostname}]"
    authority = f"{quote(username, safe='')}:{quote(password, safe='')}@{hostname}"
    if parsed.port is not None:
        authority += f":{parsed.port}"
    return urlunsplit((parsed.scheme, authority, parsed.path, "", ""))


def _validate_command(command: Sequence[str]) -> tuple[str, ...]:
    selected = tuple(command)
    if not 1 <= len(selected) <= MAX_SUBPROCESS_ARGUMENTS:
        raise ProxySubprocessError
    if any(
        not isinstance(item, str)
        or not item
        or "\x00" in item
        or len(item.encode("utf-8")) > MAX_SUBPROCESS_ARGUMENT_BYTES
        for item in selected
    ):
        raise ProxySubprocessError
    executable = Path(selected[0])
    if not executable.is_absolute() or not executable.is_file():
        raise ProxySubprocessError
    return selected


def _combined_ca_bundle(context: ssl.SSLContext, extra_pem: str) -> bytes:
    roots = b"".join(
        ssl.DER_cert_to_PEM_cert(certificate).encode("ascii")
        for certificate in context.get_ca_certs(binary_form=True)
    )
    result = roots + extra_pem.encode("utf-8")
    if len(result) > MAX_COMBINED_CA_BYTES:
        raise ValueError("combined proxy CA bundle exceeds its bound")
    return result


def _remove_private_root(root: Path) -> bool:
    try:
        bundle = root / "ca-bundle.pem"
        if bundle.exists() or bundle.is_symlink():
            bundle.unlink()
        root.rmdir()
        return True
    except OSError:
        return False
