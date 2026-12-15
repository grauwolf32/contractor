"""Strict destination policy for the assigned controlled Audit HTTP."""

from __future__ import annotations

import asyncio
import ipaddress
from urllib.parse import urlsplit

from contractor_runtime.contracts.engagement import canonical_url
from contractor_runtime.contracts.engagement_allocation import HTTPAssignment
from contractor_runtime.contracts.settings import RuntimeSettings
from contractor_runtime.core.async_tasks import join_owned_task
from contractor_runtime.core.target_policy import (
    MAX_RESOLVED_ADDRESSES,
    METADATA_ADDRESSES,
    METADATA_HOSTNAMES,
    IPAddress,
    Resolver,
    TargetDenied,
    TargetUnresolved,
    canonical_address,
    runtime_service_urls,
    system_resolver,
    url_endpoint,
)
from contractor_runtime.threads import consume_task_exception, to_thread_until_done


class HTTPRoutePolicy:
    """Every DNS answer must be authorized; one denied candidate denies the set."""

    def __init__(
        self,
        assignment: HTTPAssignment,
        *,
        protected_urls: tuple[str, ...] = (),
        resolver: Resolver | None = None,
    ) -> None:
        self._assignment = assignment
        self._protected_urls = protected_urls
        self._resolver = resolver or system_resolver
        self._protected_names: set[tuple[str, int]] = set()
        self._protected_addresses: set[tuple[IPAddress, int]] = set()
        self._allowed = ()
        self._excluded = ()

    async def initialize(self, settings: RuntimeSettings) -> None:
        # A maximum of 256 trusted endpoints plus the bounded Runtime settings.
        # Parse CIDRs off the event loop; no allocation lock is held here.
        def ranges():
            return tuple(
                (route, tuple(ipaddress.ip_network(value) for value in route.address_ranges))
                for route in (*self._assignment.routes, *self._assignment.exclusions)
            )

        parsed = await to_thread_until_done(ranges, name="engagement-scope-ranges")
        self._allowed = parsed[: len(self._assignment.routes)]
        self._excluded = parsed[len(self._assignment.routes) :]
        for endpoint in self._assignment.protected_destinations:
            self._protected_names.add((endpoint.hostname, endpoint.port))
            self._protected_addresses.update(
                (canonical_address(ipaddress.ip_address(address)), endpoint.port)
                for address in endpoint.addresses
            )
        self._protected_names.update(
            url_endpoint(url) for url in (*self._protected_urls, *runtime_service_urls(settings))
        )
        # Resolve from this Runtime's network too. Failure never quietly removes
        # an infrastructure endpoint from the deny set.
        for host, port in sorted(self._protected_names):
            async with asyncio.timeout(5):
                addresses = await self._resolve(host, port)
            self._protected_addresses.update((address, port) for address in addresses)

    def require_source(self, address):
        # Assigning a protected destination as a local TUN source would hijack
        # all ports of that address through Linux's local routing table.
        if address in {value for value, _port in self._protected_addresses}:
            raise TargetDenied

    def for_url(self, url: str, identity, method="GET") -> _RequestPolicy:
        if canonical_url(url) != url:
            raise TargetDenied
        parsed = urlsplit(url)
        origin = parsed.scheme + "://" + parsed.netloc
        if origin not in identity.origins:
            raise TargetDenied
        allowed = tuple(
            networks
            for route, networks in self._allowed
            if route.matches(origin, parsed.path, method)
        )
        excluded = tuple(
            networks
            for route, networks in self._excluded
            if route.matches(origin, parsed.path, method)
        )
        if not allowed:
            raise TargetDenied
        return _RequestPolicy(self, url_endpoint(url), allowed, excluded)

    async def _resolve(self, host: str, port: int) -> tuple[IPAddress, ...]:
        try:
            values = (ipaddress.ip_address(host),)
        except ValueError:
            # Native DNS may still be running after coroutine cancellation.
            # Retain and join it; lifecycle's stop deadline fences the process
            # if the resolver cannot finish before allocation cleanup.
            task = asyncio.create_task(self._resolver(host, port), name="engagement-resolve")
            cancelled = await join_owned_task(task)
            if cancelled:
                consume_task_exception(task)
                raise asyncio.CancelledError from None
            values = task.result()
        if not values or len(values) > MAX_RESOLVED_ADDRESSES:
            raise TargetUnresolved
        return tuple(dict.fromkeys(canonical_address(value) for value in values))


class _RequestPolicy:
    def __init__(self, owner, endpoint, allowed, excluded) -> None:
        self._owner, self._endpoint = owner, endpoint
        self._allowed, self._excluded = allowed, excluded

    async def resolve(self, host: str, port: int) -> tuple[IPAddress, ...]:
        owner = self._owner
        if (
            (host, port) != self._endpoint
            or (host, port) in owner._protected_names
            or host in METADATA_HOSTNAMES
        ):
            raise TargetDenied
        values = await owner._resolve(host, port)
        await to_thread_until_done(self._require_all, values, name="engagement-address-scope")
        return values

    def _require_all(self, values) -> None:
        owner, (_, port) = self._owner, self._endpoint
        for value in values:
            if (
                value.is_loopback
                or value.is_link_local
                or value.is_unspecified
                or value.is_multicast
                or value.is_reserved
                or value in METADATA_ADDRESSES
                or (value.version == 4 and int(value) < 1 << 24)
                or (value, port) in owner._protected_addresses
                or not any(value in network for ranges in self._allowed for network in ranges)
                or any(value in network for ranges in self._excluded for network in ranges)
            ):
                raise TargetDenied
