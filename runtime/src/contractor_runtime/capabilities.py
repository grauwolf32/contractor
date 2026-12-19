"""Startup capability discovery for one immutable Runtime Agent process."""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from pydantic import ValidationError

from contractor_runtime.contracts.allocation import AUDIT_COMPLETION_TOOLS
from contractor_runtime.contracts.base import (
    MCP_TOOLSET,
    RUNTIME_ADAPTER_REFS,
    validate_mcp_tool_selection,
)
from contractor_runtime.contracts.registration import ToolsetCapability
from contractor_runtime.factories import FactoryRegistry
from contractor_runtime.projectfs import WorkspaceCapabilitySnapshot
from contractor_runtime.projectfs.provider import VolumeUnavailable
from contractor_runtime.sandbox.contracts import (
    EXECUTION_TOOLSET,
    PODMAN_NETWORK_PROFILE,
    PODMAN_PROFILE,
    PODMAN_PROFILES,
)
from contractor_runtime.sandbox.podman.probe import PROBE_CLEANUP_SECONDS, PROBE_TIMEOUT_SECONDS
from contractor_runtime.telemetry.resources import SUPPORTED_PERFORMANCE_METRICS_VERSIONS
from contractor_runtime.threads import to_thread_until_done

logger = logging.getLogger(__name__)

DEFAULT_FACTORY_PROBE_TIMEOUT_SECONDS = 12.0
DEFAULT_TOTAL_PROBE_TIMEOUT_SECONDS = 30.0
PODMAN_TOTAL_PROBE_TIMEOUT_SECONDS = 60.0


class CapabilityDiscoveryError(RuntimeError):
    """Safe startup failure that contains no local dependency details."""


@dataclass(frozen=True, slots=True)
class ToolsetCapabilitySnapshot:
    ref: str
    tools: tuple[str, ...]
    allocation_discovery: bool = False


@dataclass(frozen=True, slots=True)
class CapabilitySnapshot:
    """Normalized positive capabilities frozen for one process instance."""

    runtimes: tuple[str, ...]
    toolsets: tuple[ToolsetCapabilitySnapshot, ...]
    sandbox_profiles: tuple[str, ...]
    runtime_adapters: tuple[str, ...] = ()
    workspace: WorkspaceCapabilitySnapshot | None = None
    performance_metrics_versions: tuple[int, ...] = SUPPORTED_PERFORMANCE_METRICS_VERSIONS
    completion_contracts: tuple[str, ...] = ()

    @classmethod
    def create(
        cls,
        *,
        runtimes: Iterable[str],
        toolsets: Mapping[str, Iterable[str]],
        allocation_toolsets: Iterable[str] = (),
        sandbox_profiles: Iterable[str],
        runtime_adapters: Iterable[str] = (),
        workspace: WorkspaceCapabilitySnapshot | None = None,
        completion_contracts: Iterable[str] = (),
    ) -> CapabilitySnapshot:
        normalized_runtimes = tuple(sorted(set(runtimes)))
        normalized_sandboxes = tuple(sorted(set(sandbox_profiles)))
        normalized_adapters = tuple(sorted(set(runtime_adapters)))
        completion = tuple(sorted(set(completion_contracts)))
        if len(normalized_adapters) > 64 or any(
            ref not in RUNTIME_ADAPTER_REFS for ref in normalized_adapters
        ):
            raise CapabilityDiscoveryError("invalid RuntimeAdapter capability snapshot")
        if not normalized_runtimes:
            raise CapabilityDiscoveryError("no usable WorkerRuntime capability")
        if not normalized_sandboxes:
            raise CapabilityDiscoveryError("no usable SandboxProfile capability")
        discovered = tuple(sorted(set(allocation_toolsets)))
        if any(ref != MCP_TOOLSET or ref in toolsets for ref in discovered):
            raise CapabilityDiscoveryError("invalid allocation discovery capability")
        normalized_toolsets: list[ToolsetCapabilitySnapshot] = [
            ToolsetCapabilitySnapshot(ref=ref, tools=(), allocation_discovery=True)
            for ref in discovered
        ]
        for ref in sorted(toolsets):
            tools = tuple(sorted(set(toolsets[ref])))
            if tools:
                normalized_toolsets.append(ToolsetCapabilitySnapshot(ref=ref, tools=tools))
        # The Server permanently rejects a registration whose Toolset
        # capabilities Operations could not show, so such a snapshot stops
        # startup instead of retrying registration.
        try:
            for capability in normalized_toolsets:
                ToolsetCapability(
                    ref=capability.ref,
                    tools=list(capability.tools),
                    allocation_discovery=capability.allocation_discovery,
                )
        except ValidationError:
            raise CapabilityDiscoveryError("invalid Toolset capability snapshot") from None
        return cls(
            runtimes=normalized_runtimes,
            toolsets=tuple(sorted(normalized_toolsets, key=lambda value: value.ref)),
            sandbox_profiles=normalized_sandboxes,
            runtime_adapters=normalized_adapters,
            workspace=workspace,
            completion_contracts=completion,
        )

    def wire_toolsets(self) -> list[ToolsetCapability]:
        return [
            ToolsetCapability(
                ref=capability.ref,
                tools=list(capability.tools),
                allocation_discovery=capability.allocation_discovery,
            )
            for capability in self.toolsets
        ]

    def supports_runtime(self, ref: str) -> bool:
        return ref in self.runtimes

    def supports_sandbox(self, ref: str) -> bool:
        return ref in self.sandbox_profiles

    def has_toolset(self, ref: str) -> bool:
        return any(capability.ref == ref for capability in self.toolsets)

    def supports_tools(self, ref: str, tools: Iterable[str]) -> bool:
        exact = list(tools)
        selected = set(exact)
        for capability in self.toolsets:
            if capability.ref == ref:
                if capability.allocation_discovery:
                    try:
                        validate_mcp_tool_selection("mcp", "1", exact)
                    except ValueError:
                        return False
                    return ref == MCP_TOOLSET
                return ref != MCP_TOOLSET and selected <= set(capability.tools)
        return False

    def supports_runtime_adapters(self, refs: Iterable[str]) -> bool:
        return set(refs) <= set(self.runtime_adapters)

    def supports_workspace_mode(self, mode: str) -> bool:
        return self.workspace is not None and mode in self.workspace.modes


async def discover_capabilities(
    factories: FactoryRegistry,
    *,
    per_factory_timeout_seconds: float = DEFAULT_FACTORY_PROBE_TIMEOUT_SECONDS,
    total_timeout_seconds: float | None = None,
    podman_timeout_seconds: float = PROBE_TIMEOUT_SECONDS,
) -> CapabilitySnapshot:
    """Probe enabled factories once and return their normalized positive set."""

    if total_timeout_seconds is None:
        total_timeout_seconds = (
            PODMAN_TOTAL_PROBE_TIMEOUT_SECONDS
            if factories.execution_lifecycle is not None
            else DEFAULT_TOTAL_PROBE_TIMEOUT_SECONDS
        )
    if any(
        not math.isfinite(value) or value <= 0
        for value in (per_factory_timeout_seconds, total_timeout_seconds, podman_timeout_seconds)
    ):
        raise ValueError("capability probe timeouts must be positive")

    runtimes: list[str] = []
    toolsets: dict[str, frozenset[str]] = {}
    allocation_toolsets: list[str] = []
    sandboxes: list[str] = []
    runtime_adapters: list[str] = []
    workspace: WorkspaceCapabilitySnapshot | None = None
    # Consumers compare absolute deadlines with time.monotonic().
    deadline = time.monotonic() + total_timeout_seconds

    # This is a startup gate, not an optional capability probe: failure must
    # prevent workspace-provider initialization and its orphan deletion.
    if factories.execution_lifecycle is not None:
        await factories.execution_lifecycle.recover(deadline=deadline)

    for ref, factory in sorted(factories.worker_runtimes.items()):
        result = await _probe_one(
            "runtime", ref, factory.probe, deadline, per_factory_timeout_seconds
        )
        if result is True:
            runtimes.append(ref)

    for ref, factory in sorted(factories.sandbox_profiles.items()):
        if ref in PODMAN_PROFILES:
            continue  # requires the real local workspace probe first
        result = await _probe_one(
            "sandbox", ref, factory.probe, deadline, per_factory_timeout_seconds
        )
        if result is True:
            sandboxes.append(ref)

    if factories.workspace_provider is not None:
        result = await _probe_one(
            "workspace",
            "workspace-storage",
            factories.workspace_provider.probe,
            deadline,
            per_factory_timeout_seconds,
        )
        if result is True:
            workspace = factories.workspace_provider.capability

    if (
        factories.execution_lifecycle is not None
        and workspace is not None
        and workspace.storage == "local"
        and "direct" in workspace.modes
    ):
        await _probe_podman(factories, deadline, podman_timeout_seconds)
        factory = factories.sandbox_profiles.get(PODMAN_PROFILE)
        if factory is not None and factories.execution_lifecycle.probe_available:
            result = await _probe_one(
                "sandbox", PODMAN_PROFILE, factory.probe, deadline, per_factory_timeout_seconds
            )
            if result is True:
                sandboxes.append(PODMAN_PROFILE)
        # The networked profile reads the network probe that _probe_podman runs
        # after the isolated one (EXE-R124) and shares its execution channel.
        factory = factories.sandbox_profiles.get(PODMAN_NETWORK_PROFILE)
        if factory is not None and PODMAN_PROFILE in sandboxes:
            result = await _probe_one(
                "sandbox",
                PODMAN_NETWORK_PROFILE,
                factory.probe,
                deadline,
                per_factory_timeout_seconds,
            )
            if result is True:
                sandboxes.append(PODMAN_NETWORK_PROFILE)

    for ref, factory in sorted(factories.toolsets.items()):
        if ref == EXECUTION_TOOLSET and PODMAN_PROFILE not in sandboxes:
            continue
        if getattr(factory, "requires_workspace", False) and workspace is None:
            continue
        result = await _probe_one(
            "toolset",
            ref,
            partial(_probe_mcp_factory, factory) if ref == MCP_TOOLSET else factory.probe,
            deadline,
            per_factory_timeout_seconds,
        )
        if ref == MCP_TOOLSET:
            if result == "allocation" and not factory.exported_tools:
                allocation_toolsets.append(ref)
            continue
        if not isinstance(result, (set, frozenset)):
            continue
        available = frozenset(result)
        if not available or not available <= factory.exported_tools:
            if available:
                _log_probe(ref, "toolset", "invalid_result", 0)
            continue
        toolsets[ref] = available

    for ref, factory in sorted(factories.runtime_adapters.items()):
        result = await _probe_one(
            "runtime_adapter", ref, factory.probe, deadline, per_factory_timeout_seconds
        )
        if result is True:
            runtime_adapters.append(ref)

    target_factory = factories.http_transport_factory
    if target_factory is not None:
        result = await _probe_one(
            "runtime_adapter",
            target_factory.ref,
            target_factory.probe,
            deadline,
            per_factory_timeout_seconds,
        )
        if result is True:
            runtime_adapters.append(target_factory.ref)

    if PODMAN_PROFILE in sandboxes and (
        EXECUTION_TOOLSET not in toolsets or not factories.execution_lifecycle.probe_available
    ):
        sandboxes[:] = [ref for ref in sandboxes if ref not in PODMAN_PROFILES]
        toolsets.pop(EXECUTION_TOOLSET, None)

    # AWC-R24: advertise the contract only when a probed WorkerRuntime
    # implements it and audit-results@2 exposes every tool it collects through.
    # Allocation validation reads the same flag for the selected runtime.
    completes = (
        any(
            getattr(factories.worker_runtimes[ref], "supports_worker_completion", False)
            for ref in runtimes
        )
        and toolsets.get("audit-results@2", frozenset()) >= AUDIT_COMPLETION_TOOLS
    )

    return CapabilitySnapshot.create(
        runtimes=runtimes,
        toolsets=toolsets,
        allocation_toolsets=allocation_toolsets,
        sandbox_profiles=sandboxes,
        runtime_adapters=runtime_adapters,
        workspace=workspace,
        completion_contracts=("audit-check-results@1",) if completes else (),
    )


async def _probe_podman(factories, deadline, timeout):
    end = min(deadline, time.monotonic() + timeout)
    if end - time.monotonic() <= PROBE_CLEANUP_SECONDS:
        _log_probe(PODMAN_PROFILE, "sandbox", "total_timeout", 0)
        return
    lifecycle, provider = factories.execution_lifecycle, factories.workspace_provider
    started = time.monotonic()
    try:
        async with asyncio.timeout(end - started):
            try:
                storage = await provider.create("podman-capability-probe", podman=True)
            except VolumeUnavailable:
                # No container has started. Leave unrelated profiles available.
                _log_probe(
                    PODMAN_PROFILE, "sandbox", "resources", _duration_ms(started, time.monotonic())
                )
                return
            root = Path(storage.root) / "run_workdir"
            await asyncio.to_thread(root.mkdir, mode=0o700)
            result = await lifecycle.probe(root, deadline=end)
            # The only receipt authorizing bind deletion, including negative
            # capabilities. Cancellation/uncertainty deliberately retains it.
            await provider.cleanup(storage)
    except asyncio.CancelledError:
        lifecycle.reject_probe()
        raise
    except Exception:
        lifecycle.reject_probe()
        raise CapabilityDiscoveryError("Podman probe cleanup is unconfirmed") from None
    _log_probe(
        PODMAN_PROFILE,
        "sandbox",
        "available" if result["available"] else result["failure"],
        _duration_ms(started, time.monotonic()),
    )
    if result["available"]:
        logger.info(
            "Runtime Podman effective policy verified",
            extra=getattr(lifecycle, "probe_diagnostics", {}),
        )


async def _probe_one(
    kind: str,
    ref: str,
    probe: object,
    deadline: float,
    per_factory_timeout_seconds: float,
) -> object | None:
    started = time.monotonic()
    remaining = deadline - started
    if remaining <= 0:
        _log_probe(ref, kind, "total_timeout", 0)
        return None
    timeout = min(per_factory_timeout_seconds, remaining)
    try:
        result = await asyncio.wait_for(probe(), timeout=timeout)  # type: ignore[operator]
    except TimeoutError:
        _log_probe(ref, kind, "timeout", _duration_ms(started, time.monotonic()))
        return None
    except asyncio.CancelledError:
        raise
    except Exception:
        _log_probe(ref, kind, "failed", _duration_ms(started, time.monotonic()))
        return None
    _log_probe(
        ref,
        kind,
        "available" if _probe_positive(kind, result, ref) else "unavailable",
        _duration_ms(started, time.monotonic()),
    )
    return result


def _probe_positive(kind: str, result: object, ref: str) -> bool:
    # Mirrors what discover_capabilities accepts: toolsets advertise a non-empty
    # tool set, every other factory kind exactly True.
    if kind == "toolset":
        return result == "allocation" or (isinstance(result, (set, frozenset)) and bool(result))
    return result is True


def _duration_ms(started: float, finished: float) -> int:
    return max(0, min(int((finished - started) * 1000), 2_147_483_647))


def _log_probe(ref: str, kind: str, outcome: str, duration_ms: int) -> None:
    logger.info(
        "Runtime capability probe %s",
        outcome,
        extra={
            "capabilityRef": ref,
            "capabilityKind": kind,
            "probeOutcome": outcome,
            "durationMs": duration_ms,
        },
    )


def _mcp_sdk_available() -> bool:
    try:
        from importlib.metadata import version

        from mcp import ClientSession
        from mcp.client.streamable_http import streamable_http_client

        return (
            version("mcp") == "1.30.0"
            and callable(ClientSession)
            and callable(streamable_http_client)
        )
    except (ImportError, OSError):
        return False


async def _probe_mcp_factory(factory):
    if not callable(getattr(factory, "create_selected", None)):
        return frozenset()
    if not await to_thread_until_done(_mcp_sdk_available, name="mcp-local-sdk-probe"):
        return frozenset()
    return await factory.probe()
