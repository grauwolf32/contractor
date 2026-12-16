"""Private allocation lifecycle hooks, separate from scratch and tool execution."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from contractor_runtime.sandbox.contracts import SandboxErrorCode, SandboxExecutor

if TYPE_CHECKING:
    from contractor_runtime.projectfs import DirectWorkspaceSession
    from contractor_runtime.sandbox.podman.settings import PodmanSettings


class PreparedExecution(Protocol):
    @property
    def executor(self) -> SandboxExecutor: ...

    def bind_failure(self, callback: Callable[[SandboxErrorCode], None]) -> None: ...

    def reject(self) -> None: ...

    async def prepare(self, *, deadline: datetime) -> None: ...

    async def stop(self, *, deadline: datetime) -> None: ...

    async def remove(self, *, deadline: datetime) -> None: ...


class ExecutionLifecycle(Protocol):
    @property
    def probe_available(self) -> bool: ...

    @property
    def network_probe_available(self) -> bool: ...

    @property
    def settings(self) -> PodmanSettings:
        """Immutable operator policy; selected tools advertise its limits."""
        ...

    async def probe(self, root: Path, *, deadline: float) -> dict: ...

    async def verify_image(self, root: Path, pin: str, network: str, deadline: float) -> bool: ...

    def reject_probe(self) -> None: ...

    async def recover(self, *, deadline: float) -> None: ...

    async def prepare_root(self, root: Path) -> None: ...

    def allocate(
        self,
        allocation_id: str,
        workspace: DirectWorkspaceSession,
        *,
        sandbox_profile: str = "podman@1",
        pin: str | None = None,
    ) -> PreparedExecution: ...

    async def close(self, *, deadline: float) -> None: ...
