"""Allocation engine owner, run only in the independent host owner process.

No workspace deletion happens here. This owner survives Runtime socket EOF,
joins in-flight engine operations and retains its service flock until exact
container removal is confirmed. The kernel guardian remains independent too.
"""

from __future__ import annotations

import asyncio
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

from contractor_runtime.contracts.registration import MAX_ALLOCATION_SLOTS
from contractor_runtime.core.async_tasks import join_owned_tasks
from contractor_runtime.sandbox.contracts import (
    ExecutionRequest,
    ExecutionResult,
    ExecutionStatus,
    SandboxContractError,
    SandboxErrorCode,
    SandboxIdentity,
    valid_session_id,
)
from contractor_runtime.sandbox.podman.command import PodmanCommand
from contractor_runtime.sandbox.podman.engine import PodmanEngine
from contractor_runtime.sandbox.podman.guardian import CgroupFence
from contractor_runtime.sandbox.podman.ownership import open_directory
from contractor_runtime.sandbox.podman.probe import PodmanProbe
from contractor_runtime.sandbox.podman.settings import PodmanSettings
from contractor_runtime.sandbox.podman.supervisor import CompletionGate, GuardianClient, open_fence


@dataclass(repr=False)
class Entry:
    allocation_id: str
    root: Path
    network: str = "none"
    pin: str | None = None
    identity: SandboxIdentity | None = None
    guardian: GuardianClient | None = None
    fence: CgroupFence | None = None
    rejected: bool = False
    prepared: bool = False
    # Retire only the timed-out generation. Revocation of the allocation
    # itself is permanent, even while the old guardian is being closed.
    retiring: bool = False
    stopped: bool = False
    session: tuple[str, PodmanCommand] | None = None
    # Set with ``rejected``; aborts an in-flight command without waiting for
    # its deadline (lease loss, reject or Runtime EOF).
    revoked: asyncio.Event = field(default_factory=asyncio.Event)

    def __post_init__(self) -> None:
        if self.rejected:
            self.revoked.set()


class LifecycleBackend:
    def __init__(
        self, settings: PodmanSettings, *, engine=None, attach=None, commands=None
    ) -> None:
        self.settings = settings
        self.engine = engine if engine is not None else PodmanEngine(settings)
        self.attach = attach or self._attach
        self.commands = commands if commands is not None else PodmanCommand(settings)
        self.entries: dict[str, Entry] = {}
        self.opened = False
        self.recovered = False
        self.closed = False
        self.lost = False
        self.lease = 0.0
        self.probe_test: PodmanProbe | None = None
        self._rejected: dict[str, None] = {}
        self.verified_images: set[tuple[str, str]] = set()
        self.image_probe: PodmanProbe | None = None

    def pulse(self, lease: float | None) -> None:
        # This deadline belongs to the Runtime, not this surviving process.
        # The owner may not manufacture liveness by renewing itself forever.
        self.lease = min(lease, time.monotonic() + 3) if lease is not None else 0.0
        if self.lease <= time.monotonic():
            for allocation_id in self.entries:
                self.reject(allocation_id)

    def reject(self, allocation_id: str) -> None:
        # One serialized lifecycle RPC can be in flight. Keep recent preflight
        # rejects bounded; completed allocations must not exhaust the service.
        self._rejected[allocation_id] = None
        if len(self._rejected) > 1024:
            del self._rejected[next(iter(self._rejected))]
        entry = self.entries.get(allocation_id)
        if entry is not None:
            entry.rejected = True
            entry.revoked.set()
            if entry.guardian is not None:
                entry.guardian.disconnect()

    def disconnect(self) -> None:
        self.lost = True
        if self.image_probe is not None:
            for guardian in self.image_probe.guardians:
                guardian.disconnect()
        if self.probe_test is not None:
            for guardian in self.probe_test.guardians:
                guardian.disconnect()
        for allocation_id in self.entries:
            self.reject(allocation_id)

    async def renew(self) -> None:
        async def renew_entry(entry):
            guardian = entry.guardian
            if entry.rejected or entry.retiring or guardian is None:
                return
            try:
                await guardian.request(
                    "renew", lease=self.lease, deadline=min(self.lease, time.monotonic() + 1)
                )
            except (Exception, asyncio.CancelledError):
                if not entry.retiring and entry.guardian is guardian:
                    self.reject(entry.allocation_id)

        await asyncio.gather(*(renew_entry(entry) for entry in tuple(self.entries.values())))

    async def recover(self, *, deadline: float) -> None:
        if self.recovered:
            return
        await self.engine.open(deadline=deadline)
        self.opened = True
        for identity in await self.engine.discover(deadline=deadline):
            await self.engine.remove(identity, deadline=deadline)
        self.recovered = True

    async def probe(self, root: Path, *, deadline: float, network: str = "none") -> dict:
        if not self.recovered or self.closed or self.lost or self.entries:
            raise SandboxContractError(SandboxErrorCode.UNAVAILABLE)
        if self.probe_test is not None:
            raise SandboxContractError(SandboxErrorCode.CLEANUP_FAILED)
        self.settings.validate_network(network)
        self.probe_test = PodmanProbe(self.engine, self.settings, network=network)
        result = await self.probe_test.run(root, deadline=deadline)
        self.probe_test = None  # only a confirmed cleanup releases ownership
        return result

    async def verify_image(self, root: Path, pin: str, *, deadline: float, network: str) -> dict:
        if not self.recovered or self.closed or self.lost or self.image_probe is not None:
            raise SandboxContractError(SandboxErrorCode.UNAVAILABLE)
        self.settings.validate_network(network)
        self.settings.image_for(pin)
        self.verified_images.discard((pin, network))
        self.image_probe = PodmanProbe(self.engine, self.settings, network=network, pin=pin)
        result = await self.image_probe.run(root, deadline=deadline)
        self.image_probe = None
        if result["available"]:
            self.verified_images.add((pin, network))
        return result

    def _active(self, entry: Entry) -> bool:
        return not self.lost and not entry.rejected and time.monotonic() < self.lease

    def _live(self, entry: Entry) -> None:
        if not self._active(entry):
            raise SandboxContractError(SandboxErrorCode.UNAVAILABLE)

    async def prepare(
        self,
        allocation_id: str,
        root: Path,
        *,
        deadline: float,
        network: str = "none",
        pin: str | None = None,
    ) -> SandboxIdentity:
        if not self.recovered or self.closed or self.probe_test is not None:
            raise SandboxContractError(SandboxErrorCode.UNAVAILABLE)
        self.settings.validate_network(network)
        if pin is not None:
            if (pin, network) not in self.verified_images:
                raise SandboxContractError(SandboxErrorCode.INCOMPATIBLE)
            await self.engine.probe_prerequisites(deadline=deadline, pin=pin)
        entry = self.entries.get(allocation_id)
        if entry is None:
            if len(self.entries) >= MAX_ALLOCATION_SLOTS:
                raise SandboxContractError(SandboxErrorCode.UNAVAILABLE)
            entry = Entry(
                allocation_id,
                root,
                network=network,
                pin=pin,
                rejected=allocation_id in self._rejected,
            )
            self.entries[allocation_id] = entry  # own even an uncertain create before invoking CLI
        if (
            entry.allocation_id != allocation_id
            or entry.root != root
            or entry.network != network
            or entry.pin != pin
        ):
            raise SandboxContractError(SandboxErrorCode.INCOMPATIBLE)
        self._live(entry)
        if entry.retiring:
            if not entry.stopped:
                raise SandboxContractError(SandboxErrorCode.CLEANUP_FAILED)
            await self._remove_container(entry, deadline=deadline)
            self._live(entry)
            entry.stopped = False
            entry.retiring = False
        if entry.prepared:
            if not (entry.identity is not None):
                raise RuntimeError("Expected entry.identity is not None")
            state = await self.engine.inspect(entry.identity, deadline=deadline)
            if state is None or not state.running or state.status != "running":
                self.reject(allocation_id)
                raise SandboxContractError(SandboxErrorCode.UNAVAILABLE)
            return entry.identity
        try:
            entry.identity = await self.engine.create(
                allocation_id,
                root,
                deadline=deadline,
                network=network,
                **({"pin": pin} if pin else {}),
            )
            self._live(entry)
            await self.engine.start(entry.identity, deadline=deadline)
            self._live(entry)
            entry.fence, entry.guardian = await self.attach(
                entry.identity, min(deadline, self.lease)
            )
            self._live(entry)
            await entry.guardian.request("check", deadline=min(deadline, self.lease))
            entry.prepared = True
            return entry.identity
        except BaseException:
            self.reject(allocation_id)
            raise

    async def _attach(self, identity: SandboxIdentity, deadline: float):
        state = await self.engine.supervisor_state(identity, deadline=deadline)
        fence = await asyncio.to_thread(open_fence, identity.container_id, state)
        try:
            guardian = await GuardianClient.start(fence, lease=min(deadline, self.lease))
        except BaseException:
            os.close(fence.directory)
            os.close(fence.pidfd)
            raise
        return fence, guardian

    def interact(self, allocation_id: str, request: ExecutionRequest) -> ExecutionResult | None:
        # The allocation lane still owns the launch. A control message may
        # arrive before attach or while it is being revoked. In either case
        # only that lane can report the terminal result.
        entry = self.entries.get(allocation_id)
        if entry is None or entry.session is None or not self._active(entry):
            return None
        session_id, command = entry.session
        if session_id != request.session_id:
            raise SandboxContractError(SandboxErrorCode.INVALID_COMMAND)
        return command.interact(request)

    async def execute(
        self,
        allocation_id: str,
        request: ExecutionRequest,
        *,
        deadline: float,
        session_id: str = "",
    ) -> ExecutionResult:
        entry = self.entries.get(allocation_id)
        if entry is None or entry.allocation_id != allocation_id or not entry.prepared:
            raise SandboxContractError(SandboxErrorCode.UNAVAILABLE)
        self._live(entry)
        started = time.monotonic()
        # The confirmed lease is renewed while the command runs, so it is not a
        # command deadline. Its loss revokes the entry, which aborts the launch.
        deadline = min(deadline, started + self.settings.command_max_seconds)

        # No previous command can still write: its completion check and the
        # Runtime workspace guard precede this RPC. Reject all cwd symlinks.
        def validate_cwd():
            try:
                descriptor = open_directory(entry.root / request.cwd)
                os.close(descriptor)
            except (OSError, ValueError):
                raise SandboxContractError(SandboxErrorCode.INVALID_CWD) from None

        await asyncio.to_thread(validate_cwd)
        interactive = None
        if entry.session is not None:
            raise SandboxContractError(SandboxErrorCode.INVALID_COMMAND)
        if request.action == "start" and valid_session_id(session_id):
            interactive = PodmanCommand(self.settings, interactive=True)
            entry.session = session_id, interactive
        elif request.action != "run" or session_id:
            raise SandboxContractError(SandboxErrorCode.INVALID_COMMAND)
        try:
            if not (entry.identity is not None and entry.guardian is not None):
                raise RuntimeError(
                    "Expected entry.identity is not None and entry.guardian is not None"
                )
            await entry.guardian.request("check", deadline=min(deadline, self.lease))
            self._live(entry)
            reserve = min(
                self.settings.command_cleanup_reserve_seconds,
                max(0, deadline - time.monotonic()) / 2,
            )
            capture = await self.engine.execute(
                entry.identity,
                request,
                deadline=deadline,
                launch_deadline=deadline - reserve,
                transport=interactive or self.commands,
                revoked=entry.revoked,
            )
            if capture.error is None:
                result = ExecutionResult(
                    ExecutionStatus.COMPLETED,
                    capture.exit_code,
                    capture.stdout.decode("utf-8", errors="replace"),
                    capture.stderr.decode("utf-8", errors="replace"),
                    capture.stdout_bytes > len(capture.stdout),
                    capture.stderr_bytes > len(capture.stderr),
                    max(0, int((time.monotonic() - started) * 1000)),
                    stdout_bytes=capture.stdout_bytes,
                    stderr_bytes=capture.stderr_bytes,
                )
                await CompletionGate(self.engine, entry.identity, entry.guardian).confirm(
                    result, deadline=deadline
                )
                self._live(entry)
                return result
            error = capture.error
            if error == SandboxErrorCode.TIMEOUT:
                # Only the transport's own command timer can enter this path.
                # A lost lease, client timeout or ambiguous stop stays fatal.
                self._live(entry)
                entry.retiring = True
                entry.prepared = False
                entry.guardian.disconnect()
                await self._stop_container(entry, deadline=deadline)
                self._live(entry)
            else:
                await self.stop(allocation_id, deadline=deadline)
            if (
                interactive is not None
                and interactive.stopping
                and error == SandboxErrorCode.UNAVAILABLE
            ):
                # An explicit hard stop has no program exit status. Only the
                # confirmed container stop above authorizes this observation.
                status = ExecutionStatus.STOPPED
                error = None
            else:
                status = {
                    SandboxErrorCode.TIMEOUT: ExecutionStatus.TIMED_OUT,
                    SandboxErrorCode.OUTPUT_LIMIT: ExecutionStatus.OUTPUT_LIMIT_EXCEEDED,
                }.get(error, ExecutionStatus.FAILED)
            return ExecutionResult(
                status,
                None,
                capture.stdout.decode("utf-8", errors="replace"),
                capture.stderr.decode("utf-8", errors="replace"),
                capture.stdout_bytes > len(capture.stdout),
                capture.stderr_bytes > len(capture.stderr),
                max(0, int((time.monotonic() - started) * 1000)),
                error,
                capture.stdout_bytes,
                capture.stderr_bytes,
            )
        except BaseException:
            self.reject(allocation_id)
            await self.stop(allocation_id, deadline=deadline)
            raise
        finally:
            entry.session = None

    async def stop(self, allocation_id: str, *, deadline: float) -> None:
        self.reject(allocation_id)
        entry = self.entries.get(allocation_id)
        if entry is None or entry.allocation_id != allocation_id:
            raise SandboxContractError(SandboxErrorCode.INCOMPATIBLE)
        await self._stop_container(entry, deadline=deadline)

    async def _stop_container(self, entry: Entry, *, deadline: float) -> None:
        if entry.stopped:
            return
        allocation_id = entry.allocation_id
        if entry.identity is not None:
            await self.engine.stop(entry.identity, deadline=deadline)
        # Discovery serializes after an uncertain engine operation, including
        # late create. An absent uncertain attempt still fences engine.close().
        identities = await self.engine.discover(deadline=deadline, allocation_id=allocation_id)
        for identity in identities:
            if identity.allocation_id == allocation_id:
                await self.engine.stop(identity, deadline=deadline)
                if entry.identity is None:
                    entry.identity = identity
        if entry.fence is not None and not await asyncio.to_thread(entry.fence.empty):
            raise SandboxContractError(SandboxErrorCode.CLEANUP_FAILED)
        entry.stopped = True

    async def remove(self, allocation_id: str, *, deadline: float) -> None:
        entry = self.entries.get(allocation_id)
        if entry is None:
            return
        await self.stop(allocation_id, deadline=deadline)
        await self._remove_container(entry, deadline=deadline)
        del self.entries[allocation_id]

    async def _remove_container(self, entry: Entry, *, deadline: float) -> None:
        allocation_id = entry.allocation_id
        if entry.identity is not None:
            await self.engine.remove(entry.identity, deadline=deadline)
        identities = await self.engine.discover(deadline=deadline, allocation_id=allocation_id)
        for identity in identities:
            if identity.allocation_id == allocation_id:
                await self.engine.remove(identity, deadline=deadline)
        # The engine must explicitly confirm this attempt no longer exists;
        # discovery absence alone cannot forgive a lost create response.
        await self.engine.confirm_removed(allocation_id, deadline=deadline)
        if entry.guardian is not None:
            await entry.guardian.close()
        if entry.fence is not None:
            os.close(entry.fence.directory)
            os.close(entry.fence.pidfd)
        entry.fence = None
        entry.guardian = None
        entry.identity = None

    async def close(self, *, deadline: float) -> None:
        if self.closed:
            return
        self.disconnect()
        await join_owned_tasks(
            *(
                self.remove(allocation_id, deadline=deadline)
                for allocation_id in tuple(self.entries)
            )
        )
        for identity in await self.engine.discover(deadline=deadline):
            await self.engine.remove(identity, deadline=deadline)
        if self.probe_test is not None:
            await self.probe_test._cleanup(deadline)
            self.probe_test = None
        if self.image_probe is not None:
            await self.image_probe._cleanup(deadline)
            self.image_probe = None
        await self.engine.close(deadline=deadline)
        self.closed = True
