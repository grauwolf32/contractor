"""One bounded image worker for startup preload and subsequent heartbeat demand."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from pathlib import Path

from contractor_runtime.contracts.registration import SandboxImage
from contractor_runtime.core.async_tasks import join_owned_task
from contractor_runtime.projectfs.provider import VolumeUnavailable
from contractor_runtime.sandbox.contracts import SandboxContractError
from contractor_runtime.sandbox.podman.engine import PodmanEngine, has_supervisor, matches_pin
from contractor_runtime.sandbox.podman.image_fetch import (
    ImageFailure,
    Transfer,
    fetch,
    staging_directory,
)
from contractor_runtime.sandbox.podman.io import LocalPodmanCLI, remaining
from contractor_runtime.sandbox.podman.ownership import (
    OwnerLockHeldError,
    ServiceOwnerLock,
    check_capacity,
    open_directory,
)
from contractor_runtime.sandbox.podman.probe import PROBE_TIMEOUT_SECONDS
from contractor_runtime.sandbox.podman.settings import NETWORKED_MODE, Image, ImagePolicy
from contractor_runtime.threads import to_thread_until_done

logger = logging.getLogger(__name__)


def _space(root: Path, policy: ImagePolicy, required: int) -> None:
    fd = open_directory(root)
    try:
        check_capacity(fd, policy.quota_bytes)
        info = os.fstatvfs(fd)
        if info.f_bavail * info.f_frsize < policy.reserve_bytes + required:
            raise ImageFailure("storage")
    finally:
        os.close(fd)


class ImageCache:
    def __init__(self, lifecycle, provider, policy: ImagePolicy, *, cli=None, transport=None):
        self.lifecycle = lifecycle
        self.provider = provider
        self.policy = policy
        self.images = {item.pin: item for item in policy.images}
        self.states = dict.fromkeys(self.images, "cold")
        self.cli = cli or LocalPodmanCLI()
        self.transport = transport
        self.lock = ServiceOwnerLock(
            Path(f"/run/user/{os.getuid()}/contractor-podman-fetch"), "store"
        )
        self.requested = set()
        self.preload = {item.pin for item in policy.images if item.preload}
        self.tasks = {}
        self.serial = asyncio.Lock()
        self.check = None
        self.closed = False
        self.retry_after = {}

    def snapshot(self):
        return [SandboxImage(pin=p, state=self.states[p]) for p in sorted(self.images)]

    def reconcile(self, requested):
        # The Server sends the union of live waiters. Never cancel a preload
        # just because no Stage requested its contents yet.
        if self.closed:
            return
        self.requested = set(requested).intersection(self.images)
        for pin, at in list(self.retry_after.items()):
            if pin not in self.requested and time.monotonic() >= at:
                self.states[pin] = "cold"
                del self.retry_after[pin]
        wanted = self.requested | self.preload
        for pin, task in self.tasks.items():
            if pin not in wanted and not task.cancelling():
                task.cancel()
        # Policy order lets an operator warm a small common environment first.
        for pin in self.images:
            if pin not in wanted:
                continue
            if pin not in self.tasks and self.states[pin] == "cold":
                self.states[pin] = "fetching"
                task = asyncio.create_task(self._run(self.images[pin]))
                self.tasks[pin] = task
                task.add_done_callback(lambda t, p=pin: self._finished(p, t))
        if self.check is None or self.check.done():
            self.check = asyncio.create_task(self._refresh())

    def _finished(self, pin, task):
        self.tasks.pop(pin, None)
        self.preload.discard(pin)
        if task.cancelled():
            self.states[pin] = "cold"
        elif task.exception():
            self.states[pin] = "incompatible"

    async def close(self):
        self.closed = True
        tasks = list(self.tasks.values())
        if self.check is not None:
            tasks.append(self.check)
        for task in tasks:
            if not task.cancelling():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _refresh(self):
        for pin, image in self.images.items():
            if self.states[pin] in {"ready", "offline"}:
                try:
                    if not await self._present(image, time.monotonic() + 5):
                        self.states[pin] = "cold"
                except Exception:
                    self.states[pin] = "cold"

    async def _present(self, image: Image, deadline: float) -> bool:
        result = await self.cli.run(("image", "exists", image.image), deadline=deadline)
        if result.returncode == 1:
            return False
        if result.returncode:
            raise ImageFailure("storage")
        entries = PodmanEngine._json(
            await self.cli.run(("image", "inspect", image.image), deadline=deadline)
        )
        if not isinstance(entries, list) or len(entries) != 1:
            raise ImageFailure("incompatible")
        data = entries[0]
        if not matches_pin(data, image.pin) or not has_supervisor(data.get("Config", {})):
            raise ImageFailure("incompatible")
        size = data.get("Size")
        if type(size) is not int or not 0 < size <= image.expanded_bytes:
            raise ImageFailure("storage")
        return True

    async def _resolve(self, image, deadline, transfer):
        try:
            while True:
                try:
                    await to_thread_until_done(self.lock.acquire, name="sandbox-store-lock")
                    break
                except OwnerLockHeldError:
                    await asyncio.sleep(min(remaining(deadline), 0.25))
            result = await self.cli.run(("info", "--format=json"), deadline=deadline)
            root = Path(PodmanEngine._json(result)["store"]["graphRoot"])
            # A fully provisioned node needs no OCI scratch directory.
            present = await self._present(image, deadline)
            if present and not await to_thread_until_done(
                (root / ".contractor-sandbox-v1").exists, name="sandbox-staging-check"
            ):
                await to_thread_until_done(_space, root, self.policy, 0, name="sandbox-store-space")
                return
            staging = await to_thread_until_done(
                staging_directory, root, name="sandbox-interrupted-fetch"
            )
            await to_thread_until_done(_space, root, self.policy, 0, name="sandbox-store-space")
            if present:
                return
            transfer.cold = True
            await to_thread_until_done(
                _space,
                root,
                self.policy,
                image.compressed_bytes + image.expanded_bytes,
                name="sandbox-fetch-space",
            )
            try:
                await fetch(
                    image, staging, deadline, transfer, self._present, transport=self.transport
                )
            except (ImageFailure, SandboxContractError):
                if not await self._present(image, deadline):
                    raise
            if not await self._present(image, deadline):
                raise ImageFailure("incompatible")
            await to_thread_until_done(_space, root, self.policy, 0, name="sandbox-import-space")
        finally:
            self.lock.release()

    async def _volume(self, deadline):
        while True:
            try:
                return await self.provider.create("sandbox-image-probe", podman=True)
            except VolumeUnavailable:
                await asyncio.sleep(min(remaining(deadline), 0.5))

    async def _probe(self, image, deadline, storage):
        root = Path(storage.root) / "run_workdir"
        try:
            await to_thread_until_done(
                lambda: root.mkdir(mode=0o700), name="sandbox-probe-workspace"
            )
        except BaseException:
            await self.provider.cleanup(storage)
            raise
        # Only a settled owner RPC authorizes deleting a mounted probe directory.
        state = "incompatible"
        for network in (
            ["none", NETWORKED_MODE] if self.lifecycle.network_probe_available else ["none"]
        ):
            if deadline - time.monotonic() < PROBE_TIMEOUT_SECONDS:
                await self.provider.cleanup(storage)
                raise ImageFailure("timeout")
            if not await self.lifecycle.verify_image(
                root, image.pin, network, time.monotonic() + PROBE_TIMEOUT_SECONDS
            ):
                break
            state = (
                "offline"
                if network == "none" and self.lifecycle.network_probe_available
                else "ready"
            )
        await self.provider.cleanup(storage)
        return state

    async def _run(self, image):
        started = time.monotonic()
        deadline = started + 600
        transfer = Transfer()
        state = "cold"
        try:
            async with asyncio.timeout_at(deadline), self.serial:
                await self._resolve(image, deadline, transfer)
                storage = await self._volume(deadline)
                probe = asyncio.create_task(self._probe(image, deadline, storage))
                if await join_owned_task(probe):
                    if not probe.cancelled():
                        probe.exception()
                    raise asyncio.CancelledError
                state = probe.result()
        except ImageFailure as error:
            state = error.state
        except TimeoutError:
            state = "timeout"
        except (OSError, SandboxContractError):
            state = "timeout" if time.monotonic() >= deadline else "storage"
        except Exception:
            state = "incompatible"
        finally:
            if state in {"timeout", "registry", "storage"}:
                self.retry_after[image.pin] = time.monotonic() + 60
            self.states[image.pin] = state
            logger.info(
                "Podman environment check",
                extra={
                    "podmanImageDigest": image.pin.split("@")[1],
                    "podmanImageState": state,
                    "podmanImageCache": "cold" if transfer.cold else "warm",
                    "podmanFetchBytes": transfer.received,
                    "durationMs": int((time.monotonic() - started) * 1000),
                },
            )
