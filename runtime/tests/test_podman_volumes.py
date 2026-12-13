"""Podman workspace volume admission, ownership and real kernel capacity."""

from __future__ import annotations

import asyncio
import hashlib
import os
import shlex
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from fakes.podman_lifecycle import owner
from platform_markers import linux_podman
from test_projectfs_storage import local_settings
from test_projectfs_zip import archive, workspace_inputs

from contractor_runtime.capabilities import discover_capabilities
from contractor_runtime.factories import built_in_factories
from contractor_runtime.projectfs import LocalWorkspaceProvider, hydrate_workspace
from contractor_runtime.projectfs.provider import VolumeUnavailable
from contractor_runtime.sandbox.contracts import ExecutionRequest, SandboxContractError
from contractor_runtime.sandbox.podman.lifecycle import PodmanLifecycle
from contractor_runtime.sandbox.podman.ownership import ContentPin, check_capacity
from contractor_runtime.sandbox.podman.settings import PodmanSettings
from contractor_runtime.sandbox.podman.volumes import WorkspaceVolumes


@pytest.mark.parametrize("blocks,flags", [(0, 0), (3, 0), (2, os.ST_RDONLY)])
def test_volume_checks_total_capacity_not_free_space(monkeypatch, blocks, flags):
    usage = SimpleNamespace(f_blocks=blocks, f_frsize=4096, f_flag=flags, f_bavail=1)
    monkeypatch.setattr(os, "fstatvfs", lambda _fd: usage)
    with pytest.raises(OSError):
        check_capacity(1, 8192)
    usage.f_blocks, usage.f_flag = 2, 0
    check_capacity(1, 8192)


def test_plain_directories_cannot_substitute_for_volumes(tmp_path):
    root = tmp_path / "podman-slot-1"
    root.mkdir(mode=0o700)
    volumes = WorkspaceVolumes(1 << 60, 1, "test")
    with pytest.raises(VolumeUnavailable):
        volumes.inspect(tmp_path)
    bind = root / "workspace-x" / "run_workdir"
    bind.mkdir(parents=True)
    with pytest.raises(SandboxContractError):
        ContentPin(bind, volumes.maximum)
    assert not list(root.glob(".contractor*"))


def mount_fixture(tmp_path, monkeypatch):
    devices = {}
    for number in (1, 2):
        slot = tmp_path / f"podman-slot-{number}"
        slot.mkdir(mode=0o700)
        devices[slot] = (slot.stat().st_dev + number, slot.stat().st_ino)
    monkeypatch.setattr(WorkspaceVolumes, "identity", lambda self, path: devices[path])
    return devices


def test_reject_aliased_slot_devices_before_cleanup(tmp_path, monkeypatch):
    devices = mount_fixture(tmp_path, monkeypatch)
    first, second = devices
    devices[second] = (devices[first][0], devices[second][1])
    with pytest.raises(VolumeUnavailable):
        WorkspaceVolumes(2 << 30, 2, "test").inspect(tmp_path)
    assert not list(first.iterdir())


def test_slots_are_exclusive_and_failed_cleanup_retains_the_slot(tmp_path, monkeypatch):
    async def scenario():
        devices = mount_fixture(tmp_path, monkeypatch)
        provider = LocalWorkspaceProvider(
            local_settings(tmp_path), volumes=WorkspaceVolumes(2 << 30, 2, "test")
        )
        first, second = await asyncio.gather(
            provider.create("one", podman=True), provider.create("two", podman=True)
        )
        volume = Path(first.root).parent
        assert volume != Path(second.root).parent
        ordinary = await provider.create("ordinary")
        assert Path(ordinary.root).parent == tmp_path
        await provider.cleanup(ordinary)
        actual = devices[volume]
        devices[volume] = (actual[0], actual[1] + 1)
        with pytest.raises(VolumeUnavailable):
            await provider.cleanup(first)
        with pytest.raises(VolumeUnavailable):
            await provider.create("full", podman=True)
        assert Path(first.root).exists()
        devices[volume] = actual
        await provider.cleanup(first)
        again = await provider.create("again", podman=True)
        assert Path(again.root).parent == volume and again.root != first.root
        await provider.cleanup(again)
        await provider.cleanup(second)

    asyncio.run(scenario())


@linux_podman
def test_missing_volume_withholds_both_profiles_only(tmp_path):
    async def scenario():
        async with owner(tmp_path, network_enabled=True) as fixture:
            fixture.lifecycle.settings = replace(fixture.settings, workspace_quota=True)
            factories = built_in_factories(
                tmp_path / "scratch",
                workspace_settings=local_settings(tmp_path / "project"),
                execution_lifecycle=fixture.lifecycle,
                allocation_slots=1,
            )
            result = await discover_capabilities(factories)
            assert result.workspace.storage == "local"
            assert "local-workdir@1" in result.sandbox_profiles
            assert not {"podman@1", "podman-network@1"}.intersection(result.sandbox_profiles)
            assert not result.supports_tools("code-execution@1", ["exec_command"])
            assert not fixture.lifecycle.probe_diagnostics
            assert not (tmp_path / "project" / "podman-slot-1").exists()

    asyncio.run(scenario())


@pytest.mark.skipif(
    os.environ.get("CONTRACTOR_RUN_PODMAN_SUPERVISOR_GATE") != "1"
    or not os.environ.get("CONTRACTOR_TEST_PODMAN_VOLUME_ROOT"),
    reason="requires two dedicated disposable Linux test volumes",
)
def test_real_python_workspace_enospc_is_local_and_reusable(tmp_path):
    def deadline():
        return datetime.now(UTC) + timedelta(seconds=30)

    async def scenario():
        root = Path(os.environ["CONTRACTOR_TEST_PODMAN_VOLUME_ROOT"])
        policy = PodmanSettings(
            enabled=True,
            owner="quota-test-" + hashlib.sha256(os.fsencode(root)).hexdigest()[:32],
            image=os.environ["CONTRACTOR_TEST_PODMAN_IMAGE"],
            workspace_quota=True,
            workspace_bytes=16 << 20,
        )
        lifecycle = PodmanLifecycle(policy)
        lifecycle.bind_health(lambda: time.monotonic() + 60, lambda: None)
        factories = built_in_factories(
            tmp_path / "scratch",
            workspace_settings=local_settings(root),
            execution_lifecycle=lifecycle,
            allocation_slots=2,
        )
        provider = factories.workspace_provider

        @asynccontextmanager
        async def running(name):
            spec, reader = workspace_inputs([("source", "", archive({"input": b"ready"}))])
            session = await hydrate_workspace(
                provider=provider,
                spec=spec,
                artifact_reader=reader,
                allocation_id=name,
                timeout_seconds=5,
                podman=True,
            )
            handle = lifecycle.allocate(name, session)
            try:
                await handle.prepare(deadline=deadline())
                yield handle.executor, Path(session.storage.root)
            finally:
                await handle.remove(deadline=deadline())
                await session.close()
                await provider.cleanup(session.storage)

        try:
            result = await discover_capabilities(factories)
            assert "podman@1" in result.sandbox_profiles, lifecycle._probe_result
            assert lifecycle.probe_diagnostics["podmanBindDiskQuotaEnforced"] is True
            assert lifecycle.probe_diagnostics["podmanWorkspaceBytes"] == 16 << 20
            async with running("sibling") as (other, second):
                async with running("first") as (executor, first):
                    assert first.stat().st_dev != second.stat().st_dev
                    source = """import errno
try:
    for i in range(18):
        with open(f'block-{i}', 'wb') as f:
            f.write(b'x' * (1 << 20))
except OSError as exc:
    if exc.errno != errno.ENOSPC or i < 1:
        raise
    print('full')
"""
                    full = await executor.execute(
                        ExecutionRequest("python3 -c " + shlex.quote(source)), deadline=deadline()
                    )
                    assert full.exit_code == 0 and full.stdout == "full\n", full.observation()
                    ok = await other.execute(
                        ExecutionRequest("cat input > output && cat output"), deadline=deadline()
                    )
                    assert ok.exit_code == 0 and ok.stdout == "ready"
                assert not first.exists()
                async with running("next") as (again, reused):
                    assert reused.parent == first.parent
                    ok = await again.execute(
                        ExecutionRequest("test ! -e block-0 && cat input > output"),
                        deadline=deadline(),
                    )
                    assert ok.exit_code == 0
        finally:
            await lifecycle.close(deadline=time.monotonic() + 30)

    asyncio.run(scenario())


def test_cancelled_create_joins_writer_and_returns_clean_slot(tmp_path, monkeypatch):
    from contractor_runtime.projectfs import provider as module

    async def scenario():
        mount_fixture(tmp_path, monkeypatch)
        provider = LocalWorkspaceProvider(
            local_settings(tmp_path), volumes=WorkspaceVolumes(2 << 30, 1, "test")
        )
        created = asyncio.Event()
        resume = threading.Event()
        loop = asyncio.get_running_loop()
        original = module._create_owned_local_workspace

        def paused(path):
            original(path)
            loop.call_soon_threadsafe(created.set)
            resume.wait()

        monkeypatch.setattr(module, "_create_owned_local_workspace", paused)
        task = asyncio.create_task(provider.create("cancel", podman=True))
        try:
            await asyncio.wait_for(created.wait(), 5)
            task.cancel()
            with pytest.raises(VolumeUnavailable):
                await provider.create("too-early", podman=True)
        finally:
            resume.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not list((tmp_path / "podman-slot-1").glob("workspace-*"))
        again = await provider.create("again", podman=True)
        await provider.cleanup(again)

    asyncio.run(scenario())


def test_volume_restart_recovers_only_marked_directories(tmp_path, monkeypatch):
    async def scenario():
        mount_fixture(tmp_path, monkeypatch)
        volumes = WorkspaceVolumes(2 << 30, 1, "test")
        stale = await LocalWorkspaceProvider(local_settings(tmp_path), volumes=volumes).create(
            "interrupted", podman=True
        )
        unrelated = Path(stale.root).parent / ("workspace-" + "0" * 32)
        unrelated.mkdir()
        provider = LocalWorkspaceProvider(local_settings(tmp_path), volumes=volumes)
        fresh = await provider.create("next", podman=True)
        assert not Path(stale.root).exists() and unrelated.is_dir()
        await provider.cleanup(fresh)

    asyncio.run(scenario())


def test_full_volume_during_hydration_releases_slot(tmp_path, monkeypatch):
    import errno

    from contractor_runtime.projectfs import WorkspacePreparationError
    from contractor_runtime.projectfs.local_io import RootedLocalFilesystem

    def full(*args, **kwargs):
        raise OSError(errno.ENOSPC, "full")

    async def scenario():
        mount_fixture(tmp_path, monkeypatch)
        provider = LocalWorkspaceProvider(
            local_settings(tmp_path), volumes=WorkspaceVolumes(2 << 30, 1, "test")
        )
        spec, reader = workspace_inputs([("source", "", archive({"input": b"ready"}))])
        monkeypatch.setattr(RootedLocalFilesystem, "create_output", full)
        with pytest.raises(WorkspacePreparationError) as raised:
            await hydrate_workspace(
                provider=provider,
                spec=spec,
                artifact_reader=reader,
                allocation_id="full",
                timeout_seconds=5,
                podman=True,
            )
        assert raised.value.code == "workspace_capacity_exceeded"
        assert raised.value.retryable and raised.value.cleanup_confirmed
        assert not list((tmp_path / "podman-slot-1").glob("workspace-*"))
        again = await provider.create("again", podman=True)
        await provider.cleanup(again)

    asyncio.run(scenario())
