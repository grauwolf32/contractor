"""Opt-in on a disposable rootless Linux store with two supervisor images."""

import asyncio
import json
import logging
import os
import time
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
from fakes.podman_workflow import EXPECTED_REPORT, ArtifactPeer, sample_model, sample_spec
from test_podman_allocation import finalization, release
from test_projectfs_storage import local_settings

from contractor_runtime.allocation import AllocationError, AllocationService
from contractor_runtime.capabilities import discover_capabilities
from contractor_runtime.factories import built_in_factories
from contractor_runtime.log import JsonFormatter
from contractor_runtime.sandbox.contracts import ExecutionRequest
from contractor_runtime.sandbox.podman.image_cache import ImageCache
from contractor_runtime.sandbox.podman.lifecycle import PodmanLifecycle
from contractor_runtime.sandbox.podman.settings import PodmanSettings, parse_policy
from contractor_runtime.state import ProcessState, RuntimeState


@pytest.mark.skipif(
    not os.getenv("CONTRACTOR_TEST_PODMAN_OCI"), reason="requires disposable Podman store"
)
def test_two_live_images(tmp_path, caplog):
    with caplog.at_level(logging.INFO, logger="contractor_runtime.sandbox.podman"):
        python, math = asyncio.run(_exercise(tmp_path))
    rows = [
        json.loads(JsonFormatter().format(record))
        for record in caplog.records
        if hasattr(record, "podmanImageDigest")
    ]
    assert all("registry.example" not in str(row) and "localhost/" not in str(row) for row in rows)
    checks = [row for row in rows if row.get("podmanImageState") == "ready"]
    assert {row["podmanImageCache"] for row in checks} == {"warm", "cold"}
    assert all(
        (row["podmanFetchBytes"] > 0) == (row["podmanImageCache"] == "cold")
        and row["durationMs"] >= 0
        for row in checks
    )
    assert {
        row["allocationId"]: row["podmanImageDigest"] for row in rows if "allocationId" in row
    } == {
        f"allocation-{key}-{n}": entry.pin.split("@")[1]
        for n in range(2)
        for key, entry in (("python", python), ("math", math))
    }


async def _exercise(tmp_path):
    fixture = Path(os.environ["CONTRACTOR_TEST_PODMAN_OCI"])
    digest = json.loads((fixture / "index.json").read_bytes())["manifests"][0]["digest"]
    base = os.environ["CONTRACTOR_TEST_PODMAN_IMAGE"]
    second = "localhost/contractor-test-math@" + digest
    raw = json.dumps(
        dict(
            quota_bytes=1 << 40,
            reserve_bytes=1 << 20,
            images=[
                dict(
                    image=name,
                    preload=name == base,
                    compressed_bytes=128 << 20,
                    expanded_bytes=512 << 20,
                )
                for name in (base, second)
            ],
        )
    )
    policy = parse_policy(raw)
    python, math = policy.images
    settings = PodmanSettings(
        enabled=True, image=base, owner="contractor-image-test", image_policy=raw
    )
    lifecycle = PodmanLifecycle(settings)
    lifecycle.bind_health(lambda: time.monotonic() + 90, lambda: pytest.fail("lost lifecycle"))
    peers, models, exits = {}, {}, []
    factories = built_in_factories(
        tmp_path / "scratch",
        artifact_client_factory=lambda allocation_id, _: peers[allocation_id],
        model_factory=lambda ctx: models[ctx.allocation_id],
        workspace_settings=local_settings(tmp_path / "project"),
        execution_lifecycle=lifecycle,
    )
    provider = factories.workspace_provider
    service = None
    manifests = []

    async def local_registry(request):
        if "/manifests/" in request.url.path:
            manifests.append(request.url.path)
        blob = fixture / "blobs" / "sha256" / request.url.path.split("sha256:")[1]
        return httpx.Response(200, stream=httpx.ByteStream(blob.read_bytes()))

    def cache_instance():
        return ImageCache(
            lifecycle, provider, policy, transport=httpx.MockTransport(local_registry)
        )

    cache = cache_instance()

    async def evict():
        result = await cache.cli.run(
            ("image", "rm", "--no-prune", second), deadline=time.monotonic() + 30
        )
        assert result.returncode == 0

    async def fail_cold_fetches():
        waiting = asyncio.Event()

        async def broken(request):
            if case == "timeout":
                return httpx.Response(429, headers={"Retry-After": "900"})
            if case == "incompatible":
                return httpx.Response(200, stream=httpx.ByteStream(b"wrong digest"))
            if "/manifests/" in request.url.path:
                blob = fixture / "blobs" / "sha256" / digest[7:]
                return httpx.Response(200, stream=httpx.ByteStream(blob.read_bytes()))
            waiting.set()
            await asyncio.Future()

        for case in ("storage", "timeout", "incompatible", "cancel"):
            bad_policy = replace(policy, images=(math,))
            if case == "storage":
                bad_policy = replace(bad_policy, reserve_bytes=policy.quota_bytes - (1 << 30))
            bad = ImageCache(lifecycle, provider, bad_policy, transport=httpx.MockTransport(broken))
            try:
                bad.reconcile([math.pin])
                job = bad.tasks[math.pin]
                if case == "cancel":
                    await asyncio.wait_for(waiting.wait(), 30)
                    bad.reconcile([])
                    with pytest.raises(asyncio.CancelledError):
                        await job
                else:
                    await job
                assert bad.states[math.pin] == ("cold" if case == "cancel" else case)
                assert not await bad._present(math, time.monotonic() + 10)
            finally:
                await bad.close()

    async def start(name, pin):
        peer = peers[name] = ArtifactPeer()
        models[name] = sample_model()
        spec, request = sample_spec(peer)
        spec.allocation_id = name
        spec.run_id = "run-" + name
        spec.stage_execution_id = "stage-" + name
        spec.sandbox_image = pin
        prepared = await service.prepare(spec)
        assert prepared == await service.prepare(spec)
        with pytest.raises(AllocationError):
            await service.prepare(
                spec.model_copy(
                    update={"sandbox_image": python.pin if pin == math.pin else math.pin}
                )
            )
        context = service._allocations[name]._context
        peer.session = context.project_workspace
        assert context.execution.pin == pin
        return spec, request, context

    async def execute(worker, expected):
        spec, request, context = worker
        await output(context.execution, expected)
        result = await context.worker.invoke(request)
        assert result.failure is None, result.failure
        assert peers[spec.allocation_id].writes == [
            (result.result.artifacts["report"], EXPECTED_REPORT)
        ]
        assert context.worker_state.metrics.counters["sandbox.completed_zero"] == 1

    async def finish(worker):
        spec, _, context = worker
        await service.finalize(finalization(spec))
        await service.release(release(spec))
        assert context.execution.removed
        await service.confirm_release(spec.allocation_id)

    def deadline():
        return datetime.now(UTC) + timedelta(seconds=60)

    async def output(handle, expected):
        command = """python3 -c 'from pathlib import Path
assert {p.name for p in Path("/sys/class/net").iterdir()} == {"lo"}
p = Path("/etc/ct-example")
print(p.read_text().strip() if p.exists() else 2+3)'"""
        result = await handle.executor.execute(
            ExecutionRequest(command=command), deadline=deadline()
        )
        assert (result.exit_code, result.stdout.strip()) == (0, expected), (result, result.stderr)

    assert not await cache._present(math, time.monotonic() + 10), "fixture must be absent"
    try:
        capabilities = await discover_capabilities(factories)
        assert "podman@1" in capabilities.sandbox_profiles
        state = RuntimeState(
            instance_id="runtime-two", capabilities=capabilities, allocation_slots=2
        )
        await state.mark_registered()
        service = AllocationService(
            state,
            factories,
            capabilities,
            a2a_base_url="https://runtime.example",
            force_exit=exits.append,
        )
        cache.reconcile([])
        await asyncio.gather(*cache.tasks.values())
        assert cache.states == {python.pin: "ready", math.pin: "cold"}
        for n in range(2):
            first = await start(f"allocation-python-{n}", python.pin)
            if n == 0:
                await fail_cold_fetches()
                await output(first[2].execution, "5")
            cache.reconcile([math.pin])
            cache.reconcile([math.pin])
            await asyncio.gather(*cache.tasks.values())
            assert cache.states[math.pin] == "ready"
            other = await start(f"allocation-math-{n}", math.pin)
            await asyncio.gather(execute(first, "5"), execute(other, "v566-043"))
            await asyncio.gather(finish(first), finish(other))
            assert (await state.snapshot()).process_state is ProcessState.IDLE and not exits
        assert len(manifests) == 1
        await cache.close()
        if service is not None:
            await service.close(30)
            service = None
        await lifecycle.close(deadline=time.monotonic() + 60)
        lifecycle = PodmanLifecycle(settings)
        lifecycle.bind_health(lambda: time.monotonic() + 90, lambda: pytest.fail("lost lifecycle"))
        await lifecycle.recover(deadline=time.monotonic() + 60)
        root = tmp_path / "restart" / "run_workdir"
        root.mkdir(mode=0o700, parents=True)
        assert (await lifecycle.probe(root, deadline=time.monotonic() + 60))["available"]
        cache = cache_instance()
        cache.reconcile([math.pin])
        await asyncio.gather(*cache.tasks.values())
        assert set(cache.states.values()) == {"ready"}
        assert len(manifests) == 1
        await evict()
        await cache._refresh()
        assert cache.states[math.pin] == "cold"
        cache.reconcile([math.pin])
        await asyncio.gather(*cache.tasks.values())
        assert cache.states[math.pin] == "ready" and len(manifests) == 2
        return python, math
    finally:
        await cache.close()
        if service is not None:
            await service.close(30)
            service = None
        await lifecycle.close(deadline=time.monotonic() + 60)
        if await cache._present(math, time.monotonic() + 10):
            await evict()
