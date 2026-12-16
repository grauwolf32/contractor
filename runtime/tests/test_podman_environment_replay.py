"""Opt-in qualification of two installed images using offline answer replay."""

import asyncio
import io
import json
import os
import time
import uuid
import zipfile
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
from fakes.model import scripted_model, text_result, tool_call
from fakes.podman_workflow import EXPECTED_REPORT, ArtifactPeer, sample_model, sample_spec

from contractor_runtime.allocation import AllocationService
from contractor_runtime.capabilities import discover_capabilities
from contractor_runtime.contracts.allocation import (
    FinalizeAllocationRequest,
    ReleaseAllocationRequest,
)
from contractor_runtime.contracts.base import API_VERSION
from contractor_runtime.digests import sha256_digest
from contractor_runtime.factories import built_in_factories
from contractor_runtime.projectfs.config import WorkspaceLimits, WorkspaceSettings
from contractor_runtime.sandbox.podman.image_cache import ImageCache
from contractor_runtime.sandbox.podman.lifecycle import PodmanLifecycle
from contractor_runtime.sandbox.podman.settings import PodmanSettings, parse_policy
from contractor_runtime.state import ProcessState, RuntimeState


def replay_input(path):
    # Only the trusted checker, the statement and answer data enter the
    # workspace. Never run a model-generated calculator on the host.
    peer = ArtifactPeer()
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        for name in ("check.py", "Problems/imo_1984_p2.txt", "report.json"):
            archive.writestr(name, (path / name).read_bytes())
    peer.source = data.getvalue()
    peer.source_ref = peer.source_ref.model_copy(update={"revision": sha256_digest(peer.source)})
    return peer


@pytest.mark.skipif(
    not os.getenv("CONTRACTOR_TEST_PODMAN_REPLAY"),
    reason="requires two preinstalled images and a G50 replay fixture",
)
def test_preloaded_python_and_theorem_checker(tmp_path):
    asyncio.run(_exercise(tmp_path))


async def _exercise(tmp_path):
    base = os.environ["CONTRACTOR_TEST_PODMAN_IMAGE"]
    math = os.environ["CONTRACTOR_TEST_PODMAN_MATH_IMAGE"]
    replay = Path(os.environ["CONTRACTOR_TEST_PODMAN_REPLAY"])
    raw = json.dumps(
        dict(
            quota_bytes=1 << 40,
            reserve_bytes=1 << 30,
            images=[
                dict(
                    image=name,
                    preload=name == base,
                    compressed_bytes=8 << 30,
                    expanded_bytes=24 << 30,
                )
                for name in (base, math)
            ],
        )
    )
    async with installed_images(tmp_path, base, raw) as (service, state, cache, peers, models):
        policy = cache.policy

        async def exercise(key, trial, entry):
            name = f"replay-{key}-{trial}"
            if key == "math":
                peer = replay_input(replay)
                model = scripted_model(
                    [
                        tool_call(
                            "exec_command",
                            {
                                "command": (
                                    "python3 -B check.py --replay < report.json > verified.txt"
                                ),
                                "cwd": "",
                                "timeout_seconds": 30,
                            },
                            call_id="verify",
                        ),
                        text_result("Check finished"),
                    ]
                )
            else:
                peer, model = ArtifactPeer(), sample_model()
            peers[name], models[name] = peer, model
            spec, request = sample_spec(peer)
            spec.allocation_id = name
            spec.run_id = "run-" + name
            spec.stage_execution_id = "stage-" + name
            spec.sandbox_image = entry.pin
            await service.prepare(spec)
            context = service._allocations[name]._context
            peer.session = context.project_workspace
            assert context.execution.pin == entry.pin
            await both_ready.wait()
            result = await context.worker.invoke(request)
            assert result.failure is None, result.failure
            assert context.worker_state.metrics.counters.get("sandbox.completed_zero") == 1
            if key == "math":
                output = await peer.session.read_text("verified.txt")
                assert "Sage verified totals 2..100" in output and "'imo_1984_p2'" in output
            else:
                assert peer.writes == [(result.result.artifacts["report"], EXPECTED_REPORT)]
            await service.finalize(
                FinalizeAllocationRequest(
                    apiVersion=API_VERSION,
                    allocationId=name,
                    finalizationId="finish-" + name,
                    deadline=datetime.now(UTC) + timedelta(seconds=30),
                )
            )
            await service.release(
                ReleaseAllocationRequest(apiVersion=API_VERSION, allocationId=name)
            )
            await service.confirm_release(name)
            assert context.execution.removed

        cache.reconcile([])
        await asyncio.gather(*cache.tasks.values())
        cache.reconcile([policy.images[1].pin])
        await asyncio.gather(*cache.tasks.values())
        assert set(cache.states.values()) == {"ready"}, cache.states
        for trial in range(2):
            both_ready = asyncio.Barrier(2)
            async with asyncio.timeout(120), asyncio.TaskGroup() as group:
                group.create_task(exercise("python", trial, policy.images[0]))
                group.create_task(exercise("math", trial, policy.images[1]))
            assert (await state.snapshot()).process_state is ProcessState.IDLE


@asynccontextmanager
async def installed_images(tmp_path, base, raw):
    """Run real allocations with local images, scripted Workers and no registry access."""
    policy = parse_policy(raw)
    lifecycle = PodmanLifecycle(
        PodmanSettings(
            enabled=True, image=base, owner="replay-" + uuid.uuid4().hex, image_policy=raw
        )
    )
    exits, peers, models, reads = [], {}, {}, []
    lifecycle.bind_health(lambda: time.monotonic() + 90, lambda: exits.append("owner"))
    factories = built_in_factories(
        tmp_path / "scratch",
        artifact_client_factory=lambda key, _: peers[key],
        model_factory=lambda ctx: models[ctx.allocation_id],
        workspace_settings=WorkspaceSettings(
            storage="local",
            work_root=tmp_path / "work",
            limits=WorkspaceLimits(100, 4 << 20, 2 << 20, 1 << 20),
        ),
        execution_lifecycle=lifecycle,
    )

    def denied(request):
        reads.append(request.method)
        return httpx.Response(403)

    cache = ImageCache(
        lifecycle, factories.workspace_provider, policy, transport=httpx.MockTransport(denied)
    )
    service = None

    try:
        capabilities = await discover_capabilities(factories)
        assert "podman@1" in capabilities.sandbox_profiles
        state = RuntimeState(
            instance_id="replay-two", capabilities=capabilities, allocation_slots=2
        )
        await state.mark_registered()
        service = AllocationService(
            state,
            factories,
            capabilities,
            a2a_base_url="https://runtime.example",
            force_exit=exits.append,
        )
        yield service, state, cache, peers, models
        assert not reads and not exits
    finally:
        await cache.close()
        if service is not None:
            await service.close(30)
        await lifecycle.close(deadline=time.monotonic() + 60)
