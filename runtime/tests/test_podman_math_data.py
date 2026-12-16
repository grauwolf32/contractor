"""One installed Linux amd64 math pin, with a cold probe and a second allocation."""

import asyncio
import io
import json
import logging
import os
import time
import zipfile
from pathlib import Path

import pytest
import yaml
from fakes.model import scripted_model, text_result, tool_call
from fakes.podman_workflow import ArtifactPeer, workflow_spec
from test_podman_allocation import finalization, release
from test_podman_environment_replay import installed_images

from contractor_runtime.allocation import AllocationError
from contractor_runtime.digests import sha256_digest
from contractor_runtime.sandbox.podman.settings import parse_policy
from contractor_runtime.state import ProcessState

FIXTURE = Path(__file__).parent / "fixtures" / "math-data"
OPERATOR = FIXTURE / "operator"
POLICY = (FIXTURE / "image-policy.json").read_text()


def case(name):
    template = yaml.safe_load((OPERATOR / "agent-templates/math_check.yaml").read_text())
    workflow = yaml.safe_load((OPERATOR / "workflows/math_check.yaml").read_text())["spec"]
    stage = workflow["stages"][workflow["entryStage"]]
    pins = json.loads((OPERATOR / "sandbox-environments.json").read_text())
    (entry,) = [e for e in pins if e["ref"] == stage["sandboxEnvironment"]]
    assert entry["ref"] == "math@2"
    source = io.BytesIO()
    with zipfile.ZipFile(source, "w") as archive:
        for path in ("input.parquet", "probe.py"):
            archive.writestr(path, (FIXTURE / "project" / path).read_bytes())
    peer = ArtifactPeer()
    peer.source = source.getvalue()
    peer.source_ref = peer.source_ref.model_copy(update={"revision": sha256_digest(peer.source)})
    peer.expected_report = b'{"rows": 6, "predicted": [14.0, 17.0]}'
    spec, request = workflow_spec(peer, OPERATOR, template, workflow)
    spec.allocation_id = name
    spec.stage_execution_id = "stage-" + name
    spec.run_id = "run-" + name
    spec.sandbox_image = "amd64@" + entry["amd64"]
    return peer, spec, request


def test_math_stage_matches_operator_policy():
    _, spec, request = case("math-data-fixture")
    policy = parse_policy(POLICY)
    pins = json.loads((OPERATOR / "sandbox-environments.json").read_text())
    assert [entry["amd64"] for entry in pins] == [
        item.image.split("@")[1] for item in policy.images
    ]
    assert spec.sandbox_image == "amd64@" + policy.images[-1].image.split("@")[1]
    assert spec.workspace.mode == "direct"
    assert request.result_artifacts["report"].name == "check_report"


def probe_model():
    return scripted_model(
        [
            tool_call(
                "exec_command",
                {
                    "command": "python3 -I -B probe.py > evidence.json",
                    "cwd": "",
                    "timeout_seconds": 60,
                },
                call_id="check",
            ),
            tool_call(
                "write_artifact",
                {
                    "namespace": "builder",
                    "name": "check_report",
                    "media_type": "application/json",
                    "source_path": "report.json",
                },
                call_id="publish",
            ),
            text_result("Probe finished"),
        ]
    )


@pytest.mark.skipif(
    not os.getenv("CONTRACTOR_TEST_PODMAN_MATH_DATA_IMAGE"),
    reason="requires installed Python and math@2 images on Linux amd64",
)
def test_math_data_through_worker(tmp_path, caplog):
    with caplog.at_level(logging.INFO, logger="contractor_runtime.sandbox.podman"):
        pin = asyncio.run(_exercise(tmp_path))
    actual = {
        record.allocationId: (record.podmanImageDigest, record.podmanNetwork)
        for record in caplog.records
        if record.getMessage() == "Prepared Podman environment"
    }
    assert actual == {"math-cold": (pin, "none"), "math-warm": (pin, "none")}


async def _exercise(tmp_path):
    base = os.environ["CONTRACTOR_TEST_PODMAN_IMAGE"]
    image = os.environ["CONTRACTOR_TEST_PODMAN_MATH_DATA_IMAGE"]
    async with installed_images(tmp_path, base, POLICY) as (service, state, cache, peers, models):
        bootstrap, old, target = cache.policy.images
        assert (bootstrap.image, target.image) == (base, image)
        assert old.pin != target.pin
        cache.reconcile([])
        await asyncio.gather(*cache.tasks.values())
        assert cache.states[target.pin] == "cold"
        _, denied, _ = case("math-unknown")
        denied.sandbox_image = "amd64@sha256:" + "0" * 64
        with pytest.raises(AllocationError) as raised:
            await service.prepare(denied)
        assert raised.value.code == "sandbox_unavailable" and not raised.value.retryable
        assert not service._allocations
        for label in ("cold", "warm"):
            name = "math-" + label
            peer, spec, request = case(name)
            assert spec.sandbox_image == target.pin
            peers[name] = peer
            models[name] = probe_model()
            start = time.monotonic()
            cache.reconcile([spec.sandbox_image])
            await asyncio.gather(*cache.tasks.values())
            assert cache.states[target.pin] == "ready"
            ready = time.monotonic()
            await service.prepare(spec)
            context = service._allocations[name]._context
            assert context.execution.pin == target.pin
            peer.session = context.project_workspace
            prepared = time.monotonic()
            result = await context.worker.invoke(request)
            finished = time.monotonic()
            assert result.failure is None, result.failure
            assert context.worker_state.metrics.counters.get("sandbox.completed_zero") == 1
            assert peer.writes == [(result.result.artifacts["report"], peer.expected_report)]
            evidence = json.loads(await peer.session.read_text("evidence.json"))
            assert evidence["memory_peak_bytes"] > 0
            assert {"pandas", "numpy", "scipy", "scikit-learn", "pyarrow"} <= evidence[
                "versions"
            ].keys()
            await service.finalize(finalization(spec))
            await service.release(release(spec))
            await service.confirm_release(name)
            assert context.execution.removed
            assert (await state.snapshot()).process_state is ProcessState.IDLE
            evidence.update(
                trial=label,
                pin=target.pin,
                ready_ms=round((ready - start) * 1000),
                prepare_ms=round((prepared - ready) * 1000),
                worker_ms=round((finished - prepared) * 1000),
            )
            print(json.dumps(evidence, sort_keys=True))
    return target.pin.split("@")[1]
