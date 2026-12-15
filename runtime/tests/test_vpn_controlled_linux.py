"""Production native HTTP and real scanner traffic across the owned real VPN."""

import asyncio
import contextlib
import ipaddress
import json
import os
import shutil
import ssl
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fakes.engagement import preflight_spec
from fakes.worker_state import WorkerState
from test_tool_worker import ArtifactStore
from test_vpn_linux import absent, run
from test_vpn_linux import lab as network_fixture

from contractor_runtime.adapters.http_transport import HTTPTransportFactory
from contractor_runtime.artifacts import ArtifactClient
from contractor_runtime.contracts.artifacts import ArtifactRef
from contractor_runtime.contracts.engagement_allocation import EngagementAllocationProjection
from contractor_runtime.toolsets.scan import tools as scan
from contractor_runtime.vpn.client import VPNEgressFactory
from contractor_runtime.vpn.owner import Config
from contractor_runtime.workspace import AllocationWorkspace

lab = network_fixture

pytestmark = pytest.mark.skipif(
    os.environ.get("CONTRACTOR_TEST_OPENVPN") != "1",
    reason="explicit owned Linux network fixture: make test-bridge-openvpn-linux",
)


async def wait_file(path):
    while not await asyncio.to_thread(path.exists):
        await asyncio.sleep(0.005)


def spec_for(origin, target):
    spec = preflight_spec()
    value = spec.engagement.model_dump(by_alias=True, mode="json", exclude_none=True)
    value["http"]["routes"] = [
        {
            "origin": origin,
            "pathPrefixes": ["/"],
            "methods": ["GET", "HEAD", "POST"],
            "addressRanges": [target + "/32"],
        }
    ]
    value["http"]["identities"] = [{"id": "anonymous", "kind": "anonymous", "origins": [origin]}]
    spec.engagement = EngagementAllocationProjection.model_validate_json(json.dumps(value))
    return spec


def factory(lab, origin):
    value = json.loads(lab["config"].read_text())
    value["origins"] = [origin]
    selected = lab["root"] / "controlled.json"
    selected.write_text(json.dumps(value))

    async def resolve(_host, _port):
        return (ipaddress.IPv4Address("127.0.0.1"),)

    result = HTTPTransportFactory(resolver=resolve)
    result._vpn_factory = VPNEgressFactory(
        selected,
        config=Config(value),
        command=(
            sys.executable,
            "-I",
            str(Path(__file__).parents[1] / "src/contractor_runtime/vpn/owner.py"),
        ),
    )
    return result


def test_protected_vpn_source_is_rejected_before_local_assignment_or_target_bytes(lab):
    async def scenario():
        origin = "http://lab.test:18080"
        f = factory(lab, origin)
        spec = spec_for(origin, lab["target"])
        value = spec.engagement.model_dump(by_alias=True, mode="json", exclude_none=True)
        value["http"]["protectedDestinations"].append(
            {
                "hostname": "external-control.test",
                "addresses": ["10.251.241.2"],
                "port": 443,
            }
        )
        spec.engagement = EngagementAllocationProjection.model_validate_json(json.dumps(value))
        owner = f.create(spec)
        owner.configure(authority_deadline=lambda: time.monotonic() + 60)
        try:
            outcome, response = await owner.request(origin + "/")
            assert outcome.kind == "failed" and outcome.reason == "transport_failed"
            assert not outcome.request_may_have_been_sent and response is None
            assert owner._vpn.failed and owner._vpn.address is None
            addresses = json.loads(run("/usr/sbin/ip", "-j", "address", "show"))
            assert not any(
                row.get("local") == "10.251.241.2"
                for link in addresses
                for row in link.get("addr_info", [])
            )
            assert not (lab["root"] / "VPN.observed").exists()
            assert not (lab["root"] / "TRAP.observed").exists()
            return owner._vpn.token
        finally:
            await owner.close()
            await f.close()

    # Other tests share the fixture, but observations for this denial are fresh.
    (lab["root"] / "VPN.observed").unlink(missing_ok=True)
    (lab["root"] / "TRAP.observed").unlink(missing_ok=True)

    async def bounded():
        async with asyncio.timeout(30):
            return await scenario()

    absent(asyncio.run(bounded()))


@contextlib.contextmanager
def native(lab, protocol):
    root = lab["root"]
    for name in ("native-ready.json", "native-summary.json", "native-held"):
        (root / name).unlink(missing_ok=True)
    # The fixture namespace identity is derived from its root token.
    namespace = "cvs" + root.name.removeprefix("contractor-vpn-test-")
    process = subprocess.Popen(
        [
            "/usr/sbin/ip",
            "netns",
            "exec",
            namespace,
            sys.executable,
            str(Path(__file__).parent / "fakes/vpn_target.py"),
            "--root",
            str(root),
            "--target",
            lab["target"],
            "--protocol",
            protocol,
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        yield process
    finally:
        if process.poll() is None:
            process.stdin.write(b"stop\n")
            process.stdin.flush()
            process.stdin.close()
        try:
            code = process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=3)
            raise
        error = process.stderr.read(8192)
        process.stderr.close()
        if code:
            raise RuntimeError("disposable native target failed: " + error.decode())


@pytest.mark.parametrize("protocol", ["http11", "http2"])
def test_native_tls_host_sni_reuse_and_multiplexing_reach_only_vpn(lab, protocol):
    async def scenario(process):
        await wait_file(lab["root"] / "native-ready.json")
        port = json.loads((lab["root"] / "native-ready.json").read_text())["port"]
        origin = f"https://lab.test:{port}"
        f = factory(lab, origin)
        owner = None
        try:
            await f.probe()  # Real sealed local capability probe, no target request.
            owner = f.create(spec_for(origin, lab["target"]))
            owner._ssl = ssl.create_default_context(cafile=str(lab["root"] / "ca.crt"))
            owner.configure(authority_deadline=lambda: time.monotonic() + 60)
            assert owner._vpn.process is None  # Passive prepare.
            for _ in range(3):
                outcome, response = await owner.request(origin + "/allowed")
                assert outcome.kind == "completed" and response.body == b"ok"
            pid = owner._vpn.process.pid
            if protocol == "http2":
                held = asyncio.create_task(owner.request(origin + "/hold"))
                await wait_file(lab["root"] / "native-held")
                outcome, response = await owner.request(origin + "/parallel")
                assert outcome.kind == "completed" and not held.done()
                process.stdin.write(b"release\n")
                process.stdin.flush()
                assert (await held)[0].kind == "completed"
            assert owner._vpn.process.pid == pid
            return owner._vpn.token, owner._vpn.address, port
        finally:
            if owner is not None:
                await owner.close()
            await f.close()

    with native(lab, protocol) as process:

        async def bounded():
            async with asyncio.timeout(30):
                return await scenario(process)

        token, address, port = asyncio.run(bounded())
    summary = json.loads((lab["root"] / "native-summary.json").read_text())
    assert summary["peers"] == [address]
    assert summary["sni"] == ["lab.test"] and summary["connections"] == 1
    expected = "HTTP/2" if protocol == "http2" else "HTTP/1.1"
    assert {row["protocol"] for row in summary["trace"]} == {expected}
    assert {row["host"] for row in summary["trace"]} == {f"lab.test:{port}"}
    absent(token)


def test_untrusted_target_tls_is_not_downgraded_or_sent_http(lab):
    async def scenario():
        await wait_file(lab["root"] / "native-ready.json")
        port = json.loads((lab["root"] / "native-ready.json").read_text())["port"]
        origin = f"https://lab.test:{port}"
        f = factory(lab, origin)
        owner = f.create(spec_for(origin, lab["target"]))
        owner.configure(authority_deadline=lambda: time.monotonic() + 60)
        try:
            outcome, response = await owner.request(origin + "/allowed")
            assert outcome.kind == "failed" and response is None
            return owner._vpn.token
        finally:
            await owner.close()
            await f.close()

    with native(lab, "http11"):

        async def bounded():
            async with asyncio.timeout(30):
                return await scenario()

        token = asyncio.run(bounded())
    assert json.loads((lab["root"] / "native-summary.json").read_text())["trace"] == []
    absent(token)


def test_vpn_loss_fails_active_http2_without_cancelling_the_caller(lab):
    async def scenario():
        await wait_file(lab["root"] / "native-ready.json")
        port = json.loads((lab["root"] / "native-ready.json").read_text())["port"]
        origin = f"https://lab.test:{port}"
        f = factory(lab, origin)
        owner = f.create(spec_for(origin, lab["target"]))
        owner._ssl = ssl.create_default_context(cafile=str(lab["root"] / "ca.crt"))
        owner.configure(authority_deadline=lambda: time.monotonic() + 60)
        try:
            assert (await owner.request(origin + "/allowed"))[0].kind == "completed"
            pending = asyncio.create_task(owner.request(origin + "/hold"))
            await wait_file(lab["root"] / "native-held")
            run("/usr/sbin/ip", "link", "set", "dev", "cv" + owner._vpn.token[:12], "down")
            outcome, response = await pending
            assert not pending.cancelled() and outcome.kind == "failed" and response is None
            await owner._vpn._reader
            return owner._vpn.token
        finally:
            await owner.close()
            await f.close()

    with native(lab, "http2"):

        async def bounded():
            async with asyncio.timeout(30):
                return await scenario()

        token = asyncio.run(bounded())
    absent(token)


async def ffuf_tool(tmp_path, owner, spec):
    workspace = tmp_path / "scanner"
    workspace.mkdir()
    store = ArtifactStore()
    store.values[("inputs", "words")] = (b"one\ntwo\n", "text/vnd.contractor.wordlist", "r1")
    f = scan.ScanToolsetFactory(
        lambda *_: ArtifactClient(spec.allocation_id, store), scanners=[scan.FFUFTool]
    )
    state = WorkerState()
    state.resources.selected_versions.observe(
        ArtifactRef(namespace="inputs", name="words", revision="r1")
    )
    tools = await f.create_selected(
        selected=["scan_ffuf"],
        allocation_id=spec.allocation_id,
        run_id=spec.run_id,
        namespace="scanner",
        runtime_settings=spec.runtime_settings,
        workspace=AllocationWorkspace(root=tmp_path, path=workspace),
        resources=state.resources,
        controlled_http=owner,
    )
    return tools["scan_ffuf"]


@pytest.mark.parametrize("drop", [False, True], ids=["shared-egress", "lost-egress"])
def test_real_ffuf_and_http_share_vpn_and_loss_reports_failure(lab, tmp_path, monkeypatch, drop):
    binary = Path("/opt/contractor-runtime/tools/ffuf-2.3.0/ffuf")
    if not binary.is_file() and shutil.which("ffuf") is None:
        pytest.fail("selected real VPN/scanner gate requires pinned ffuf 2.3.0")
    # Provisioned engine discovery uses PATH; no credentials are placed there.
    if binary.is_file():
        monkeypatch.setenv("PATH", str(binary.parent) + os.pathsep + os.environ.get("PATH", ""))
    origin = "http://lab.test:18080"

    async def scenario():
        f = factory(lab, origin)
        spec = spec_for(origin, lab["target"])
        owner = f.create(spec)
        owner.configure(authority_deadline=lambda: time.monotonic() + 60)
        tool = None
        try:
            assert (await owner.request(origin + "/allowed/http"))[0].kind == "completed"
            pid = owner._vpn.process.pid
            tool = await ffuf_tool(tmp_path, owner, spec)
            (lab["root"] / "VPN.observed").unlink(missing_ok=True)
            (lab["root"] / "TRAP.observed").unlink(missing_ok=True)
            task = asyncio.create_task(
                tool(
                    origin + ("/hold/FUZZ" if drop else "/allowed/FUZZ"),
                    {"namespace": "inputs", "name": "words"},
                )
            )
            if drop:
                await wait_file(lab["root"] / "VPN.observed")
                run("/usr/sbin/ip", "link", "set", "dev", "cv" + owner._vpn.token[:12], "down")
            result = await task
            if drop:
                assert (
                    result["status"] == "failed" and result["errorCode"] == "scan_request_failed"
                ), result
            else:
                assert result["status"] == "completed" and result["scanComplete"], result
                assert result["payloadsAttempted"] == 2
                assert owner._vpn.process.pid == pid
            assert not (lab["root"] / "TRAP.observed").exists()
            return owner._vpn.token
        finally:
            (lab["root"] / "hold-release").touch()
            if tool is not None:
                await tool.close()
            await owner.close()
            await f.close()

    async def bounded():
        async with asyncio.timeout(30):
            return await scenario()

    token = asyncio.run(bounded())
    absent(token)
