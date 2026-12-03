"""Private helper lifecycle, including cancellation and retained failed close."""

import asyncio
import ipaddress
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from contractor_runtime.core.target_policy import TargetDenied
from contractor_runtime.vpn.client import VPNEgress, VPNEgressFactory
from contractor_runtime.vpn.owner import Config, VPNError


def config():
    return Config(
        {
            "version": 1,
            "runtimeUid": os.getuid(),
            "profile": "/etc/private.ovpn",
            "origins": ["http://machine.htb"],
            "addressRanges": ["10.129.1.2/32"],
            "aliases": {"machine.htb": "10.129.1.2", "control.example": "10.129.1.2"},
        }
    )


def helper(tmp_path):
    script = tmp_path / "helper.py"
    script.write_text("""import json,select,sys,time
from pathlib import Path
root=Path(__file__).parent
args=sys.argv
token=args[args.index('--allocation')+1]
operation=args[-1]
with (root/'calls').open('a') as f:f.write(operation+' '+token+'\\n')
def emit(value):print(json.dumps(value),flush=True)
if operation=='close':
 if (root/'permit-close').exists():emit({'state':'closed'});sys.exit(0)
 emit({'state':'cleanup_failed'});sys.exit(2)
if operation=='probe':emit({'state':'closed'});sys.exit(0)
sys.stdin.readline()
(root/'spawned').touch()
while not (root/'release').exists():time.sleep(.005)
emit({'state':'address','address':'10.8.0.2','interface':'cv'+token[:12]})
while True:
 line=sys.stdin.readline()
 if not line:sys.exit(1)
 value=json.loads(line)
 if value=={'acceptAddress':'10.8.0.2'}:break
 if value=={'stop':True}:emit({'state':'closed'});sys.exit(0)
emit({'state':'ready','address':'10.8.0.2','interface':'cv'+token[:12]})
dropped=False
while True:
 if (root/'drop').exists() and not dropped:
  emit({'state':'unavailable'});dropped=True
 if not select.select([sys.stdin],[],[],.01)[0]:continue
 line=sys.stdin.readline()
 if not line or json.loads(line)=={'stop':True}:
  (root/'retired').touch()
  if (root/'fail-close').exists():emit({'state':'cleanup_failed'});sys.exit(2)
  emit({'state':'closed'});break
""")
    return (sys.executable, "-I", str(script))


async def exists(path):
    while not await asyncio.to_thread(path.exists):
        await asyncio.sleep(0.005)


def test_shared_startup_survives_one_caller_cancellation(tmp_path):
    async def scenario():
        resource = VPNEgress(Path("/etc/test.json"), config(), "a" * 32, command=helper(tmp_path))
        resource.configure(lambda: time.monotonic() + 60, None)
        try:
            first = asyncio.create_task(resource.ready())
            await exists(tmp_path / "spawned")
            second = asyncio.create_task(resource.ready())
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            (tmp_path / "release").touch()
            await second
            assert resource.bind("http://machine.htb/", ipaddress.IPv4Address("10.129.1.2")) == (
                "10.8.0.2",
                0,
            )
            assert (tmp_path / "calls").read_text().splitlines() == ["serve " + "a" * 32]
        finally:
            await resource.close()
        assert resource.closed and resource.process.returncode == 0

    async def bounded():
        async with asyncio.timeout(10):
            await scenario()

    asyncio.run(bounded())


def test_tunnel_loss_waits_for_joined_http_before_retirement(tmp_path):
    async def scenario():
        resource = VPNEgress(Path("/etc/test.json"), config(), "b" * 32, command=helper(tmp_path))
        entered, settled = asyncio.Event(), asyncio.Event()

        async def failure():
            entered.set()
            await settled.wait()

        resource.configure(lambda: time.monotonic() + 60, failure)
        (tmp_path / "release").touch()
        try:
            await resource.ready()
            (tmp_path / "drop").touch()
            await entered.wait()
            assert not (tmp_path / "retired").exists()
            assert resource.failed
            with pytest.raises(TargetDenied):
                resource.bind("http://machine.htb/", ipaddress.IPv4Address("10.129.1.2"))
            settled.set()
            await resource._reader
        finally:
            settled.set()
            await resource.close()
        assert (tmp_path / "retired").exists() and resource.closed

    async def bounded():
        async with asyncio.timeout(10):
            await scenario()

    asyncio.run(bounded())


def test_failed_cleanup_retries_same_owned_token_without_new_tunnel(tmp_path):
    async def scenario():
        token = "c" * 32
        resource = VPNEgress(Path("/etc/test.json"), config(), token, command=helper(tmp_path))
        resource.configure(lambda: time.monotonic() + 60, None)
        (tmp_path / "release").touch()
        (tmp_path / "fail-close").touch()
        await resource.ready()
        with pytest.raises(VPNError):
            await resource.close()
        assert not resource.closed and resource.token == token
        (tmp_path / "permit-close").touch()
        await resource.close()
        assert resource.closed
        assert (tmp_path / "calls").read_text().splitlines() == [
            "serve " + token,
            "close " + token,
            "close " + token,
        ]

    async def bounded():
        async with asyncio.timeout(10):
            await scenario()

    asyncio.run(bounded())


def test_aliases_do_not_replace_protected_resolution_and_targets_remain_bounded():
    async def scenario():
        resource = VPNEgress(Path("/etc/test.json"), config(), "d" * 32)
        resource.address = "10.8.0.2"
        seen = []

        async def fallback(host, port):
            seen.append((host, port))
            return (ipaddress.IPv4Address("127.0.0.1"),)

        resolve = resource.resolver(fallback, {("control.example", 443)})
        assert await resolve("machine.htb", 80) == (ipaddress.IPv4Address("10.129.1.2"),)
        assert await resolve("control.example", 443) == (ipaddress.IPv4Address("127.0.0.1"),)
        assert seen == [("control.example", 443)]
        for url, address in [
            ("http://other.htb/", "10.129.1.2"),
            ("http://machine.htb/", "10.129.1.3"),
            ("http://machine.htb/", "::1"),
        ]:
            with pytest.raises(TargetDenied):
                resource.bind(url, ipaddress.ip_address(address))

    asyncio.run(scenario())


def test_factory_selects_only_configured_origins_and_never_uses_unprobed_config():
    factory = VPNEgressFactory(Path("/etc/test.json"), config=config())
    assert (
        factory.create("allocation-one", [SimpleNamespace(origin="http://elsewhere.test")]) is None
    )
    assert (
        factory.create("allocation-one", [SimpleNamespace(origin="http://machine.htb")]) is not None
    )
    with pytest.raises(VPNError):
        VPNEgressFactory(Path("/etc/not-probed.json")).create("allocation-one", [])


def test_http_cleanup_failure_keeps_vpn_fenced_until_consumer_retry():
    from fakes.engagement import preflight_spec
    from fakes.http_transport import HTTPTransport

    async def scenario():
        calls = []

        async def close_vpn():
            calls.append("vpn-closed")

        vpn = SimpleNamespace(failed=False, resolver=lambda fallback, _: fallback, close=close_vpn)
        owner = HTTPTransport(preflight_spec(), vpn=vpn)
        attempts = 0

        async def consumer():
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RuntimeError("owned consumer not yet joined")

        owner.attach_consumer_cleanup(consumer)
        with pytest.raises(RuntimeError, match="HTTP consumer cleanup failed"):
            await owner.close()
        assert calls == [] and owner._consumer_cleanup == [consumer]
        await owner.close()
        assert calls == ["vpn-closed"] and owner._consumer_cleanup == []

    asyncio.run(scenario())
