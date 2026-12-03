"""Opt-in real Linux/TUN conformance; selected gate prerequisites never skip."""

import contextlib
import ipaddress
import json
import os
import select
import shutil
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest

from contractor_runtime.vpn import owner as vpn

pytestmark = pytest.mark.skipif(
    os.environ.get("CONTRACTOR_TEST_OPENVPN") != "1",
    reason="explicit owned Linux network fixture: make test-bridge-openvpn-linux",
)


def run(*args, check=True):
    return subprocess.run(args, check=check, capture_output=True, timeout=10).stdout


def receive(process, seconds=45):
    ready, _, _ = select.select([process.stdout], [], [], seconds)
    if not ready:
        raise RuntimeError("VPN control deadline expired")
    line = process.stdout.readline(65537)
    if len(line) > 65536 or not line:
        raise RuntimeError("VPN control ended before confirmation")
    value = json.loads(line)
    if value.get("state") == "address":
        process.stdin.write((json.dumps({"acceptAddress": value["address"]}) + "\n").encode())
        process.stdin.flush()
        return receive(process, seconds)
    return value


def http(address, *, source=None, port=18080):
    with socket.socket() as connection:
        connection.settimeout(3)
        if source:
            connection.bind((source, 0))
        connection.connect((address, port))
        connection.sendall(b"GET / HTTP/1.1\r\nHost: lab.test\r\nConnection: close\r\n\r\n")
        data = bytearray()
        while chunk := connection.recv(4096):
            data.extend(chunk)
        return bytes(data)


@pytest.fixture(scope="module")
def lab():
    if sys.platform != "linux" or os.geteuid() != 0:
        pytest.fail("selected OpenVPN gate requires Linux root/TUN/network capabilities")
    for binary in (vpn.IP, vpn.IPTABLES, vpn.OPENVPN, "/usr/bin/openssl"):
        if not Path(binary).exists():
            pytest.fail("selected OpenVPN gate is missing a required binary")
    token = uuid.uuid4().hex[:8]
    root = Path("/run/contractor-vpn-test-" + token)
    root.mkdir(mode=0o700)
    server, trap = "cvs" + token, "cvt" + token
    links, namespaces, processes = [], [], []
    target = "198.19.241.1"
    try:
        for index, name in enumerate((server, trap), 241):
            host, peer = "ch" + token + str(index), "cp" + token + str(index)
            run(vpn.IP, "netns", "add", name)
            namespaces.append(name)
            run(vpn.IP, "link", "add", host, "type", "veth", "peer", "name", peer)
            links.append(host)
            run(vpn.IP, "link", "set", peer, "netns", name)
            run(vpn.IP, "address", "add", f"198.18.{index}.1/30", "dev", host)
            run(vpn.IP, "link", "set", host, "up")
            run(vpn.IP, "-n", name, "address", "add", f"198.18.{index}.2/30", "dev", peer)
            run(vpn.IP, "-n", name, "link", "set", peer, "up")
            run(vpn.IP, "-n", name, "link", "set", "lo", "up")
            run(vpn.IP, "-n", name, "address", "add", target + "/32", "dev", "lo")
        run(vpn.IP, "route", "add", target + "/32", "via", "198.18.242.2")
        # All PKI is disposable and generated locally; no user pack is read.
        run(
            "/usr/bin/openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            str(root / "ca.key"),
            "-out",
            str(root / "ca.crt"),
            "-days",
            "1",
            "-subj",
            "/CN=Contractor disposable VPN CA",
        )
        for name, usage in (("server", "serverAuth"), ("client", "clientAuth")):
            run(
                "/usr/bin/openssl",
                "req",
                "-new",
                "-newkey",
                "rsa:2048",
                "-nodes",
                "-keyout",
                str(root / (name + ".key")),
                "-out",
                str(root / (name + ".csr")),
                "-subj",
                "/CN=" + name,
            )
            ext = root / (name + ".ext")
            ext.write_text(
                "basicConstraints=CA:FALSE\nkeyUsage=digitalSignature,keyEncipherment\n"
                "extendedKeyUsage="
                + usage
                + "\n"
                + ("subjectAltName=DNS:lab.test\n" if name == "server" else "")
            )
            run(
                "/usr/bin/openssl",
                "x509",
                "-req",
                "-in",
                str(root / (name + ".csr")),
                "-CA",
                str(root / "ca.crt"),
                "-CAkey",
                str(root / "ca.key"),
                "-CAcreateserial",
                "-out",
                str(root / (name + ".crt")),
                "-days",
                "1",
                "-extfile",
                str(ext),
            )
        server_config = root / "server.conf"
        server_config.write_text(
            f"local 198.18.241.2\nport 1194\nproto udp4\ndev cvs{token}\ndev-type tun\n"
            f"ca {root}/ca.crt\ncert {root}/server.crt\nkey {root}/server.key\n"
            "dh none\ntopology subnet\nserver 10.251.241.0 255.255.255.0\n"
            "keepalive 1 5\nverb 0\ndisable-dco\n"
        )
        openvpn = subprocess.Popen(
            [vpn.IP, "netns", "exec", server, vpn.OPENVPN, "--config", str(server_config)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        processes.append(openvpn)
        deadline = time.monotonic() + 5
        while not run(
            vpn.IP, "netns", "exec", server, "/usr/bin/ss", "-H", "-lun", "sport = :1194"
        ):
            if openvpn.poll() is not None:
                raise RuntimeError("local OpenVPN fixture server exited before UDP readiness")
            if time.monotonic() >= deadline:
                raise RuntimeError("local OpenVPN fixture UDP readiness deadline")
            time.sleep(0.01)
        for name, marker in ((server, "VPN"), (trap, "TRAP")):
            observed = root / (marker + ".observed")
            script = (
                "import http.server,pathlib,time\n"
                "class H(http.server.BaseHTTPRequestHandler):\n"
                ' protocol_version="HTTP/1.1"\n'
                " def do_GET(self):\n"
                f"  pathlib.Path({str(observed)!r}).touch()\n"
                '  while self.path.startswith("/hold") and not '
                f"pathlib.Path({str(root / 'hold-release')!r}).exists():\n"
                "   time.sleep(.005)\n"
                "  self.send_response(200)\n"
                f'  self.send_header("Content-Length","{len(marker)}")\n'
                "  self.end_headers();"
                f"self.wfile.write({marker.encode()!r})\n"
                " def log_message(self,*a):pass\n"
                f"http.server.HTTPServer(({target!r},18080),H).serve_forever()\n"
            )
            process = subprocess.Popen(
                [vpn.IP, "netns", "exec", name, sys.executable, "-c", script],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            processes.append(process)
        profile = root / "client.ovpn"
        profile.write_text(
            "client\ndev tun\nproto udp4\nremote 198.18.241.2 1194\nremote-cert-tls server\n"
            + "".join(
                f"<{tag}>\n{(root / file).read_text()}</{tag}>\n"
                for tag, file in (("ca", "ca.crt"), ("cert", "client.crt"), ("key", "client.key"))
            )
        )
        profile.chmod(0o600)
        config = root / "config.json"
        config.write_text(
            json.dumps(
                {
                    "version": 1,
                    "runtimeUid": 0,
                    "profile": str(profile),
                    "origins": ["http://lab.test:18080"],
                    "addressRanges": [target + "/32"],
                    "aliases": {"lab.test": target},
                }
            )
        )
        # Readiness is an actual trap HTTP listener, independently of VPN startup.
        deadline = time.monotonic() + 5
        while True:
            try:
                assert b"TRAP" in http(target)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.01)
        (root / "TRAP.observed").unlink()
        yield {"root": root, "config": config, "target": target, "server": openvpn}
    finally:
        for process in reversed(processes):
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)
        run(vpn.IP, "route", "delete", target + "/32", "via", "198.18.242.2", check=False)
        for name in reversed(links):
            run(vpn.IP, "link", "delete", name, check=False)
        for name in reversed(namespaces):
            run(vpn.IP, "netns", "delete", name, check=False)
        shutil.rmtree(root)


@contextlib.contextmanager
def helper(lab, *, operation="serve"):
    token = uuid.uuid4().hex
    process = subprocess.Popen(
        [
            sys.executable,
            "-I",
            vpn.__file__,
            "--config",
            str(lab["config"]),
            "--allocation",
            token,
            "--runtime-pid",
            str(os.getpid()),
            operation,
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        env=vpn.ENV,
    )
    if operation == "serve":
        process.stdin.write((json.dumps({"leaseDeadline": time.monotonic() + 59}) + "\n").encode())
        process.stdin.flush()
    try:
        yield process, token
    finally:
        if process.poll() is None:
            process.stdin.close()  # Production parent death is the same EOF.
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)
        process.stdout.close()


def absent(token):
    interface = "cv" + token[:12]
    assert not (vpn.ROOT / "0" / token).exists()
    assert not any(x["ifname"] == interface for x in json.loads(run(vpn.IP, "-j", "link")))
    table = str(10000000 + int(token[:6], 16))
    assert json.loads(run(vpn.IP, "-j", "rule", "show", "table", table)) == []
    assert ("contractor-vpn:" + token).encode() not in run(vpn.IPTABLES, "-S", "OUTPUT")


def test_real_probe_is_passive_and_cleans_privileged_objects(lab):
    with helper(lab, operation="probe") as (process, token):
        assert receive(process) == {"state": "closed"}
        assert process.wait(timeout=5) == 0
    absent(token)


def test_real_tunnel_source_route_and_parent_eof_cleanup(lab):
    with helper(lab) as (process, token):
        ready = receive(process)
        assert ready["state"] == "ready", ready
        assert ipaddress.ip_address(ready["address"]).version == 4
        assert b"VPN" in http(lab["target"], source=ready["address"])
        assert not (lab["root"] / "TRAP.observed").exists()
        assert b"TRAP" in http(lab["target"])
        process.stdin.close()
        assert receive(process) == {"state": "closed"}
        assert process.wait(timeout=5) == 0
    absent(token)


@pytest.mark.parametrize("removed", ["lab_route", "source_rule"])
def test_removed_lab_route_never_falls_through_to_normal_route(lab, removed):
    with helper(lab) as (process, token):
        ready = receive(process)
        assert ready["state"] == "ready", ready
        table = str(10000000 + int(token[:6], 16))
        if removed == "lab_route":
            run(vpn.IP, "route", "delete", lab["target"] + "/32", "table", table)
        else:
            priority = str(10000 + int(token[:4], 16) % 10000)
            run(
                vpn.IP,
                "rule",
                "delete",
                "priority",
                priority,
                "from",
                ready["address"] + "/32",
                "lookup",
                table,
            )
        (lab["root"] / "TRAP.observed").unlink(missing_ok=True)
        with pytest.raises(OSError):
            http(lab["target"], source=ready["address"])
        assert not (lab["root"] / "TRAP.observed").exists()
        assert receive(process) == {"state": "unavailable"}
        process.stdin.write(b'{"stop":true}\n')
        process.stdin.flush()
        assert receive(process) == {"state": "closed"}
        assert process.wait(timeout=5) == 1
    absent(token)


def test_lease_expiry_stops_tunnel_without_target_fallback(lab):
    with helper(lab) as (process, token):
        ready = receive(process)
        assert ready["state"] == "ready", ready
        process.stdin.write((json.dumps({"leaseDeadline": time.monotonic() + 0.1}) + "\n").encode())
        process.stdin.flush()
        assert receive(process) == {"state": "unavailable"}
        process.stdin.write(b'{"stop":true}\n')
        process.stdin.flush()
        assert receive(process) == {"state": "closed"}
        assert process.wait(timeout=5) == 1
    absent(token)


def test_killed_helper_recovers_only_recorded_resources(lab):
    with helper(lab) as (process, token):
        ready = receive(process)
        assert ready["state"] == "ready", ready
        process.kill()
        process.wait(timeout=3)
    closed = subprocess.run(
        [
            sys.executable,
            "-I",
            vpn.__file__,
            "--config",
            str(lab["config"]),
            "--allocation",
            token,
            "--runtime-pid",
            str(os.getpid()),
            "close",
        ],
        capture_output=True,
        timeout=10,
        env=vpn.ENV,
    )
    assert closed.returncode == 0, closed.stdout
    assert json.loads(closed.stdout) == {"state": "closed"}
    absent(token)


def test_maximum_prefix_set_uses_private_table_and_cleans(lab):
    value = json.loads(lab["config"].read_text())
    value["addressRanges"] = [f"198.19.241.{i}/32" for i in range(1, 129)]
    selected = lab["root"] / "maximum.json"
    selected.write_text(json.dumps(value))
    with helper({**lab, "config": selected}) as (process, token):
        ready = receive(process)
        assert ready["state"] == "ready", ready
        assert b"VPN" in http(lab["target"], source=ready["address"])
        process.stdin.write(b'{"stop":true}\n')
        process.stdin.flush()
        assert receive(process) == {"state": "closed"}
        assert process.wait(timeout=5) == 0
    absent(token)


def test_same_profile_cannot_disrupt_active_tunnel(lab):
    with helper(lab) as (first, token):
        ready = receive(first)
        assert ready["state"] == "ready", ready
        with helper(lab) as (second, refused):
            assert receive(second) == {"state": "unavailable"}
            assert receive(second) == {"state": "closed"}
            assert second.wait(timeout=5) == 1
        absent(refused)
        assert b"VPN" in http(lab["target"], source=ready["address"])
    absent(token)
