#!/usr/bin/python3 -I
"""Sealed Linux privilege boundary, also installed as a standalone executable.

Only the standard library is used here: sudo must not import a Runtime-writable
package. Input paths are operator-owned; stdin carries only lease/stop messages.
No shell, plugins, scripts, external profile includes or raw diagnostics escape.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import hashlib
import ipaddress
import itertools
import json
import os
import re
import select
import shlex
import shutil
import signal
import socket
import stat
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

MAX_PROFILE_BYTES = 1 << 20
MAX_CONTROL_BYTES = 64 << 10
MAX_PREFIXES = 128
MAX_ALIASES = 64
STARTUP_SECONDS = 40
LEASE_SECONDS = 60
COMMAND_SECONDS = 2
ROOT = Path("/run/contractor-http-vpn")
IP = "/usr/sbin/ip"
IPTABLES = "/usr/sbin/iptables"
OPENVPN = "/usr/sbin/openvpn"
ENV = {"PATH": "/usr/sbin:/usr/bin", "LANG": "C"}
_operation_deadline = None
_TOKEN = re.compile(r"[0-9a-f]{32}")
_HOST = re.compile(r"[a-z0-9](?:[a-z0-9.-]{0,251}[a-z0-9])?")
_ARG = re.compile(r"[A-Za-z0-9_.:/@+!=,-]+")


class VPNError(Exception):
    def __init__(self):
        super().__init__("VPN operation unavailable")


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise VPNError
        result[key] = value
    return result


def decode(data):
    try:
        return json.loads(data, object_pairs_hook=_object, parse_constant=lambda _: _bad())
    except (ValueError, RecursionError, UnicodeError):
        raise VPNError from None


def _bad():
    raise VPNError


def sealed_read(path: Path, *, private=False) -> bytes:
    if not path.is_absolute():
        raise VPNError
    # Check every parent as well as O_NOFOLLOW on the file. A sealed file below
    # a Runtime-writable directory is not a trusted privilege-boundary input.
    for parent in path.parents:
        info = parent.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != 0 or info.st_mode & 0o022:
            raise VPNError
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        info = os.fstat(fd)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != 0
            or info.st_mode & (0o077 if private else 0o022)
            or info.st_size > MAX_PROFILE_BYTES
        ):
            raise VPNError
        with os.fdopen(fd, "rb", closefd=False) as source:
            data = source.read(MAX_PROFILE_BYTES + 1)
        if len(data) > MAX_PROFILE_BYTES:
            raise VPNError
        return data
    finally:
        os.close(fd)


def validate_profile(data: bytes) -> bytes:
    """Accept one bounded self-contained certificate client profile."""
    if not data or len(data) > MAX_PROFILE_BYTES or b"\x00" in data:
        raise VPNError
    try:
        lines = data.decode("ascii").splitlines()
    except UnicodeError:
        raise VPNError from None
    blocks, directives, output = set(), set(), []
    block = None
    options = {
        "client": (0, 0),
        "nobind": (0, 0),
        "persist-key": (0, 0),
        "persist-tun": (0, 0),
        "dev": (1, 1),
        "proto": (1, 1),
        "remote": (2, 3),
        "remote-cert-tls": (1, 1),
        "auth": (1, 1),
        "cipher": (1, 1),
        "data-ciphers": (1, 1),
        "data-ciphers-fallback": (1, 1),
        "tls-cipher": (1, 1),
        "tls-ciphersuites": (1, 1),
        "tls-version-min": (1, 1),
        "key-direction": (1, 1),
        "comp-lzo": (0, 1),
        "compress": (0, 1),
        "tun-mtu": (1, 1),
        "mssfix": (1, 2),
        "resolv-retry": (1, 1),
        "verb": (1, 1),
    }
    for raw in lines:
        line = raw.strip()
        if block:
            if line.startswith("#"):
                continue
            output.append(line)
            if line == f"</{block}>":
                block = None
            elif (
                "<" in line
                or ">" in line
                or not re.fullmatch(r"[A-Za-z0-9+/= :_-]*", line)
                or "ENCRYPTED" in line
            ):
                raise VPNError
            continue
        if not line or line.startswith(("#", ";")):
            continue
        if line.startswith("<"):
            name = line[1:-1]
            if (
                line != f"<{name}>"
                or name not in {"ca", "cert", "key", "tls-auth", "tls-crypt"}
                or name in blocks
            ):
                raise VPNError
            blocks.add(name)
            block = name
            output.append(line)
            continue
        try:
            parts = shlex.split(line, comments=True)
        except ValueError:
            raise VPNError from None
        if not parts or parts[0] not in options or parts[0] in directives:
            raise VPNError
        name, *args = parts
        lo, hi = options[name]
        if not lo <= len(args) <= hi or any(not _ARG.fullmatch(a) for a in args):
            raise VPNError
        directives.add(name)
        if name == "dev" and args != ["tun"]:
            raise VPNError
        if name == "proto" and args[0] not in {"udp", "udp4", "tcp-client", "tcp4-client"}:
            raise VPNError
        if name == "remote":
            if (
                not _HOST.fullmatch(args[0])
                or not args[1].isdigit()
                or not 1 <= int(args[1]) <= 65535
            ):
                raise VPNError
            if len(args) == 3 and args[2] not in {"udp", "udp4", "tcp-client", "tcp4-client"}:
                raise VPNError
        if name == "remote-cert-tls" and args != ["server"]:
            raise VPNError
        if name in {"dev", "resolv-retry", "verb"}:
            continue  # The owner supplies immutable bounded values.
        output.append(" ".join(parts))
    if (
        block
        or not {"ca", "cert", "key"} <= blocks
        or not {"client", "remote", "remote-cert-tls"} <= directives
    ):
        raise VPNError
    if {"tls-auth", "tls-crypt"} <= blocks:
        raise VPNError
    return ("\n".join(output) + "\n").encode()


class Config:
    def __init__(self, value):
        keys = {"version", "runtimeUid", "profile", "origins", "addressRanges", "aliases"}
        if (
            not isinstance(value, dict)
            or set(value) != keys
            or type(value["version"]) is not int
            or value["version"] != 1
        ):
            raise VPNError
        if type(value["runtimeUid"]) is not int or value["runtimeUid"] < 0:
            raise VPNError
        if not isinstance(value["profile"], str):
            raise VPNError
        self.uid, self.profile = value["runtimeUid"], Path(value["profile"])
        try:
            raw = value["addressRanges"]
            if not isinstance(raw, list) or not 1 <= len(raw) <= MAX_PREFIXES:
                raise VPNError
            if any(not isinstance(x, str) for x in raw):
                raise VPNError
            self.ranges = tuple(ipaddress.IPv4Network(x) for x in raw)
            if len(set(self.ranges)) != len(raw) or any(
                n.prefixlen == 0
                or n.network_address.is_loopback
                or n.network_address.is_link_local
                or n.network_address.is_multicast
                or n.network_address.is_unspecified
                for n in self.ranges
            ):
                raise VPNError
            aliases = value["aliases"]
            if not isinstance(aliases, dict) or len(aliases) > MAX_ALIASES:
                raise VPNError
            self.aliases = {}
            for name, address in aliases.items():
                if not isinstance(name, str) or not _HOST.fullmatch(name) or ".." in name:
                    raise VPNError
                if not isinstance(address, str):
                    raise VPNError
                ip = ipaddress.IPv4Address(address)
                if not any(ip in n for n in self.ranges):
                    raise VPNError
                self.aliases[name] = str(ip)
            origins = value["origins"]
            if not isinstance(origins, list) or not 1 <= len(origins) <= MAX_ALIASES:
                raise VPNError
            self.origins = tuple(origins)
            if len(set(origins)) != len(origins):
                raise VPNError
            for origin in origins:
                u = urlsplit(origin)
                if (
                    u.scheme not in {"http", "https"}
                    or not u.hostname
                    or u.username
                    or u.password
                    or u.path
                    or u.query
                    or u.fragment
                    or u.hostname != u.hostname.lower()
                ):
                    raise VPNError
                if u.port is not None and not 1 <= u.port <= 65535:
                    raise VPNError
                expected = u.scheme + "://" + u.hostname
                if u.port is not None and u.port != (443 if u.scheme == "https" else 80):
                    expected += ":" + str(u.port)
                if origin != expected:
                    raise VPNError
                if u.hostname not in self.aliases and not any(
                    ipaddress.IPv4Address(u.hostname) in n for n in self.ranges
                ):
                    raise VPNError
        except (ValueError, TypeError, AttributeError):
            raise VPNError from None

    @classmethod
    def read(cls, path):
        return cls(decode(sealed_read(path)))


def command(*args, check=True):
    # Small fixed commands; stdout is bounded while reading, not after buffering.
    process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=ENV)
    chunks = bytearray()
    deadline = time.monotonic() + COMMAND_SECONDS
    if _operation_deadline is not None:
        deadline = min(deadline, _operation_deadline)
    try:
        while True:
            if time.monotonic() >= deadline:
                raise VPNError
            ready, _, _ = select.select(
                [process.stdout], [], [], max(0, deadline - time.monotonic())
            )
            if not ready:
                raise VPNError
            chunk = os.read(process.stdout.fileno(), 4096)
            if not chunk:
                break
            chunks.extend(chunk)
            if len(chunks) > MAX_CONTROL_BYTES:
                raise VPNError
        code = process.wait(timeout=max(0.01, deadline - time.monotonic()))
        if check and code:
            raise VPNError
        return code, bytes(chunks)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        process.stdout.close()


class Network:
    """Exact owned objects; fence remains until the source can no longer exist."""

    def __init__(self, token, directory):
        self.token, self.directory = token, directory
        self.interface = "cv" + token[:12]
        self.table = 10000000 + int(token[:6], 16)
        self.priority = 10000 + int(token[:4], 16) % 10000
        self.tag = "contractor-vpn:" + token
        self.address = None
        self.client_pid = self.client_start = None
        self.runtime_pid = self.runtime_start = None
        self.published = False
        self.link_attempted = self.rule_attempted = self.fence_attempted = False
        self.routes = []

    def save(self):
        value = {
            k: getattr(self, k)
            for k in (
                "token",
                "interface",
                "table",
                "priority",
                "tag",
                "address",
                "link_attempted",
                "rule_attempted",
                "fence_attempted",
                "routes",
                "client_pid",
                "client_start",
                "runtime_pid",
                "runtime_start",
                "published",
            )
        }
        value["ownerPid"] = os.getpid()
        value["ownerStart"] = process_start(os.getpid())
        temporary = self.directory / "record.tmp"
        temporary.write_text(json.dumps(value))
        temporary.replace(self.directory / "record.json")

    def links(self):
        return decode(command(IP, "-j", "link", "show")[1])

    def route_rows(self):
        code, data = command(IP, "-j", "route", "show", "table", str(self.table), check=False)
        # iproute2 writes an unfinished JSON array before reporting an absent
        # FIB table. This is a known no-object result, not valid JSON input.
        if code:
            if code == 2 and data.strip() in {b"", b"["}:
                return []
            raise VPNError
        return decode(data)

    def create(self):
        if any(link["ifname"] == self.interface for link in self.links()):
            raise VPNError
        if (
            decode(command(IP, "-j", "rule", "show", "table", str(self.table))[1])
            or self.route_rows()
        ):
            raise VPNError
        self.link_attempted = True
        self.save()
        command(IP, "tuntap", "add", "dev", self.interface, "mode", "tun")
        command(IP, "link", "set", "dev", self.interface, "alias", self.tag)
        # Interface-local settings cannot alter host or protected-service DNS.
        Path(f"/proc/sys/net/ipv4/conf/{self.interface}/rp_filter").write_text("0")
        Path(f"/proc/sys/net/ipv6/conf/{self.interface}/disable_ipv6").write_text("1")

    def fence(self):
        return (
            IPTABLES,
            "-w",
            "1",
            "-s",
            self.address + "/32",
            "!",
            "-o",
            self.interface,
            "-m",
            "comment",
            "--comment",
            self.tag,
            "-j",
            "REJECT",
        )

    def activate(self, address, ranges):
        ip = ipaddress.IPv4Address(address)
        if ip.is_loopback or ip.is_unspecified or ip.is_link_local or ip.is_multicast:
            raise VPNError
        for link in decode(command(IP, "-j", "address", "show")[1]):
            for row in link.get("addr_info", []):
                if row.get("family") != "inet":
                    continue
                network = ipaddress.IPv4Network(f"{row['local']}/{row['prefixlen']}", strict=False)
                if ip in network or row.get("peer", "").split("/")[0] == str(ip):
                    raise VPNError
        self.address = str(ip)
        self.fence_attempted = True
        self.save()
        fence = self.fence()
        command(*fence[:3], "-I", "OUTPUT", "1", *fence[3:])
        command(IP, "address", "add", self.address + "/32", "dev", self.interface, "noprefixroute")
        command(IP, "link", "set", "dev", self.interface, "up")
        self.routes.append(["unreachable", "default"])
        self.save()
        command(IP, "route", "add", "unreachable", "default", "table", str(self.table))
        for network in ranges:
            row = [str(network), "dev", self.interface, "src", self.address]
            self.routes.append(row)
            self.save()
            command(IP, "route", "add", *row, "table", str(self.table))
        self.rule_attempted = True
        self.save()
        command(
            IP,
            "rule",
            "add",
            "priority",
            str(self.priority),
            "from",
            self.address + "/32",
            "lookup",
            str(self.table),
        )
        self.verify(ranges)

    def verify(self, ranges, *, lookup=True):
        links = [x for x in self.links() if x["ifname"] == self.interface]
        if len(links) != 1 or links[0].get("ifalias") != self.tag or "UP" not in links[0]["flags"]:
            raise VPNError
        fence = self.fence()
        command(*fence[:3], "-C", "OUTPUT", *fence[3:])
        rules = decode(command(IP, "-j", "rule", "show", "table", str(self.table))[1])
        if (
            len(rules) != 1
            or rules[0].get("src") not in {self.address, self.address + "/32"}
            or rules[0].get("priority") != self.priority
        ):
            raise VPNError
        rows = self.route_rows()
        actual = set()
        for row in rows:
            if row.get("type") == "unreachable" and row.get("dst") == "default":
                continue
            if row.get("dev") != self.interface or row.get("prefsrc") != self.address:
                raise VPNError
            actual.add(ipaddress.IPv4Network(row["dst"]))
        if actual != set(ranges) or not any(row.get("type") == "unreachable" for row in rows):
            raise VPNError
        if not lookup:
            return
        for network in ranges:
            route = decode(
                command(
                    IP, "-j", "route", "get", str(network.network_address), "from", self.address
                )[1]
            )
            if (
                len(route) != 1
                or route[0].get("dev") != self.interface
                or str(route[0].get("table")) != str(self.table)
            ):
                raise VPNError

    def close(self):
        links = [x for x in self.links() if x["ifname"] == self.interface]
        if links and links[0].get("ifalias") != self.tag:
            raise VPNError
        if links:
            command(IP, "link", "delete", "dev", self.interface)
        # Delete only recorded exact rules/routes. An absent recorded object is
        # success; never flush a table or remove an unrelated replacement.
        if self.rule_attempted:
            rules = decode(command(IP, "-j", "rule", "show", "table", str(self.table))[1])
            for rule in rules:
                if (
                    rule.get("src") not in {self.address, self.address + "/32"}
                    or rule.get("priority") != self.priority
                ):
                    raise VPNError
                command(
                    IP,
                    "rule",
                    "delete",
                    "priority",
                    str(self.priority),
                    "from",
                    self.address + "/32",
                    "lookup",
                    str(self.table),
                )
            self.rule_attempted = False
            self.save()
        # A rejected create may have found a foreign table. Only recorded
        # creation intent authorizes touching it. Link deletion removes device
        # routes; an owned table may then contain only our unreachable default.
        default = ["unreachable", "default"]
        if default in self.routes:
            rows = self.route_rows()
            if any(r.get("type") != "unreachable" or r.get("dst") != "default" for r in rows):
                raise VPNError
            if rows:
                command(IP, "route", "delete", *default, "table", str(self.table))
            self.routes.remove(default)
            self.save()
        if self.fence_attempted:
            fence = self.fence()
            if command(*fence[:3], "-C", "OUTPUT", *fence[3:], check=False)[0] == 0:
                command(*fence[:3], "-D", "OUTPUT", *fence[3:])
            self.fence_attempted = False
            self.save()


def claim_profile(data):
    """Exclude the same client certificate before any VPN authentication."""
    import fcntl

    certificate = data.split(b"<cert>\n", 1)[1].split(b"</cert>", 1)[0]
    identity = hashlib.sha256(b"".join(certificate.split())).hexdigest()
    directory = ROOT / "profiles"
    directory.mkdir(mode=0o700, exist_ok=True)
    descriptor = None
    try:
        descriptor = os.open(
            directory / (identity + ".lock"), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600
        )
        info = os.fstat(descriptor)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or info.st_uid != os.geteuid()
            or info.st_mode & 0o077
        ):
            raise VPNError
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return descriptor
    except (OSError, VPNError):
        if descriptor is not None:
            os.close(descriptor)
        raise VPNError from None


class Owner:
    def __init__(self, config, token, runtime_pid):
        self.config, self.token = config, token
        self.directory = ROOT / str(config.uid) / token
        self.network = Network(token, self.directory)
        self.network.runtime_pid = runtime_pid
        self.network.runtime_start = process_start(runtime_pid)
        self.process = self.management = None
        self.profile_lock = None
        self.buffer = bytearray()
        self.total = 0
        self.connected = False
        self.proposed_address = None

    def prepare(self):
        data = validate_profile(sealed_read(self.config.profile, private=True))
        self.profile_lock = claim_profile(data)
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=False)
        self.network.save()
        (self.directory / "client.ovpn").write_bytes(data)
        self.network.create()

    def start(self):
        self.process = subprocess.Popen(
            [
                OPENVPN,
                "--config",
                str(self.directory / "client.ovpn"),
                "--dev",
                self.network.interface,
                "--dev-type",
                "tun",
                "--disable-dco",
                "--ifconfig-noexec",
                "--route-noexec",
                "--route-nopull",
                "--script-security",
                "0",
                "--management",
                str(self.directory / "management"),
                "unix",
                "--management-log-cache",
                "1",
                "--management-hold",
                "--management-signal",
                "--remap-usr1",
                "SIGTERM",
                "--tls-exit",
                "--connect-retry-max",
                "1",
                "--resolv-retry",
                "1",
                "--verb",
                "0",
                "--auth-nocache",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=ENV,
            start_new_session=True,
            preexec_fn=child_guard,
        )
        self.network.client_pid = self.process.pid
        self.network.client_start = process_start(self.process.pid)
        self.network.save()

    def poll(self):
        if self.process.poll() is not None:
            raise VPNError
        if self.management is None:
            connection = socket.socket(socket.AF_UNIX)
            try:
                connection.connect(str(self.directory / "management"))
            except (FileNotFoundError, ConnectionRefusedError):
                connection.close()
                return
            connection.setblocking(False)
            self.management = connection
            connection.sendall(b"state on\nhold release\n")
        try:
            data = self.management.recv(4096)
        except BlockingIOError:
            return
        if not data:
            raise VPNError
        self.total += len(data)
        if self.total > MAX_CONTROL_BYTES:
            raise VPNError
        self.buffer.extend(data)
        while b"\n" in self.buffer:
            line, _, self.buffer = self.buffer.partition(b"\n")
            if line.startswith(b">STATE:"):
                fields = line.removeprefix(b">STATE:").decode("ascii").strip().split(",")
                if len(fields) >= 4 and fields[1] == "CONNECTED" and fields[2] == "SUCCESS":
                    if self.proposed_address is not None:
                        raise VPNError  # A second generation never reuses old HTTP pools.
                    proposed = ipaddress.IPv4Address(fields[3])
                    if len(fields) > 4 and str(proposed) == fields[4]:
                        raise VPNError
                    self.proposed_address = str(proposed)
                elif self.proposed_address is not None:
                    raise VPNError
            elif line.startswith((b">FATAL:", b">PASSWORD:", b">NEED-")):
                raise VPNError

    def stop_client(self):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=1)
            self.process = None
        if self.management is not None:
            self.management.close()
            self.management = None

    def close(self):
        global _operation_deadline
        _operation_deadline = time.monotonic() + 8
        self.stop_client()
        self.network.close()
        if self.directory.exists():
            shutil.rmtree(self.directory)
        if self.profile_lock is not None:
            os.close(self.profile_lock)
            self.profile_lock = None


def emit(value):
    # Parent EOF must still finish owned cleanup.
    with contextlib.suppress(BrokenPipeError):
        print(json.dumps(value, separators=(",", ":")), flush=True)


def wait_for_retire():
    deadline = time.monotonic() + 8
    control = bytearray()
    while time.monotonic() < deadline:
        ready, _, _ = select.select([sys.stdin.buffer], [], [], 0.1)
        if not ready:
            continue
        data = os.read(sys.stdin.fileno(), 1024)
        if not data:
            return
        control.extend(data)
        if len(control) > 1024:
            raise VPNError
        while b"\n" in control:
            line, _, control = control.partition(b"\n")
            value = decode(line)
            if value == {"stop": True}:
                return
            if not isinstance(value, dict) or set(value) != {"leaseDeadline"}:
                raise VPNError
    raise VPNError


def serve(owner, *, probe=False):
    global _operation_deadline
    startup = _operation_deadline = time.monotonic() + STARTUP_SECONDS
    stopping = retired = False

    def stop_signal(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop_signal)
    signal.signal(signal.SIGINT, stop_signal)
    try:
        owner.prepare()
        if probe:
            owner.network.activate(
                "198.18.255." + str(1 + int(owner.token[-2:], 16) % 253),
                (ipaddress.IPv4Network("198.18.254.1/32"),),
            )
            owner.close()
            emit({"state": "closed"})
            return 0
        lease = time.monotonic() + 2  # No VPN dial until an allocation lease arrives.
        started = published = offered = False
        next_check = 0
        control = bytearray()
        while not stopping:
            now = time.monotonic()
            if now >= lease or (not published and now >= startup):
                raise VPNError
            ready, _, _ = select.select([sys.stdin.buffer], [], [], 0.1)
            if ready:
                data = os.read(sys.stdin.fileno(), 4096)
                if not data:
                    retired = True
                    break
                control.extend(data)
                if len(control) > 1024:
                    raise VPNError
                while b"\n" in control:
                    line, _, control = control.partition(b"\n")
                    message = decode(line)
                    if message == {"stop": True}:
                        stopping = retired = True
                    elif (
                        isinstance(message, dict)
                        and set(message) == {"leaseDeadline"}
                        and type(message["leaseDeadline"]) in {int, float}
                        and time.monotonic()
                        < message["leaseDeadline"]
                        <= time.monotonic() + LEASE_SECONDS
                    ):
                        lease = message["leaseDeadline"]
                        _operation_deadline = lease if published else min(startup, lease)
                        if not started and not stopping:
                            owner.start()
                            started = True
                    elif isinstance(message, dict) and set(message) == {"acceptAddress"}:
                        if (
                            owner.connected
                            or owner.proposed_address is None
                            or message["acceptAddress"] != owner.proposed_address
                        ):
                            raise VPNError
                        owner.network.activate(owner.proposed_address, owner.config.ranges)
                        owner.connected = True
                    else:
                        raise VPNError
            if stopping:
                break
            if started:
                owner.poll()
            if owner.proposed_address is not None and not offered:
                emit(
                    {
                        "state": "address",
                        "address": owner.proposed_address,
                        "interface": owner.network.interface,
                    }
                )
                offered = True
            if owner.connected and not published:
                _operation_deadline = lease
                owner.network.published = True
                owner.network.save()
                emit(
                    {
                        "state": "ready",
                        "address": owner.network.address,
                        "interface": owner.network.interface,
                    }
                )
                published = True
            if published and now >= next_check:
                owner.network.verify(owner.config.ranges, lookup=False)
                next_check = now + 0.5
        if published and not retired:
            raise VPNError
        owner.close()
        emit({"state": "closed"})
        return 0
    except Exception:
        emit({"state": "unavailable"})
        try:
            owner.stop_client()
            if owner.network.published:
                wait_for_retire()
            owner.close()
        except Exception:
            # Retain exact handles and the fence. Release must not be reported
            # successful. Operator recovery uses the sealed recorded ownership.
            emit({"state": "cleanup_failed"})
            return 2
        emit({"state": "closed"})
        return 1


def main():
    global _operation_deadline
    _operation_deadline = time.monotonic() + STARTUP_SECONDS
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--allocation", required=True)
    parser.add_argument("--runtime-pid", type=int, required=True)
    parser.add_argument("operation", choices=("probe", "serve", "close"))
    args = parser.parse_args()
    try:
        if sys.platform != "linux" or os.geteuid() != 0 or not _TOKEN.fullmatch(args.allocation):
            raise VPNError
        config = Config.read(args.config)
        if args.runtime_pid <= 1 or Path(f"/proc/{args.runtime_pid}").stat().st_uid != config.uid:
            raise VPNError
        if int(os.environ.get("SUDO_UID", "0")) not in {0, config.uid}:
            raise VPNError
        for binary in (IP, IPTABLES, OPENVPN):
            info = Path(binary).stat()
            if info.st_uid != 0 or info.st_mode & 0o022 or not os.access(binary, os.X_OK):
                raise VPNError
        version = command(OPENVPN, "--version")[1].splitlines()
        if not version or re.match(rb"OpenVPN 2\.6\.[0-9]+(?: |$)", version[0]) is None:
            raise VPNError
        # Both location and ownership are fixed; no root path supplied by stdin.
        ROOT.mkdir(mode=0o700, exist_ok=True)
        if ROOT.stat().st_uid != 0 or ROOT.stat().st_mode & 0o077:
            raise VPNError
        if args.operation == "close":
            recorded = ROOT / str(config.uid) / args.allocation / "record.json"
            if recorded.exists():
                value = decode(sealed_read(recorded, private=True))
                if process_start(value["ownerPid"]) == value["ownerStart"]:
                    os.kill(value["ownerPid"], signal.SIGTERM)
                    end = time.monotonic() + COMMAND_SECONDS
                    while recorded.exists() and time.monotonic() < end:
                        time.sleep(0.01)
            recover(config.uid, retiring=args.allocation)
            if recorded.exists():
                raise VPNError
            emit({"state": "closed"})
            return 0
        recover(config.uid)
        return serve(
            Owner(config, args.allocation, args.runtime_pid), probe=args.operation == "probe"
        )
    except Exception:
        emit({"state": "unavailable"})
        return 1


def process_start(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except FileNotFoundError:
        return None


def child_guard():
    # This standalone helper is single-threaded. On helper death the kernel
    # terminates its OpenVPN child; no detached VPN survives a killed owner.
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGTERM) != 0:
        raise VPNError
    if os.getppid() == 1:
        os.kill(os.getpid(), signal.SIGTERM)


def recover(uid, *, retiring=None):
    directory = ROOT / str(uid)
    if not directory.exists():
        return
    entries = (
        ([directory / retiring] if (directory / retiring).exists() else [])
        if retiring is not None
        else list(itertools.islice(directory.iterdir(), MAX_PREFIXES + 1))
    )
    if len(entries) > MAX_PREFIXES:
        raise VPNError
    for entry in entries:
        if not _TOKEN.fullmatch(entry.name) or not entry.is_dir() or entry.is_symlink():
            raise VPNError
        record = decode(sealed_read(entry / "record.json", private=True))
        if process_start(record["ownerPid"]) == record["ownerStart"]:
            continue
        if (
            record["published"]
            and retiring != entry.name
            and process_start(record["runtime_pid"]) == record["runtime_start"]
        ):
            raise VPNError  # An alive HTTP owner must join pools before retiring its fence.
        network = Network(entry.name, entry)
        for key in ("token", "interface", "table", "priority", "tag"):
            if record[key] != getattr(network, key):
                raise VPNError
        for key in (
            "address",
            "link_attempted",
            "rule_attempted",
            "fence_attempted",
            "routes",
            "published",
            "runtime_pid",
            "runtime_start",
        ):
            setattr(network, key, record[key])
        network.client_pid = record["client_pid"]
        network.client_start = record["client_start"]
        if (
            network.client_pid is not None
            and process_start(network.client_pid) == network.client_start
        ):
            os.kill(network.client_pid, signal.SIGTERM)
            end = time.monotonic() + COMMAND_SECONDS
            while process_start(network.client_pid) == network.client_start:
                state = (
                    Path(f"/proc/{network.client_pid}/stat")
                    .read_text()
                    .rsplit(")", 1)[1]
                    .split()[0]
                )
                if state == "Z":
                    break
                if time.monotonic() >= end:
                    raise VPNError
                time.sleep(0.01)
        network.close()
        shutil.rmtree(entry)


if __name__ == "__main__":
    raise SystemExit(main())
