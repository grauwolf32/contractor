"""Prepare launchd supervision and probe operator-selected existing demo SSH routes.

Concrete SSH/probe argv stay in the private route file. This tool never starts a
Server/Runtime or replaces a running route; handover is an idle-stand operation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import plistlib
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from deploy.hybrid.common import secure_write, ssh_target


def route_config(path):
    if path.stat().st_size > 128 * 1024:
        raise ValueError("route configuration exceeds byte bound")
    rows = json.loads(path.read_bytes())["routes"]
    if not isinstance(rows, list) or not 1 <= len(rows) <= 4:
        raise ValueError("one to four existing routes required")
    result = []
    for row in rows:
        host = ssh_target(row["host"])
        commands = {}
        for field in ("command", "probeCommand"):
            argv = row[field]
            if (
                not isinstance(argv, list)
                or not 1 <= len(argv) <= 128
                or any(not isinstance(a, str) or not a or "\0" in a for a in argv)
                or sum(len(a.encode()) for a in argv) > 16 * 1024
            ):
                raise ValueError("bounded operator argv required")
            commands[field] = argv
        command = commands["command"]
        if (
            command[0] != "/usr/bin/ssh"
            or "-N" not in command
            or not {"BatchMode=yes", "ExitOnForwardFailure=yes"}.issubset(command)
        ):
            raise ValueError("foreground noninteractive SSH forwarding required")
        result.append({"host": host, **commands})
    if len({r["host"] for r in result}) != len(result):
        raise ValueError("duplicate route host")
    return result


def route_pin(rows):
    raw = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def label(host):
    return "com.contractor.demo.route." + ssh_target(host)


def prepare(rows, output):
    output.mkdir(parents=True, mode=0o700, exist_ok=True)
    for row in rows:
        service = label(row["host"])
        doc = {
            "Label": service,
            "ProgramArguments": row["command"],
            "RunAtLoad": True,
            "KeepAlive": True,
            "ThrottleInterval": 10,
            "ExitTimeOut": 10,
            "ProcessType": "Background",
            "StandardOutPath": str(output / (service + ".stdout.log")),
            "StandardErrorPath": str(output / (service + ".stderr.log")),
        }
        secure_write(output / (service + ".plist"), plistlib.dumps(doc).decode())


def check(rows):
    def probe(row):
        try:
            # Each probe must test the actual remote callback/Gateway/trace path,
            # not merely a local listening socket. No response body is retained.
            service = subprocess.run(
                ["launchctl", "print", f"gui/{os.getuid()}/{label(row['host'])}"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=2,
                check=False,
            )
            if service.returncode:
                return False
            return (
                subprocess.run(
                    row["probeCommand"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=10,
                    check=False,
                ).returncode
                == 0
            )
        except (OSError, subprocess.TimeoutExpired):
            return False

    with ThreadPoolExecutor(max_workers=4) as pool:
        return all(list(pool.map(probe, rows)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "pin", "check"])
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sha256")
    args = parser.parse_args()
    rows = route_config(args.file)
    pin = route_pin(rows)
    if args.sha256 is not None and args.sha256 != pin:
        raise ValueError("route configuration changed")
    if args.action == "prepare":
        if args.output is None or not args.output.is_absolute():
            raise ValueError("absolute private service output directory required")
        prepare(rows, args.output)
    elif args.action == "check" and not check(rows):
        raise RuntimeError("demo route unavailable; do not admit new eval members")
    print(json.dumps({"sha256": pin, "routes": len(rows)}))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        raise SystemExit(
            "route configuration or health check failed; inspect private service logs"
        ) from None
