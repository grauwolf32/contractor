"""Verify the shipped installer and processes in a disposable Linux directory."""

import json
import os
import pty
import secrets
import select
import signal
import subprocess
import tarfile
import tempfile
import time
from http.client import HTTPConnection, HTTPException
from pathlib import Path


def registered():
    conn = HTTPConnection("127.0.0.1", 8080, timeout=2)
    try:
        token = Path("contractor/.local/secrets/api-token").read_text().strip()
        conn.request(
            "GET",
            "/v1/operations/runtime-agents?limit=2",
            headers={"Authorization": f"Bearer {token}"},
        )
        response = conn.getresponse()
        return response.status == 200 and len(json.load(response)["items"]) == 1
    except (OSError, HTTPException):
        return False
    finally:
        conn.close()


def run_stack(command, first):
    # The real password command requires a controlling terminal, including in CI.
    pid, fd = pty.fork()
    if pid == 0:
        os.execvp(command[0], command)
    password = secrets.token_urlsafe(24).encode()
    prompts = [b"Password: ", b"Repeat password: "] if first else []
    output = b""
    deadline = time.monotonic() + 180
    try:
        while time.monotonic() < deadline:
            if select.select([fd], [], [], 0.5)[0]:
                data = os.read(fd, 8192)
                if not data:
                    raise RuntimeError("stack exited during startup")
                output = (output + data)[-8192:]
                if prompts and prompts[0] in output:
                    prompts.pop(0)
                    os.write(fd, password + b"\n")
                    output = b""
            if not prompts and registered():
                break
        else:
            raise TimeoutError("no registered Runtime")
    except Exception:
        print(output.replace(password, b"[redacted]").decode(errors="replace"))
        raise
    finally:
        os.kill(pid, signal.SIGTERM)
        deadline = time.monotonic() + 65
        while time.monotonic() < deadline:
            child, status = os.waitpid(pid, os.WNOHANG)
            if child:
                break
            time.sleep(0.2)
        else:
            os.killpg(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            raise TimeoutError("shutdown timed out")
        os.close(fd)
    if (
        os.waitstatus_to_exitcode(status) != 143
        or Path("contractor/.local/postgres/postmaster.pid").exists()
        or registered()
    ):
        raise RuntimeError("stack failed to shut down")


def reject(command, expected):
    result = subprocess.run(command, capture_output=True, check=False, timeout=15)
    if result.returncode == 0 or expected not in result.stderr + result.stdout:
        raise RuntimeError(f"expected installer rejection: {expected!r}")


def install_command(installer, archive):
    # Keep GitHub out of the smoke test. For a tag, exercise the download
    # path before publishing and require the exact tag URL at the curl boundary.
    if os.environ.get("GITHUB_REF_TYPE") == "tag":
        repo = os.environ["GITHUB_REPOSITORY"]
        tag = os.environ["GITHUB_REF_NAME"]
        os.environ["EXPECTED_URL"] = (
            f"https://github.com/{repo}/releases/download/{tag}/{archive.name}"
        )
        os.environ["TEST_ARCHIVE"] = str(archive)
        curl = Path("curl")
        curl.write_text("""#!/bin/bash
set -eu
while (( $# )); do
    case "$1" in
        -o) output=$2; shift ;;
        https://*) url=$1 ;;
    esac
    shift
done
[[ $url == "$EXPECTED_URL" ]]
cp "$TEST_ARCHIVE" "$output"
""")
        curl.chmod(0o700)
        os.environ["PATH"] = f"{Path.cwd()}:{os.environ['PATH']}"
    else:
        Path(archive.name).symlink_to(archive)
    return installer


def check_archive(archive):
    # Limit the check to our wheel. Bundled Python has its own pip provenance.
    prefix = "contractor/python/lib/python3.13/site-packages/contractor_runtime-"
    metadata = 0
    has_lock = False
    fixtures = ("contractor/configs/e2e/", "contractor/configs/fixtures/")
    with tarfile.open(archive, "r|gz") as package:
        for member in package:
            if member.name.startswith(fixtures):
                raise RuntimeError(f"source-only fixture in package: {member.name}")
            if (
                member.name == "contractor/configs/catalog.lock.json"
                and member.isfile()
            ):
                has_lock = True
            if not member.name.startswith(prefix):
                continue
            if member.name.endswith(".dist-info/direct_url.json"):
                raise RuntimeError("Runtime records a direct wheel URL in the archive")
            if member.isfile() and member.name.endswith(".dist-info/METADATA"):
                metadata += 1
    if not has_lock:
        raise RuntimeError("missing catalog lock in the archive")
    if metadata != 1:
        raise RuntimeError("expected exactly one Runtime distribution in the archive")


dist = Path("dist").resolve()
archive = dist / "contractor-linux-amd64.tgz"
check_archive(archive)
with tempfile.TemporaryDirectory() as work:
    os.chdir(work)
    installer = ["bash", str(dist / "install.sh")]
    Path("bad.tgz").write_bytes(b"bad")
    reject([*installer, "bad.tgz"], b"FAILED")
    if Path("contractor").exists():
        raise RuntimeError("corrupt archive installed")
    run_stack(install_command(installer, archive), first=True)
    state = Path("contractor/.local")
    saved = [
        state / name
        for name in (
            "secrets/api-token",
            "secrets/local-auth.yaml",
            "pki/ca.crt",
            "postgres/PG_VERSION",
        )
    ]
    original = [(p.stat().st_ino, p.read_bytes()) for p in saved]
    reject(installer, b"Destination exists")
    run_stack(["./contractor/start.sh"], first=False)
    if original != [(p.stat().st_ino, p.read_bytes()) for p in saved]:
        raise RuntimeError("state replaced on restart")
print("Installer integrity, first registration, shutdown and restart passed.")
