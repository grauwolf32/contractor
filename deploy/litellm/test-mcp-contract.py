"""Own the disposable pinned LiteLLM MCP contract stand and reject skipped cases."""

from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import uuid
import xml.etree.ElementTree as ET
from importlib.metadata import version
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
IMAGE = (
    "ghcr.io/berriai/litellm:main-stable@"
    "sha256:2e8517e2bed423c50ab7e40fb1ac0a9cbe62a764e9d65161d871fb6a9bf75a2d"
)
POSTGRES = (
    "docker.io/library/postgres:17-alpine@"
    "sha256:18cfe3ef5e6815560c98237d6216d1e5119702fb0f3894c8785dd58b8bbe5d73"
)
ADMIN = "sk-contractor-mcp-fixture-admin"


def podman(*args: str, timeout: int = 120) -> str:
    result = subprocess.run(["podman", *args], capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        # Container output can contain generated credentials. Retain no raw diagnostics.
        raise RuntimeError(f"fixture container operation {args[0]} failed ({result.returncode})")
    return result.stdout.strip()


def ready(url: str, seconds: int) -> None:
    deadline = time.monotonic() + seconds
    with httpx.Client(trust_env=False, timeout=2, follow_redirects=False) as client:
        while time.monotonic() < deadline:
            try:
                if client.get(url).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
    raise RuntimeError("fixture service readiness deadline expired")


def source_state():
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    paths = subprocess.check_output(
        ["git", "ls-files", "-m", "-o", "--exclude-standard"], cwd=ROOT, text=True
    ).splitlines()
    return commit, {
        path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
        if (ROOT / path).is_file()
        else None
        for path in sorted(set(paths))
    }


def main(release=None) -> int:
    output = ROOT / "reports/litellm-mcp-contract.json"
    output.unlink(missing_ok=True)
    tested_source = source_state()
    # Never turn an absent pin into an unbounded pull during qualification.
    # Provision images on the selected engine before starting this gate.
    for pinned_image in (IMAGE, POSTGRES):
        podman("image", "exists", pinned_image, timeout=10)
    prefix = "contractor-mcp-contract-" + uuid.uuid4().hex[:12]
    names = {role: prefix + "-" + role for role in ("db", "proxy", "fixture")}
    network, volume = prefix + "-net", prefix + "-data"
    failure = None
    evidence = None
    created = []
    database_ready = False
    database_dropped = False
    owned_databases = ["litellm"]

    def interrupted(signum, frame):
        raise KeyboardInterrupt("MCP qualification interrupted")

    previous_handlers = {
        sig: signal.signal(sig, interrupted) for sig in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        created.append(("network", network))
        podman("network", "create", network)
        created.append(("volume", volume))
        podman("volume", "create", volume)
        podman(
            "run",
            "-d",
            "--name",
            names["db"],
            "--network",
            network,
            "--network-alias",
            "database",
            "-p",
            "127.0.0.1::5432",
            "-e",
            "POSTGRES_PASSWORD=fixture-password",
            "-e",
            "POSTGRES_DB=litellm",
            "-v",
            volume + ":/var/lib/postgresql/data:Z",
            POSTGRES,
        )
        for _attempt in range(60):
            result = subprocess.run(
                [
                    "podman",
                    "exec",
                    names["db"],
                    "pg_isready",
                    "-U",
                    "postgres",
                    "-d",
                    "litellm",
                ],
                capture_output=True,
                timeout=5,
            )
            if result.returncode == 0:
                database_ready = True
                break
            time.sleep(0.5)
        else:
            raise RuntimeError("fixture database readiness deadline expired")
        fixture_dir = ROOT / "testdata/litellm-mcp"
        podman(
            "run",
            "-d",
            "--name",
            names["fixture"],
            "--network",
            network,
            "--network-alias",
            "fixture",
            "-p",
            "127.0.0.1::8000",
            "-v",
            str(fixture_dir / "service.py") + ":/fixture.py:ro,Z",
            "--entrypoint",
            "python",
            IMAGE,
            "/fixture.py",
        )
        fixture_url = "http://" + podman("port", names["fixture"], "8000/tcp")
        ready(fixture_url + "/state", 30)
        podman(
            "run",
            "-d",
            "--name",
            names["proxy"],
            "--network",
            network,
            "-p",
            "127.0.0.1::4000",
            "-e",
            "LITELLM_MASTER_KEY=" + ADMIN,
            "-e",
            "LITELLM_SALT_KEY=sk-contractor-mcp-fixture-salt",
            "-e",
            "DATABASE_URL=postgresql://postgres:fixture-password@database:5432/litellm",
            "-v",
            str(fixture_dir / "config.yaml") + ":/app/config.yaml:ro,Z",
            IMAGE,
            "--config",
            "/app/config.yaml",
            "--host",
            "0.0.0.0",
            "--port",
            "4000",
        )
        proxy_url = "http://" + podman("port", names["proxy"], "4000/tcp")
        ready(proxy_url + "/health/liveliness", 120)
        with tempfile.TemporaryDirectory(prefix="contractor-mcp-results-") as temporary:
            report = Path(temporary) / "results.xml"
            observations = Path(temporary) / "observations.json"
            environment = dict(
                os.environ,
                CONTRACTOR_MCP_PROXY_URL=proxy_url,
                CONTRACTOR_MCP_FIXTURE_URL=fixture_url,
                CONTRACTOR_MCP_ADMIN=ADMIN,
                CONTRACTOR_MCP_OBSERVATIONS=str(observations),
                PYTHONPATH=str(ROOT / "runtime/tests"),
            )
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-W",
                    "error",
                    "--confcutdir=runtime/tests",
                    "runtime/tests/contract_litellm_mcp.py",
                    "--junitxml=" + str(report),
                ],
                cwd=ROOT,
                env=environment,
                timeout=180,
            )
            if result.returncode:
                raise RuntimeError(f"MCP qualification failed (pytest exit {result.returncode})")
            suites = list(ET.parse(report).getroot().iter("testsuite"))
            tests = sum(int(s.get("tests", "0")) for s in suites)
            skips = sum(int(s.get("skipped", "0")) for s in suites)
            if tests != 17 or skips:
                raise RuntimeError("MCP qualification requires all seventeen unskipped cases")
            versions = json.loads(
                podman(
                    "exec",
                    names["proxy"],
                    "python",
                    "-c",
                    "import json; from importlib.metadata import version; "
                    'print(json.dumps({name: version(name) for name in ("litellm", "mcp")}))',
                )
            )
            if versions != {"litellm": "1.85.0", "mcp": "1.26.0"}:
                raise RuntimeError("pinned Gateway package versions changed")
            source_commit, source_updates = tested_source
            evidence = {
                "schemaVersion": 1,
                "sourceCommit": source_commit,
                "sourceUpdates": source_updates,
                "litellmImage": IMAGE,
                "postgresImage": POSTGRES,
                "proxyPackages": versions,
                "runtimePackages": {name: version(name) for name in ("google-adk", "mcp")},
                "tests": tests,
                "skips": skips,
                "cases": [case.get("name") for case in ET.parse(report).getroot().iter("testcase")],
                "observations": json.loads(observations.read_text()),
            }
            if release is not None:
                owned_databases.append("contractor_v61")
                podman("exec", names["db"], "createdb", "-U", "postgres", "contractor_v61")
                database_url = (
                    "postgresql://postgres:fixture-password@"
                    + podman("port", names["db"], "5432/tcp")
                    + "/contractor_v61?sslmode=disable"
                )
                evidence["product"] = release(proxy_url, fixture_url, database_url)
            if source_state() != tested_source:
                raise RuntimeError("qualification source changed while tests were running")
            evidence["sourceStableDuringTests"] = True
    except Exception as error:
        failure = error
    finally:
        cleanup_errors = []
        for name in (names["proxy"], names["fixture"]):
            try:
                podman("rm", "-f", "--time", "5", "--ignore", name, timeout=20)
            except Exception:
                cleanup_errors.append("container")
        if database_ready:
            try:
                for database in owned_databases:
                    podman(
                        "exec",
                        names["db"],
                        "psql",
                        "-U",
                        "postgres",
                        "-d",
                        "postgres",
                        "-v",
                        "ON_ERROR_STOP=1",
                        "-c",
                        f"DROP DATABASE IF EXISTS {database} WITH (FORCE)",
                    )
                remaining = podman(
                    "exec",
                    names["db"],
                    "psql",
                    "-U",
                    "postgres",
                    "-d",
                    "postgres",
                    "-tAc",
                    "SELECT count(*) FROM pg_database "
                    "WHERE datname IN ('litellm', 'contractor_v61')",
                )
                if remaining != "0":
                    raise RuntimeError("owned fixture database removal was not confirmed")
                database_dropped = True
            except Exception:
                cleanup_errors.append("database")
        try:
            podman("rm", "-f", "--time", "5", "--ignore", names["db"], timeout=20)
        except Exception:
            cleanup_errors.append("database container")
        for kind, name in reversed(created):
            try:
                exists = subprocess.run(
                    ["podman", kind, "exists", name], capture_output=True, timeout=10
                ).returncode
                if exists == 0:
                    podman(kind, "rm", name, timeout=20)
                elif exists != 1:
                    raise RuntimeError("owned fixture resource lookup failed")
            except Exception:
                cleanup_errors.append(kind)
        for sig, previous in previous_handlers.items():
            signal.signal(sig, previous)
        if cleanup_errors:
            raise RuntimeError("fixture cleanup unconfirmed: " + ", ".join(cleanup_errors))
    if failure is not None:
        raise failure
    if evidence is None:
        raise RuntimeError("MCP qualification produced no evidence")
    if not database_dropped:
        raise RuntimeError("owned fixture database removal was not confirmed")
    evidence["databaseDropped"] = True
    evidence["cleanupConfirmed"] = True
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps({"tests": evidence["tests"], "skips": 0, "cleanupConfirmed": True}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
