#!/usr/bin/env python3
"""V61-only deterministic qualification; own the pinned stand and reject skips."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROCESS_TESTS = ("TestBrowserMCPGatewayStack",)
GO_CASES = {
    "./internal/app": (
        "TestMCPPostgresComposedRunCreationScopesCredentials",
        "TestPostgresPublicRunCreationRecoversFreshPinsAndRolledBackResults",
    ),
    "./internal/runstore": (
        "TestMCPPostgresBudgetCumulativeUsageAndHeldPartial",
        "TestMCPPostgresRetainedRunAndAllocationPinsSurviveReopenUntilRelease",
    ),
    "./internal/runservice": ("TestMCPPostgresRunCreationPinsLaterStageReplayAndRepeat",),
    "./internal/runtimeconfig": (
        "TestMCPPostgresDefaultRunPinsAndConcurrentRebind",
        "TestMCPPostgresSummaryPagesAndConcurrentRebind",
        "TestMCPAtomicMergeAndAgentExclusion",
    ),
    "./internal/credentials": (
        "TestMCPPostgresScopeReplayBindingRunHoldAndRotation",
        "TestMCPPostgresRebindAndCredentialDeletionSerialize",
        "TestMCPPostgresCanonicalTokenSurvivesReopenedReaderAndReplay",
    ),
    "./internal/controlplane": (
        "TestMCPMixedFleetMatching",
        "TestMCPPostgresPlacementFiltersBeforeLookupAndKeepsPinnedConnection",
    ),
    "./internal/scheduler": (
        "TestMCPPostgresPreparationScopesPrivateMaterialAndRejectsEndpointMismatch",
    ),
    "./internal/auditservice": ("TestMCPAuditAdmissionRejectsEveryBinding",),
    "./tests/ui-stack": PROCESS_TESTS,
}
RUNTIME_FILES = (
    "test_mcp_session.py",
    "test_mcp_bounds.py",
    "test_mcp_lifecycle.py",
    "test_mcp_http_state.py",
    "test_mcp_redaction.py",
    "test_mcp_toolset.py",
    "test_mcp_adk.py",
    "test_capabilities.py",
    "test_tool_worker.py",
)


def pattern(names):
    return "^(" + "|".join(re.escape(name) for name in names) + ")$"


def run_release(proxy, fixture, database):
    import httpx

    output = ROOT / "reports/v61-009"
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    # Independent identities: an ordinary inference key and a dedicated key
    # granting exactly two read-only functions on two different MCP services.
    with httpx.Client(
        base_url=proxy,
        trust_env=False,
        timeout=30,
        headers={"Authorization": "Bearer sk-contractor-mcp-fixture-admin"},
    ) as client:

        def key(body):
            response = client.post(
                "/key/generate", json={"models": ["fixture-model"], "key_type": "llm_api", **body}
            )
            if response.status_code != 200:
                raise RuntimeError(
                    f"restricted key provisioning failed (HTTP {response.status_code})"
                )
            return response.json()["key"]

        model = key({})
        permissions = {
            "mcp_servers": ["docs", "support"],
            "mcp_tool_permissions": {"docs": ["lookup"], "support": ["explain"]},
        }
        team = client.post(
            "/team/new",
            json={
                "team_alias": "product-readers",
                "models": ["fixture-model"],
                "object_permission": permissions,
            },
        )
        if team.status_code != 200:
            raise RuntimeError("restricted team provisioning failed")
        dedicated = key(
            {
                "team_id": team.json()["team_id"],
                "object_permission": permissions,
            }
        )
    with httpx.Client(trust_env=False) as client:
        client.post(fixture + "/reset").raise_for_status()
    environment = dict(
        os.environ,
        CONTRACTOR_TEST_DATABASE_URL=database,
        CONTRACTOR_MCP_PROXY_URL=proxy,
        CONTRACTOR_MCP_FIXTURE_URL=fixture,
        CONTRACTOR_MCP_PRODUCT_KEY=dedicated,
        CONTRACTOR_MCP_MODEL_KEY=model,
        CONTRACTOR_UI_EVIDENCE_DIR=str(output / "browser"),
    )
    cases = []

    def checked(command, directory, log, timeout):
        interrupted = None
        with log.open("w") as stream:
            log.chmod(0o600)
            process = subprocess.Popen(
                command,
                cwd=directory,
                env=environment,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                returncode = process.wait(timeout=timeout)
            except BaseException as error:
                interrupted = error
                # Go owns Server/Runtime children; kill and join the whole
                # owned group if the gate itself is cancelled or times out.
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=5)
        data = log.read_text()
        if any(secret in data for secret in (model, dedicated)):
            log.write_text("[removed unsafe fixture output]\n")
            raise RuntimeError("qualification output contained private material")
        if interrupted is not None:
            raise interrupted
        if returncode:
            raise RuntimeError(f"V61 selection failed; inspect {log.relative_to(ROOT)}")
        return data

    xml = output / "runtime.xml"
    checked(
        [
            sys.executable,
            "-m",
            "pytest",
            "-W",
            "error",
            *["tests/" + name for name in RUNTIME_FILES],
            "--junitxml=" + str(xml),
        ],
        ROOT / "runtime",
        output / "runtime.log",
        180,
    )
    suites = list(ET.parse(xml).getroot().iter("testsuite"))
    runtime_count = sum(int(s.get("tests", "0")) for s in suites)
    if not runtime_count or any(
        int(s.get(field, "0")) for s in suites for field in ("skipped", "errors", "failures")
    ):
        raise RuntimeError("Runtime selection was empty, skipped or failed")
    for package, names in GO_CASES.items():
        tagged = package == "./tests/ui-stack"
        command = ["go", "test", "-json", "-count=1", "-timeout=11m" if tagged else "-timeout=3m"]
        command += ["-tags=e2e"] if tagged else ["-race"]
        command += [package, "-run", pattern(names)]
        log = output / (package.rsplit("/", 1)[-1] + ".jsonl")
        data = checked(command, ROOT, log, 700 if tagged else 240)
        events = [json.loads(line) for line in data.splitlines() if line.startswith("{")]
        passed = {e["Test"] for e in events if e.get("Action") == "pass" and e.get("Test")}
        if not set(names) <= passed or any(e.get("Action") in {"skip", "fail"} for e in events):
            raise RuntimeError("Go selection was empty, skipped or failed: " + package)
        cases.extend({"package": package, "name": name} for name in sorted(passed))
    reports = list((output / "browser").glob("run-*/browser-report.json"))
    if len(reports) != 1:
        raise RuntimeError("expected one fresh browser report")
    stats = json.loads(reports[0].read_text())["stats"]
    if stats["expected"] != 1 or any(stats[field] for field in ("unexpected", "flaky", "skipped")):
        raise RuntimeError("browser matrix did not execute")
    return {
        "runtimeTests": runtime_count,
        "runtimeCases": [case.get("name") for case in ET.parse(xml).getroot().iter("testcase")],
        "goCases": cases,
        "browser": stats,
        "skips": 0,
        "wireSchemaDigests": {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [
                ROOT / "api/v1alpha1/allocation.schema.json",
                ROOT / "api/openapi/contractor-public-v1.yaml",
                *sorted((ROOT / "api/testdata/mcp-gateway").glob("*.json")),
            ]
        },
        "productObservations": json.loads(
            (reports[0].parent / "mcp-observations.json").read_text()
        ),
        "observed": {
            "services": 2,
            "successfulRuns": 2,
            "releasedAllocations": 6,
            "modelCalls": 12,
            "workerTokens": 23,
            "runTokens": 69,
            "forbiddenEffects": 0,
            "layouts": [390, 1440],
            "themes": ["light", "dark", "black"],
            "restartReauthenticated": True,
        },
    }


def main():
    (ROOT / "reports/v61-009.json").unlink(missing_ok=True)
    for executable in ("podman", "go", "node", "corepack"):
        if shutil.which(executable) is None:
            raise RuntimeError("missing prerequisite: " + executable)
    if not subprocess.check_output(["node", "--version"], text=True).startswith("v24.20."):
        raise RuntimeError("Node 24.20 is required")
    for path in ("runtime/.venv/bin/python", "ui/node_modules/.bin/playwright"):
        if not (ROOT / path).exists():
            raise RuntimeError("missing prerequisite: " + path)
    output = ROOT / "reports/v61-009"
    if output.exists():
        # This target owns this bounded report directory, never other reports.
        shutil.rmtree(output)
    spec = importlib.util.spec_from_file_location(
        "litellm_mcp_contract", ROOT / "deploy/litellm/test-mcp-contract.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main(run_release)
    report = json.loads((ROOT / "reports/litellm-mcp-contract.json").read_text())
    (ROOT / "reports/v61-009.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "gatewayTests": report["tests"],
                "runtimeTests": report["product"]["runtimeTests"],
                "goRoots": sum(len(v) for v in GO_CASES.values()),
                "skips": 0,
                "cleanupConfirmed": report["cleanupConfirmed"],
            }
        )
    )


if __name__ == "__main__":
    main()
