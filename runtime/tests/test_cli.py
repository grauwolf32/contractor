from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import selectors
import socket
import ssl
import subprocess
import sys
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import grpc
import pytest
from fakes.allocation import allocation_context
from fakes.control import ScriptedControl, control_response
from test_grpc_interop import go_client as go_client

import contractor_runtime.cli as runtime_cli
from contractor_runtime._grpc_metadata import ControlRPCError
from contractor_runtime.contracts.registration import HeartbeatResponse
from contractor_runtime.contracts.settings import RuntimeSettings
from contractor_runtime.contracts.shared_config import SharedConfig
from contractor_runtime.control_client import RegistrationRejectedError
from contractor_runtime.core.target_policy import (
    TargetDenied,
    parse_allowed_networks,
)
from contractor_runtime.settings import Settings
from contractor_runtime.state import ProcessState, RuntimeState
from contractor_runtime.work_root_lock import hold_work_roots


@pytest.mark.parametrize("reply", ["inflight", "ack", "failure"])
def test_shutdown_cancels_inflight_heartbeat_and_stops_listener(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reply: str
) -> None:
    async def scenario() -> None:
        settings = make_settings(tmp_path)
        state = RuntimeState(instance_id="runtime-cli")
        stop = asyncio.Event()
        transport = InflightTransport()
        ready = asyncio.Event()
        if reply != "inflight":

            async def heartbeat(payload):
                transport.heartbeat_started.set()
                await ready.wait()
                if reply == "failure":
                    raise ControlRPCError(
                        grpc.StatusCode.INVALID_ARGUMENT, "invalid_request", False, "request_1"
                    )
                return control_response(
                    HeartbeatResponse,
                    {
                        "apiVersion": "contractor/v1alpha1",
                        "ackSeq": payload["heartbeatSeq"],
                        "action": "continue",
                        "allocationActions": [],
                    },
                )

            monkeypatch.setattr(transport, "heartbeat", heartbeat)
        fake_server = FakeServer()
        monkeypatch.setattr(
            runtime_cli,
            "runtime_agent_client_context",
            lambda **_: ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT),
        )
        monkeypatch.setattr(
            runtime_cli,
            "runtime_agent_server_context",
            lambda **_: ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER),
        )
        monkeypatch.setattr(runtime_cli, "log_runtime_certificate_expiry", lambda *_, **__: None)

        task = asyncio.create_task(
            runtime_cli.serve(
                settings,
                state=state,
                transport=transport,
                stop_requested=stop,
                server_factory=lambda _: fake_server,  # type: ignore[arg-type,return-value]
                install_signal_handlers=False,
            )
        )
        # Startup includes threaded filesystem policy and application setup;
        # this guard detects hangs rather than imposing a startup benchmark.
        await asyncio.wait_for(transport.heartbeat_started.wait(), timeout=10)
        ready.set()
        stop.set()
        if reply == "failure":
            with pytest.raises(ControlRPCError):
                await asyncio.wait_for(task, timeout=2)
        else:
            await asyncio.wait_for(task, timeout=2)
        assert transport.heartbeat_cancelled == (reply == "inflight")
        assert fake_server.stopped
        assert (await state.snapshot()).process_state is ProcessState.STOPPING
        await asyncio.sleep(0)
        current = asyncio.current_task()
        leaked = [
            pending
            for pending in asyncio.all_tasks()
            if pending is not current and not pending.done()
        ]
        assert leaked == []

    asyncio.run(scenario())


class ConfigTransport(ScriptedControl):
    async def bootstrap(self) -> SharedConfig:
        return control_response(
            SharedConfig, (Path(__file__).parent / "testdata/shared-config.json").read_bytes()
        )


class RejectingTransport(ConfigTransport):
    """A Control Plane that rejects every registration permanently."""

    def __init__(self) -> None:
        self.calls = 0

    async def exchange(self, _: str, __: Mapping[str, Any]) -> Mapping[str, Any]:
        self.calls += 1
        raise ControlRPCError(
            grpc.StatusCode.INVALID_ARGUMENT, "invalid_request", False, "request_1"
        )


def test_permanent_registration_rejection_fails_startup_and_stops_listener(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        state = RuntimeState(instance_id="runtime-rejected")
        transport = RejectingTransport()
        fake_server = FakeServer()
        monkeypatch.setattr(
            runtime_cli,
            "runtime_agent_client_context",
            lambda **_: ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT),
        )
        monkeypatch.setattr(
            runtime_cli,
            "runtime_agent_server_context",
            lambda **_: ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER),
        )
        monkeypatch.setattr(runtime_cli, "log_runtime_certificate_expiry", lambda *_, **__: None)

        with pytest.raises(
            RegistrationRejectedError, match=r"status StatusCode\.INVALID_ARGUMENT invalid_request"
        ):
            await asyncio.wait_for(
                runtime_cli.serve(
                    make_settings(tmp_path),
                    state=state,
                    transport=transport,
                    server_factory=lambda _: fake_server,  # type: ignore[arg-type,return-value]
                    install_signal_handlers=False,
                ),
                timeout=5,
            )
        assert transport.calls == 1
        assert fake_server.stopped
        assert (await state.snapshot()).process_state is ProcessState.STOPPING
        await asyncio.sleep(0)
        current = asyncio.current_task()
        leaked = [
            pending
            for pending in asyncio.all_tasks()
            if pending is not current and not pending.done()
        ]
        assert leaked == []

    asyncio.run(scenario())


def test_main_reports_permanent_registration_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    async def rejected(_: Settings) -> None:
        raise RegistrationRejectedError(
            ControlRPCError(grpc.StatusCode.INVALID_ARGUMENT, "invalid_request", False, "request_1")
        )

    monkeypatch.setattr(runtime_cli, "parse_settings", lambda _: make_settings(tmp_path))
    monkeypatch.setattr(runtime_cli, "configure_logging", lambda _: None)
    monkeypatch.setattr(runtime_cli, "serve", rejected)
    with (
        caplog.at_level(logging.ERROR, logger="contractor_runtime.cli"),
        pytest.raises(SystemExit) as exit_info,
    ):
        runtime_cli.main([])
    assert exit_info.value.code == 1
    messages = [record.getMessage() for record in caplog.records]
    assert any(
        "runtime agent failed: Control Plane rejected the Runtime Agent registration "
        "permanently (status StatusCode.INVALID_ARGUMENT invalid_request, request request_1)"
        in message
        for message in messages
    ), messages
    assert not any("labels cannot be registered" in message for message in messages)


def test_startup_orphan_cleanup_runs_off_the_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class CleanupObserved(Exception):
        pass

    async def scenario() -> None:
        loop_thread = threading.get_ident()
        cleanup_threads: list[int] = []

        def observe_cleanup(_: Path) -> None:
            cleanup_threads.append(threading.get_ident())
            raise CleanupObserved

        monkeypatch.setattr(runtime_cli, "cleanup_orphan_workdirs", observe_cleanup)
        with pytest.raises(CleanupObserved):
            await runtime_cli.serve(
                make_settings(tmp_path), transport=ConfigTransport(), install_signal_handlers=False
            )
        assert cleanup_threads and cleanup_threads[0] != loop_thread

    asyncio.run(scenario())


def test_cancelled_startup_holds_root_lock_until_cleanup_thread_finishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        settings = make_settings(tmp_path)
        started = threading.Event()
        release = threading.Event()

        def delayed_cleanup(_: Path) -> None:
            started.set()
            assert release.wait(timeout=5)

        monkeypatch.setattr(runtime_cli, "cleanup_orphan_workdirs", delayed_cleanup)
        task = asyncio.create_task(
            runtime_cli.serve(settings, transport=ConfigTransport(), install_signal_handlers=False)
        )
        try:
            assert await asyncio.to_thread(started.wait, 2)
            task.cancel()
            await asyncio.sleep(0)
            with (
                pytest.raises(RuntimeError, match="scratch work root in use"),
                hold_work_roots(settings.work_root, None),
            ):
                pass
        finally:
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
        with hold_work_roots(settings.work_root, None):
            pass

    asyncio.run(scenario())


def test_main_reports_work_root_lock_contention(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    settings = make_settings(tmp_path)
    monkeypatch.setattr(runtime_cli, "parse_settings", lambda _: settings)
    monkeypatch.setattr(runtime_cli, "configure_logging", lambda _: None)
    with (
        hold_work_roots(settings.work_root, None),
        caplog.at_level(logging.ERROR, logger="contractor_runtime.cli"),
        pytest.raises(SystemExit) as exit_info,
    ):
        runtime_cli.main([])
    assert exit_info.value.code == 1
    assert any("scratch work root in use" in record.message for record in caplog.records)


def test_main_reports_unsafe_work_root_mode_distinctly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    settings = make_settings(tmp_path)
    # An operator-created root with a default umask is not private.
    settings.work_root.mkdir()
    settings.work_root.chmod(0o755)
    monkeypatch.setattr(runtime_cli, "parse_settings", lambda _: settings)
    monkeypatch.setattr(runtime_cli, "configure_logging", lambda _: None)
    with (
        caplog.at_level(logging.ERROR, logger="contractor_runtime.cli"),
        pytest.raises(SystemExit) as exit_info,
    ):
        runtime_cli.main([])
    assert exit_info.value.code == 1
    messages = [record.getMessage() for record in caplog.records]
    assert any(
        f"scratch work root unsafe: {settings.work_root}: " in message
        and "with mode 0700, found" in message
        and "mode 0755" in message
        for message in messages
    ), messages
    assert not any("in use" in message for message in messages)


def test_process_sigterm_during_real_mtls_heartbeat_exits_cleanly(
    tmp_path: Path, go_client
) -> None:
    pki = generate_pki(tmp_path / "pki")
    control = subprocess.Popen(
        [str(go_client)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    process = None
    try:
        control.stdin.write(
            json.dumps(
                {
                    "CA": str(pki["ca"]),
                    "Certificate": str(pki["control_plane_certificate"]),
                    "Key": str(pki["control_plane_key"]),
                    "Mode": "control-block-heartbeat",
                }
            )
            + "\n"
        )
        control.stdin.flush()
        with selectors.DefaultSelector() as ready:
            ready.register(control.stdout, selectors.EVENT_READ)
            assert ready.select(timeout=10), "Control Plane did not start"
            startup = control.stdout.readline()
            assert startup, control.stderr.read()
            control_port = json.loads(startup)["port"]
            runtime_port = unused_tcp_port()
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "contractor_runtime",
                    "--control-plane-url",
                    f"https://localhost:{control_port}",
                    "--advertised-control-url",
                    f"https://localhost:{runtime_port}",
                    "--advertised-a2a-url",
                    f"https://localhost:{runtime_port}",
                    "--ca-file",
                    str(pki["ca"]),
                    "--certificate-file",
                    str(pki["agent_certificate"]),
                    "--private-key-file",
                    str(pki["agent_key"]),
                    "--listen",
                    f"127.0.0.1:{runtime_port}",
                    "--work-root",
                    str(tmp_path / "work"),
                    "--request-timeout-seconds",
                    "30",
                    "--shutdown-grace-seconds",
                    "2",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            assert ready.select(timeout=10), "Runtime Agent did not begin its heartbeat"
            assert json.loads(control.stdout.readline()) == {"heartbeat": True}
        process.terminate()
        try:
            return_code = process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            stdout, stderr = process.communicate(timeout=2)
            pytest.fail(f"Runtime Agent ignored SIGTERM\nstdout:\n{stdout}\nstderr:\n{stderr}")
        stdout, stderr = process.communicate()
        assert return_code == 0, stderr
        assert "Traceback" not in stderr
        assert pki["agent_key"].read_text(encoding="utf-8") not in stdout + stderr
    finally:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait(timeout=2)
        control.stdin.close()
        control.stdin = None
        try:
            _out, error = control.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            control.kill()
            control.communicate(timeout=2)
            raise
        assert control.returncode == 0, error


class FakeServer:
    def __init__(self) -> None:
        self.started = False
        self.should_exit = False
        self.force_exit = False
        self.stopped = False

    async def serve(self) -> None:
        self.started = True
        while not self.should_exit and not self.force_exit:
            await asyncio.sleep(0)
        self.stopped = True


class InflightTransport(ConfigTransport):
    def __init__(self) -> None:
        self.heartbeat_started = asyncio.Event()
        self.heartbeat_cancelled = False
        self.calls = 0

    async def exchange(self, _: str, __: Mapping[str, Any]) -> Mapping[str, Any]:
        self.calls += 1
        if self.calls == 1:
            return {
                "apiVersion": "contractor/v1alpha1",
                "heartbeatIntervalSeconds": 10,
                "confirmedLeaseSeconds": 60,
            }
        self.heartbeat_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.heartbeat_cancelled = True
            raise
        raise AssertionError("unreachable")


def test_target_policy_protects_runtime_urls_and_listener(tmp_path: Path) -> None:
    networks = parse_allowed_networks(["127.0.0.0/8"])
    settings = dataclasses.replace(
        make_settings(tmp_path), host="::", port=9555, allowed_target_networks=networks
    )
    config = runtime_cli._target_policy(settings)
    assert config.protected_urls == (
        "https://localhost:8443",
        "https://localhost:9443",
        "https://localhost:9444",
        "https://[::]:9555",
    )
    assert config.allowed_networks == networks

    async def scenario() -> None:
        policy = await config.build(
            RuntimeSettings(artifactApiUrl="https://artifacts.invalid", requestTimeoutSeconds=1)
        )
        for host, port in (("localhost", 8443), ("127.0.0.1", 9444), ("127.1", 9555)):
            with pytest.raises(TargetDenied):
                policy.check_host(host, port)
        assert policy.check_host("127.0.0.1", 3000) is not None

    asyncio.run(scenario())


def make_settings(tmp_path: Path) -> Settings:
    placeholder = tmp_path / "placeholder"
    return Settings(
        control_plane_url="https://localhost:8443",
        advertised_control_url="https://localhost:9443",
        advertised_a2a_url="https://localhost:9444",
        ca_file=placeholder,
        certificate_file=placeholder,
        private_key_file=placeholder,
        work_root=tmp_path / "work",
        request_timeout_seconds=1,
        shutdown_grace_seconds=1,
    )


def generate_pki(root: Path) -> dict[str, Path]:
    repository = Path(__file__).resolve().parents[2]
    for arguments in (
        ("init-ca", "--root", str(root)),
        ("issue-control-plane", "--root", str(root)),
        ("issue-runtime", "--root", str(root), "--name", "agent-1"),
    ):
        subprocess.run(
            ["go", "run", "./cmd/contractor-pki", *arguments],
            cwd=repository,
            check=True,
            capture_output=True,
            text=True,
        )
    return {
        "ca": root / "ca.crt",
        "control_plane_certificate": root / "control-plane.crt",
        "control_plane_key": root / "control-plane.key",
        "agent_certificate": root / "agents" / "agent-1.crt",
        "agent_key": root / "agents" / "agent-1.key",
    }


def unused_tcp_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def test_shutdown_joins_real_ordinary_worker_before_closing_dependencies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from datetime import UTC, datetime, timedelta

    from fakes.model import scripted_model, text_result
    from test_adk_runtime import stage_request
    from test_allocation import make_spec

    async def scenario() -> None:
        model = scripted_model([text_result("late")], block=True)
        transport, server = InflightTransport(), FakeServer()
        stop = asyncio.Event()
        state = RuntimeState(instance_id="shutdown-ordinary")
        original_factories, original_service = (
            runtime_cli.built_in_factories,
            runtime_cli.AllocationService,
        )
        services = []

        def factories(*args, **kwargs):
            return original_factories(*args, **kwargs, model_factory=lambda _: model)

        def service(*args, **kwargs):
            result = original_service(*args, **kwargs)
            services.append(result)
            return result

        monkeypatch.setattr(runtime_cli, "built_in_factories", factories)
        monkeypatch.setattr(runtime_cli, "AllocationService", service)
        monkeypatch.setattr(
            runtime_cli,
            "runtime_agent_client_context",
            lambda **_: ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT),
        )
        monkeypatch.setattr(
            runtime_cli,
            "runtime_agent_server_context",
            lambda **_: ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER),
        )
        monkeypatch.setattr(runtime_cli, "log_runtime_certificate_expiry", lambda *_, **__: None)
        serving = asyncio.create_task(
            runtime_cli.serve(
                make_settings(tmp_path),
                state=state,
                transport=transport,
                stop_requested=stop,
                server_factory=lambda _: server,
                install_signal_handlers=False,
            )
        )
        await asyncio.wait_for(transport.heartbeat_started.wait(), 5)
        allocation = services[0]
        spec = make_spec(tools=[])
        spec.lease_expires_at = datetime.now(UTC) + timedelta(seconds=60)
        await allocation.prepare(spec)
        context = allocation_context(allocation)
        worker = context.worker
        invocation = asyncio.create_task(worker.invoke(stage_request()))
        await asyncio.wait_for(model.started.wait(), 5)
        stop.set()
        await asyncio.wait_for(serving, 5)
        assert invocation.done()
        with pytest.raises(asyncio.CancelledError):
            await invocation
        assert not worker._accepting
        assert context.worker is None
        assert not allocation._allocations
        assert context.adapter_host.closed
        assert server.stopped

    asyncio.run(scenario())
