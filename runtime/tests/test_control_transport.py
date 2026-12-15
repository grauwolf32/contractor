"""Control RPC presence, byte bounds, deadline and cancellation ownership."""

from __future__ import annotations

import asyncio
import json
import ssl
import tempfile
from pathlib import Path

import grpc
import pytest
from test_control_client import make_settings

from contractor_runtime._allocation_errors import ArtifactAPIError
from contractor_runtime._allocation_rpc import AllocationRPC
from contractor_runtime._grpc_client import ControlRPC
from contractor_runtime._grpc_metadata import ControlRPCError
from contractor_runtime.contracts.grpc_wire import codec, runtime_pb2_grpc
from contractor_runtime.contracts.grpc_wire import runtime_pb2 as pb
from contractor_runtime.contracts.grpc_wire.limits import MAX_CONTROL_BYTES
from contractor_runtime.control_client import (
    ControlClient,
    RegistrationRejectedError,
    SharedConfigError,
)
from contractor_runtime.state import RuntimeState


@pytest.mark.parametrize("fault", ["missing", "unknown", "digest", "oversized", "ack"])
def test_control_rejects_malformed_responses_without_replaying(fault, monkeypatch):
    class Peer(runtime_pb2_grpc.ControlPlaneServicer):
        calls = 0

        async def Bootstrap(self, request, context):
            self.calls += 1
            value = json.loads((Path(__file__).parent / "testdata/shared-config.json").read_bytes())
            response = codec.encode(value, pb.SharedConfig())
            if fault == "missing":
                response.ClearField("limits")
            elif fault == "unknown":
                response.MergeFromString(b"\xf8\x07\x01")
            elif fault == "digest":
                response.digest = "sha256:" + "0" * 64
            else:
                response.digest = "x" * (MAX_CONTROL_BYTES + 1)
            return response

        async def Heartbeat(self, request, context):
            self.calls += 1
            return pb.HeartbeatResponse(
                api_version="contractor/v1alpha1",
                ack_seq=2,
                action="continue",
                allocation_actions=pb.ListOfAllocationAction(),
            )

    async def scenario():
        peer = Peer()
        with tempfile.TemporaryDirectory(prefix="ct-control-", dir="/tmp") as directory:
            target = f"unix:{directory}/rpc.sock"
            server = grpc.aio.server()
            runtime_pb2_grpc.add_ControlPlaneServicer_to_server(peer, server)
            server.add_insecure_port(target)
            await server.start()
            owner = ControlRPC("https://control.test", ssl.create_default_context(), 3)

            async def connect():
                owner._channel = grpc.aio.insecure_channel(
                    target,
                    options=(
                        ("grpc.max_receive_message_length", MAX_CONTROL_BYTES),
                        ("grpc.enable_retries", 0),
                    ),
                )

            monkeypatch.setattr(owner, "_connect", connect)
            try:
                with pytest.raises(ControlRPCError) as caught:
                    if fault == "ack":
                        await owner.heartbeat(
                            {
                                "apiVersion": "contractor/v1alpha1",
                                "instanceId": "runtime_1",
                                "heartbeatSeq": 1,
                                "echoedAckSeq": 0,
                                "observedState": "idle",
                                "allocations": [],
                            }
                        )
                    else:
                        await owner.bootstrap()
                assert caught.value.request_id.startswith("request_")
                if fault == "oversized":
                    assert caught.value.status_code == grpc.StatusCode.RESOURCE_EXHAUSTED
                assert caught.value.code == "invalid_response" and caught.value.permanent
                assert peer.calls == 1
                assert owner._channel is None
            finally:
                await owner.aclose()
                await server.stop(0)
                await server.wait_for_termination()

    asyncio.run(scenario())


@pytest.mark.parametrize("cancel", [False, True])
def test_control_deadline_or_cancellation_joins_connection_setup(cancel, monkeypatch):
    async def scenario():
        owner = ControlRPC(
            "https://control.test", ssl.create_default_context(), 0.02 if not cancel else 3
        )
        entered, joined = asyncio.Event(), asyncio.Event()

        async def connect():
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                joined.set()

        monkeypatch.setattr(owner, "_connect", connect)
        task = asyncio.create_task(owner.bootstrap())
        await entered.wait()
        if cancel:
            task.cancel()
        with pytest.raises(asyncio.CancelledError if cancel else TimeoutError):
            await task
        assert joined.is_set()
        assert not owner._lock.locked()
        await owner.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("operation", ["Register", "Bootstrap", "Heartbeat", "ListArtifacts"])
def test_truncated_protobuf_reply_is_permanent(operation, runtime_capabilities, monkeypatch):
    async def scenario():
        calls = 0

        async def truncated(request, context):
            nonlocal calls
            calls += 1
            return b"\x0a\x01"  # OK status with an unfinished protobuf field.

        async def no_retry(delay):
            pytest.fail("malformed protobuf scheduled a retry")

        with tempfile.TemporaryDirectory(prefix="ct-reply-", dir="/tmp") as directory:
            target = f"unix:{directory}/rpc.sock"
            server = grpc.aio.server()
            service = "Allocation" if operation == "ListArtifacts" else "ControlPlane"
            server.add_generic_rpc_handlers(
                (
                    grpc.method_handlers_generic_handler(
                        f"contractor.runtime.v1alpha1.{service}",
                        {operation: grpc.unary_unary_rpc_method_handler(truncated)},
                    ),
                )
            )
            server.add_insecure_port(target)
            await server.start()
            owner = ControlRPC("https://control.test", ssl.create_default_context(), 3)

            async def connect():
                owner._channel = grpc.aio.insecure_channel(target)

            class LocalOwner:
                async def execute(self, origin, invoke, limit, timeout, *, planner=False):
                    async with grpc.aio.insecure_channel(target) as channel:
                        return await invoke(channel, lambda: timeout, "request_test")

            monkeypatch.setattr(owner, "_connect", connect)
            state = RuntimeState(instance_id="runtime-1", capabilities=runtime_capabilities)
            client = ControlClient(make_settings(), state, owner, sleep=no_retry)
            stop = asyncio.Event()
            try:
                if operation == "ListArtifacts":
                    rpc = AllocationRPC(LocalOwner(), "https://control.test", "runtime-1", 3)
                    with pytest.raises(ArtifactAPIError) as caught:
                        await rpc.list_artifacts("worker-1", {"limit": 1})
                    assert caught.value.code == "invalid_response" and not caught.value.retryable
                elif operation == "Register":
                    with pytest.raises(RegistrationRejectedError) as rejected:
                        await client.register_until_stopped(stop)
                    assert rejected.value.code == "invalid_response"
                elif operation == "Heartbeat":
                    await state.mark_registered()
                    with pytest.raises(ControlRPCError) as failed:
                        await client.run_heartbeats(stop)
                    assert failed.value.code == "invalid_response" and failed.value.permanent
                    assert client.echoed_ack == 0
                else:
                    with pytest.raises(SharedConfigError):
                        await client.configure_until_stopped(stop)
                assert calls == 1 and owner._channel is None
            finally:
                await owner.aclose()
                await server.stop(0)

    asyncio.run(scenario())
