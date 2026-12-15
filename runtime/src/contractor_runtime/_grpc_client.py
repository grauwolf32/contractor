"""Process-owned, deadline-bounded control RPC over verified TLS."""

from __future__ import annotations

import asyncio
import math
import ssl
import tempfile
import time
import uuid
from pathlib import Path

import grpc

from contractor_runtime._grpc_metadata import ControlRPCError, decode_rpc_error
from contractor_runtime._grpc_tls import TLSForwarder
from contractor_runtime.contracts.codec import (
    PrivateProjectionTooLarge,
    PrivateProtocolDecodeError,
    decode_private_projection,
)
from contractor_runtime.contracts.grpc_wire import codec, runtime_pb2, runtime_pb2_grpc
from contractor_runtime.contracts.grpc_wire.limits import (
    IDLE_SECONDS,
    LIFETIME_SECONDS,
    MAX_CONTROL_BYTES,
    METADATA_OPTIONS,
)
from contractor_runtime.contracts.registration import AgentRegistrationResponse, HeartbeatResponse
from contractor_runtime.contracts.shared_config import SharedConfig
from contractor_runtime.core.async_tasks import join_owned_task
from contractor_runtime.threads import to_thread_until_done


class ControlRPC:
    def __init__(
        self, origin: str, context: ssl.SSLContext, timeout: float, *, clock=time.monotonic
    ) -> None:
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Control Plane RPC timeout must be finite and positive")
        self._clock = clock
        self._origin = origin
        self._context = context
        self._timeout = timeout
        self._lock = asyncio.Lock()
        self._channel = None
        self._forwarder = None
        self._directory = None
        self._created = 0.0
        self._last_used = 0.0
        self._closed = False

    async def register(self, value) -> AgentRegistrationResponse:
        return await self._call(
            "Register", value, runtime_pb2.AgentRegistration, AgentRegistrationResponse
        )

    async def bootstrap(self) -> SharedConfig:
        return await self._call("Bootstrap", {}, runtime_pb2.BootstrapRequest, SharedConfig)

    async def heartbeat(self, value) -> HeartbeatResponse:
        return await self._call("Heartbeat", value, runtime_pb2.AgentHeartbeat, HeartbeatResponse)

    async def _call(self, operation, value, request_type, response_model):
        start = self._clock()
        correlation = "request_" + uuid.uuid4().hex
        async with asyncio.timeout(self._timeout), self._lock:
            if self._closed:
                raise RuntimeError("Control Plane connections are closed")
            try:
                try:
                    request = await to_thread_until_done(
                        _encode_request, value, request_type, name="control-protobuf-encode"
                    )
                except codec.InvalidWireValue:
                    raise ControlRPCError(
                        grpc.StatusCode.INVALID_ARGUMENT, "invalid_request", False, correlation
                    ) from None
                await self._connect()
                remaining = self._timeout - (self._clock() - start)
                if remaining <= 0:
                    raise TimeoutError
                method = getattr(runtime_pb2_grpc.ControlPlaneStub(self._channel), operation)
                response = await method(
                    request, timeout=remaining, metadata=(("x-request-id", correlation),)
                )
                try:
                    result = await to_thread_until_done(
                        _decode_response, response, response_model, name="control-protobuf-decode"
                    )
                    if operation == "Heartbeat" and result.ack_seq != value["heartbeatSeq"]:
                        raise codec.InvalidWireValue
                    return result
                except (codec.InvalidWireValue, PrivateProtocolDecodeError, ValueError):
                    raise ControlRPCError(
                        grpc.StatusCode.INTERNAL, "invalid_response", False, correlation
                    ) from None
            except grpc.aio.AioRpcError as error:
                rejected = self._forwarder is not None and self._forwarder.peer_rejected
                await self._reset()
                if rejected:
                    raise ControlRPCError(
                        grpc.StatusCode.UNAUTHENTICATED,
                        "invalid_control_plane_identity",
                        False,
                        correlation,
                    ) from None
                failure = decode_rpc_error(error, correlation)
                raise failure from None
            except BaseException:
                await self._reset()
                raise
            finally:
                self._last_used = self._clock()

    async def _connect(self):
        now = self._clock()
        if self._channel is not None:
            if now - self._created < LIFETIME_SECONDS and now - self._last_used < IDLE_SECONDS:
                return
            await self._reset()
        self._directory = tempfile.TemporaryDirectory(prefix="ct-grpc-", dir="/tmp")
        path = Path(self._directory.name) / "control.sock"
        self._forwarder = TLSForwarder()
        await self._forwarder.connect(path, self._origin, self._context)
        self._channel = grpc.aio.insecure_channel(
            f"unix:{path}",
            options=(
                ("grpc.enable_retries", 0),
                ("grpc.max_send_message_length", MAX_CONTROL_BYTES),
                ("grpc.max_receive_message_length", MAX_CONTROL_BYTES),
                *METADATA_OPTIONS,
            ),
        )
        self._created = now

    async def _reset(self):
        channel, self._channel = self._channel, None
        forwarder, self._forwarder = self._forwarder, None
        directory, self._directory = self._directory, None

        async def cleanup():
            try:
                if channel is not None:
                    await channel.close()
            finally:
                try:
                    if forwarder is not None:
                        await forwarder.close()
                finally:
                    if directory is not None:
                        directory.cleanup()

        owner = asyncio.create_task(cleanup(), name="grpc-control-retire")
        interrupted = await join_owned_task(owner)
        owner.result()
        if interrupted:
            raise asyncio.CancelledError

    async def aclose(self):
        self._closed = True
        async with self._lock:
            await self._reset()


def _encode_request(value, request_type):
    return codec.encode_bounded(value, request_type, MAX_CONTROL_BYTES, envelope_bytes=0)


def _decode_response(response, model):
    try:
        value = decode_private_projection(
            model, codec.decode(response, max_bytes=MAX_CONTROL_BYTES), max_bytes=MAX_CONTROL_BYTES
        )
    except PrivateProjectionTooLarge:
        raise codec.InvalidWireValue from None
    return value
