"""Bounded correlation metadata for private native RPC responses."""

from __future__ import annotations

import re
import uuid

import grpc
from google.protobuf.message import DecodeError
from google.rpc.error_details_pb2 import RetryInfo
from google.rpc.status_pb2 import Status

from contractor_runtime.contracts.grpc_wire import codec, runtime_pb2

REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
ERROR_CODE_PATTERN = re.compile(r"^[a-z][a-z0-9_]{0,63}$")


def error_detail(value):
    """Validate only the named native fields; peer diagnostics never enter them."""
    if (
        not isinstance(value, dict)
        or set(value) != {"code", "retryable", "requestId"}
        or not isinstance(value["code"], str)
        or ERROR_CODE_PATTERN.fullmatch(value["code"]) is None
        or type(value["retryable"]) is not bool
        or not isinstance(value["requestId"], str)
        or REQUEST_ID_PATTERN.fullmatch(value["requestId"]) is None
    ):
        raise ValueError("invalid native error detail")
    return value["code"], value["retryable"], value["requestId"]


async def response_request_id(context) -> str:
    identifiers = [value for key, value in context.invocation_metadata() if key == "x-request-id"]
    request_id = (
        identifiers[0]
        if len(identifiers) == 1 and REQUEST_ID_PATTERN.fullmatch(identifiers[0])
        else "request_" + uuid.uuid4().hex
    )
    await context.send_initial_metadata((("x-request-id", request_id),))
    return request_id


class ControlRPCError(Exception):
    """Only safe status, domain code and correlation identity cross this boundary."""

    def __init__(self, status_code, code, retryable, request_id):
        self.status_code = status_code
        self.code = code
        self.retryable = retryable
        self.request_id = request_id
        self.retry_after_seconds = None
        super().__init__(f"Control Plane gRPC status {status_code.name} ({code})")

    @property
    def permanent(self):
        return not self.retryable


def decode_rpc_error(error, correlation, *, allow_retry_info=False):
    retry_after = None
    status_code = error.code()
    retryable = status_code in {
        grpc.StatusCode.UNAVAILABLE,
        grpc.StatusCode.DEADLINE_EXCEEDED,
        grpc.StatusCode.ABORTED,
    }
    # Capacity rejections are explicitly typed. An untyped status may be a
    # local receive limit and cannot safely become a retry loop.
    code = (
        "invalid_response"
        if status_code == grpc.StatusCode.RESOURCE_EXHAUSTED
        else "transport_unavailable"
    )
    details = [
        value
        for key, value in (error.trailing_metadata() or ())
        if key == "grpc-status-details-bin"
    ]
    if len(details) == 1 and isinstance(details[0], bytes) and len(details[0]) <= 4096:
        try:
            status = Status.FromString(details[0])
            known_status = Status()
            known_status.CopyFrom(status)
            known_status.DiscardUnknownFields()
            if known_status != status:
                raise ValueError
            if status.code != status_code.value[0] or len(status.details) not in (
                {1, 2} if allow_retry_info else {1}
            ):
                raise ValueError
            if len(status.details) == 2:
                retry_info = RetryInfo()
                if not status.details[1].Unpack(retry_info) or not retry_info.HasField(
                    "retry_delay"
                ):
                    raise ValueError
                known = RetryInfo()
                known.CopyFrom(retry_info)
                known.DiscardUnknownFields()
                duration = retry_info.retry_delay
                if (
                    known != retry_info
                    or duration.seconds < 0
                    or not 0 <= duration.nanos < 1_000_000_000
                ):
                    raise ValueError
                retry_after = duration.seconds + duration.nanos / 1_000_000_000
                if not 0 < retry_after <= 300:
                    raise ValueError
            detail = runtime_pb2.ErrorDetail()
            if not status.details[0].Unpack(detail):
                raise ValueError
            value = codec.decode(detail)
            code, retryable, correlation = error_detail(value)

        except (ValueError, TypeError, DecodeError):
            code, retryable, retry_after = "invalid_error_response", False, None
    elif details:
        code, retryable = "invalid_error_response", False
    result = ControlRPCError(status_code, code, retryable, correlation)
    result.retry_after_seconds = retry_after
    return result
