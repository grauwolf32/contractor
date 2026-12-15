"""Replay scripted wire fixtures at the typed control transport boundary."""

import json

import grpc

from contractor_runtime._grpc_metadata import ControlRPCError
from contractor_runtime.contracts.codec import PrivateProtocolDecodeError, decode_private
from contractor_runtime.contracts.registration import AgentRegistrationResponse, HeartbeatResponse


def control_response(model, raw):
    data = raw if isinstance(raw, bytes) else json.dumps(raw).encode()
    try:
        return decode_private(model, data)
    except PrivateProtocolDecodeError:
        raise ControlRPCError(
            grpc.StatusCode.INTERNAL, "invalid_response", False, "request_test"
        ) from None


class ScriptedControl:
    async def register(self, payload):
        return control_response(AgentRegistrationResponse, await self.exchange("register", payload))

    async def heartbeat(self, payload):
        response = control_response(HeartbeatResponse, await self.exchange("heartbeat", payload))
        if response.ack_seq != payload["heartbeatSeq"]:
            raise ControlRPCError(
                grpc.StatusCode.INTERNAL, "invalid_response", False, "request_test"
            )
        return response
