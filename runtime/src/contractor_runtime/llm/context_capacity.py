"""Conservative capacity admission for complete auxiliary model requests."""

from __future__ import annotations

import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Literal

from google.adk.models.llm_request import LlmRequest

from contractor_runtime.contracts.settings import ResolvedModelPolicy
from contractor_runtime.core.diagnostics import event
from contractor_runtime.llm.request import completion_request, encode_request
from contractor_runtime.threads import to_thread_until_done

AdmissionPhase = Literal[
    "worker_summary_admission", "worker_checkpoint_admission", "planner_checkpoint_admission"
]


def record_rejection(
    phase: AdmissionPhase,
    rule: str,
    scope: str,
    *,
    excess: int | None = None,
    document: int | None = None,
    **measurements: int,
) -> None:
    """Emit at the rejecting branch only. Unknown measurements stay absent."""
    event(
        phase,
        "rejected",
        level=logging.WARNING,
        capacityRule=rule,
        measurementScope=scope,
        dispatchCount=0,
        excessBytes=excess,
        documentBytes=document,
        **measurements,
    )


def _framing(messages: int) -> int:
    return 1024 + (128 * messages if messages > 8 else 0)


@dataclass(frozen=True, slots=True)
class RequestCapacity:
    input_bytes: int
    messages: int

    def remaining_bytes(self, policy: ResolvedModelPolicy) -> int:
        """Space for additional encoded content without changing the message count."""
        return auxiliary_request_headroom(
            self.input_bytes,
            self.messages,
            policy.inference_policy.context_window_tokens or 0,
            policy.max_output_tokens or 0,
            policy.max_total_tokens or 0,
        )

    def fits(self, policy: ResolvedModelPolicy) -> bool:
        return self.remaining_bytes(policy) >= 0


def auxiliary_request_headroom(
    input_bytes: int, messages: int, window: int, output: int, total: int
) -> int:
    """PLN-R128 conservative byte budget. Negative means the request cannot fit."""

    remaining = _headroom(input_bytes, messages, window, output, total)
    return -1 if remaining is None else remaining


def _headroom(input_bytes: int, messages: int, window: int, output: int, total: int) -> int | None:
    if input_bytes < 0 or not 1 <= messages <= 4096:
        return None
    if not 0 < output < window or total < 0:
        return None
    return min(window, total or window) - _framing(messages) - output - input_bytes


async def measure_auxiliary_request(model: str, request: LlmRequest) -> RequestCapacity:
    """Measure the exact transport representation outside the event loop."""

    def measure() -> RequestCapacity:
        payload = completion_request(model, request)
        size = len(encode_request(payload))
        return RequestCapacity(size, len(payload["messages"]))

    return await to_thread_until_done(measure, name="auxiliary-context-admission")


def encoded_content_size(text: str) -> int:
    # A compact JSON document travels as a string within the Gateway JSON.
    # Exclude the two surrounding quotes already counted in the envelope.
    return len(json.dumps(text, ensure_ascii=False).encode()) - 2


async def admit_auxiliary_request(
    model: str,
    request: LlmRequest,
    policy: ResolvedModelPolicy,
    *,
    phase: AdmissionPhase,
    fill: tuple[str, Callable[[int], Awaitable[str]]] | None = None,
    request_limit: int | None = None,
) -> RequestCapacity | None:
    """Return the measured final request only if both applicable bounds admit it.

    A history builder gets the space left by the actual ADK envelope. Its
    projection remains caller-owned and must pass a fresh transport measurement.
    """
    if fill is not None:
        preamble, build = fill
        parts = request.contents[-1].parts if request.contents else None
        if not parts or len(parts) != 1 or parts[0].text != preamble:
            raise RuntimeError("Unexpected auxiliary request envelope")
        envelope = await measure_auxiliary_request(model, request)
        parts[0].text = await build(envelope.remaining_bytes(policy))
    capacity = await measure_auxiliary_request(model, request)
    window = policy.inference_policy.context_window_tokens or 0
    output = policy.max_output_tokens or 0
    total = policy.max_total_tokens or 0
    size, count = capacity.input_bytes, capacity.messages
    remaining = _headroom(size, count, window, output, total)
    if remaining is None:
        record_rejection(phase, "bounds", "request", inputBytes=size, messageCount=count)
        return None
    rule = "context"
    if request_limit is not None and request_limit - size < remaining:
        rule, remaining = "request", request_limit - size
    if remaining >= 0:
        return capacity
    record_rejection(
        phase,
        rule,
        "request",
        excess=-remaining,
        inputBytes=size,
        messageCount=count,
        framingTokens=_framing(count),
        outputReserve=output,
        effectiveCeiling=min(window, total or window),
    )
    return None
