"""Conservative capacity admission for complete auxiliary model requests."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from google.adk.models.llm_request import LlmRequest

from contractor_runtime.contracts import ResolvedModelPolicy
from contractor_runtime.llm.request import completion_request, encode_request
from contractor_runtime.threads import to_thread_until_done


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

    if input_bytes < 0 or not 1 <= messages <= 4096:
        return -1
    if not 0 < output < window or total < 0:
        return -1
    framing = 1024 + (128 * messages if messages > 8 else 0)
    return min(window, total or window) - framing - output - input_bytes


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


async def fill_auxiliary_prompt(
    model: str,
    request: LlmRequest,
    policy: ResolvedModelPolicy,
    preamble: str,
    build: Callable[[int], Awaitable[str]],
) -> None:
    """Size the actual ADK envelope and fill its one user part before admission."""

    parts = request.contents[-1].parts if request.contents else None
    if not parts or len(parts) != 1 or parts[0].text != preamble:
        raise RuntimeError("Unexpected auxiliary request envelope")
    envelope = await measure_auxiliary_request(model, request)
    parts[0].text = await build(envelope.remaining_bytes(policy))
