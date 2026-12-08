"""Conservative capacity admission for complete auxiliary model requests."""

from __future__ import annotations

import json
from dataclasses import dataclass

from google.adk.models.llm_request import LlmRequest

from contractor_runtime.contracts import ResolvedModelPolicy
from contractor_runtime.llm.request import completion_request
from contractor_runtime.threads import to_thread_until_done


@dataclass(frozen=True, slots=True)
class RequestCapacity:
    input_bytes: int
    messages: int

    def fits(self, policy: ResolvedModelPolicy) -> bool:
        return auxiliary_request_fits(
            self.input_bytes,
            self.messages,
            policy.inference_policy.context_window_tokens or 0,
            policy.max_output_tokens or 0,
            policy.max_total_tokens or 0,
        )


def auxiliary_request_fits(
    input_bytes: int, messages: int, window: int, output: int, total: int
) -> bool:
    """PLN-R128: byte ceiling plus framing and output, not exact tokenization."""

    if input_bytes < 0 or not 1 <= messages <= 4096:
        return False
    if window <= 0 or output <= 0 or output >= window or total < 0:
        return False
    framing = 1024 + (128 * messages if messages > 8 else 0)
    required = input_bytes + framing + output
    return required <= window and (total == 0 or required <= total)


async def measure_auxiliary_request(model: str, request: LlmRequest) -> RequestCapacity:
    """Measure the exact transport representation outside the event loop."""

    def measure() -> RequestCapacity:
        payload = completion_request(model, request)
        size = len(
            json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
        )
        return RequestCapacity(size, len(payload["messages"]))

    return await to_thread_until_done(measure, name="auxiliary-context-admission")
