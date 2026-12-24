"""Optional transport observation subscriber; independent of persistence owners."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol

from contractor_runtime.toolsets.common.subscribers import notify_subscriber

if TYPE_CHECKING:
    from contractor_runtime.toolsets.common.http_exchange import CapturedAttempt


class HTTPObservationSink(Protocol):
    async def receive(self, observations: Sequence[dict], *, gaps: Sequence[dict] = ()) -> None: ...


def attempt_observations(attempts: Sequence[CapturedAttempt], last_error: str | None) -> list[dict]:
    """Project physical HTTP attempts to SMT-R18/R19 metadata before evidence admission.

    Only url, method, outcome, status and at leave this boundary; an invalid response
    status becomes a status-zero transport-error row without dropping sibling rows.
    """
    observations = []
    for index, attempt in enumerate(attempts):
        error = last_error if index == len(attempts) - 1 else attempt.error
        status = (
            attempt.status if attempt.status is not None and 100 <= attempt.status <= 599 else 0
        )
        outcome = "response" if status else "transport-error"
        if attempt.timed_out or (error == "timeout" and not status):
            outcome, status = "timeout", 0
        elif error == "cancelled" and not status:
            outcome = "attempt"
        observations.append(
            {
                "url": attempt.url,
                "method": attempt.method,
                "outcome": outcome,
                "status": status,
                "at": attempt.at,
            }
        )
    return observations


async def notify_http_observations(
    sink: HTTPObservationSink | None,
    observations: Sequence[dict],
    *,
    gaps: Sequence[dict] = (),
) -> None:
    """Isolate subscriber failure and join it before propagating caller cancellation.

    The subscriber owns its independent deadline. A child cancellation is a
    subscriber failure; cancellation of the producer still reaches its caller.
    """
    if sink is None or not (observations or gaps):
        return
    await notify_subscriber(
        lambda: sink.receive(observations, gaps=gaps) if gaps else sink.receive(observations),
        name="http-observation",
    )
