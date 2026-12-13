"""Closed projection of provider token-usage metadata."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

MAX_TOKEN_COUNT = 2**64 - 1


@dataclass(frozen=True, slots=True)
class TokenUsageProjection:
    prompt_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    cached_input_tokens: int | None

    @property
    def token_bundle_unavailable(self) -> bool:
        """Conservative report coverage; known subtotals remain useful."""
        return any(
            value is None for value in (self.prompt_tokens, self.output_tokens, self.total_tokens)
        )

    @property
    def total_unavailable(self) -> bool:
        return self.total_tokens is None


def project_token_usage(usage: Any | None) -> TokenUsageProjection:
    """Keep only non-negative, arithmetically consistent provider counters.

    A positive total is the only evidence that cumulative token accounting is
    available. This deliberately treats LiteLLM's zero-valued representation
    of an omitted OpenAI ``usage`` member as unavailable. Partial prompt usage
    remains useful for the independent context-window rule, unless the
    counters contradict one another.
    """

    prompt = _counter(usage, "prompt_token_count", positive=False)
    output = _counter(usage, "candidates_token_count", positive=False)
    total = _counter(usage, "total_token_count", positive=True)
    cached = _counter(usage, "cached_content_token_count", positive=False)
    # Missing counters cannot reduce the minimum implied by the ones we know.
    minimum = max(prompt or 0, cached or 0) + (output or 0)
    inconsistent = (total is not None and minimum > total) or (
        prompt is not None and cached is not None and cached > prompt
    )
    if inconsistent:
        return TokenUsageProjection(None, None, None, None)
    return TokenUsageProjection(
        _bounded(prompt), _bounded(output), _bounded(total), _bounded(cached)
    )


def planner_token_usage(usage: Any | None) -> dict[str, int] | None:
    """Send only complete usage that fits the Planner operation (PLN-R86)."""
    projected = project_token_usage(usage)
    prompt, output, total = projected.prompt_tokens, projected.output_tokens, projected.total_tokens
    if prompt is None or output is None or total is None or total > 2**31 - 1:
        return None
    return {
        "inputTokens": prompt,
        "outputTokens": output,
        "totalTokens": total,
        "cachedTokens": projected.cached_input_tokens or 0,
    }


def _counter(usage: Any | None, name: str, *, positive: bool) -> int | None:
    value = provider_counter(getattr(usage, name, None))
    return None if positive and value == 0 else value


def provider_counter(value: object) -> int | None:
    """Check the original type before SDK conversion can coerce bool, float or str."""
    return value if type(value) is int and value >= 0 else None


def _bounded(value: int | None) -> int | None:
    return min(value, MAX_TOKEN_COUNT) if value is not None else None
