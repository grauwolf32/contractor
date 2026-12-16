"""Normalize Gateway cost at the physical request boundary, before ADK conversion."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, Decimal, InvalidOperation, localcontext
from threading import Lock
from typing import Any

from contractor_runtime.contracts.base import MAX_EXACT_INTEGER
from contractor_runtime.contracts.llm_cost import (
    MAX_LLM_COST_GROUPS,
    CostPhase,
    LLMCost,
    LLMCostGroup,
)
from contractor_runtime.strict_json import strict_json_loads

_PHASE: ContextVar[CostPhase] = ContextVar("llm_cost_phase", default="main")
_NUMBER = re.compile(r"(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]{1,2})?")


@contextmanager
def model_cost_phase(phase: CostPhase) -> Iterator[None]:
    token = _PHASE.set(phase)
    try:
        yield
    finally:
        _PHASE.reset(token)


def normalize_usd(raw: str, *, round_estimate: bool = False) -> str | None:
    if len(raw) > 80 or _NUMBER.fullmatch(raw) is None:
        return None
    try:
        with localcontext() as context:
            context.prec = 80
            value = Decimal(raw).normalize()
            if value < 0 or value >= Decimal("1e18"):
                return None
            if value.as_tuple().exponent < -18:
                # Gateway float serialization may exceed the report scale. Keep
                # provider amounts and sums exact; never round tiny charges to free.
                quantum = Decimal("1e-18")
                if not round_estimate or value < quantum:
                    return None
                value = value.quantize(quantum, rounding=ROUND_HALF_EVEN)
                if value >= Decimal("1e18"):
                    return None
            result = format(value, "f")
            return result.rstrip("0").rstrip(".") if "." in result else result
    except (InvalidOperation, ValueError):
        return None


@dataclass(frozen=True, slots=True)
class ProviderCost:
    # None permits header fallback. Invalid or BYOK observations do not.
    literal: str | None = None
    invalid: bool = False


type CostObserver = Callable[[str, Mapping[str, str], bytes | ProviderCost], None]


def decode_provider_response(body: bytes) -> tuple[Any, ProviderCost]:
    """Decode once, retaining exact price text without changing adapter floats."""
    originals: dict[int, str] = {}

    def parse_float(text: str) -> float:
        value = float(text)
        # Equal binary floats may represent different decimal amounts. All
        # numbers live in the decoded tree until the price has been selected.
        if str(value) != text:
            originals[id(value)] = text
        return value

    document = strict_json_loads(body, parse_float=parse_float)
    usage = document.get("usage") if isinstance(document, dict) else None
    if not isinstance(usage, dict):
        return document, ProviderCost()
    raw = usage.get("cost")
    if usage.get("is_byok") is True or (raw is not None and type(raw) not in (int, float)):
        return document, ProviderCost(invalid=True)
    literal = None if raw is None else originals.get(id(raw), str(raw))
    return document, ProviderCost(literal)


def response_cost(
    model: str, headers: Mapping[str, str], body: bytes | ProviderCost
) -> tuple[str, str] | None:
    provider = headers.get("llm_provider-x-litellm-response-cost", "")
    if model.startswith("openrouter/") and body:
        if isinstance(body, bytes):
            # Unsuccessful HTTP responses have no decoded model document.
            try:
                _, body = decode_provider_response(body)
            except (ValueError, RecursionError):
                body = ProviderCost()
        if body.invalid:
            return None
        if body.literal is not None:
            amount = normalize_usd(body.literal)
            if amount is None or (provider and normalize_usd(provider) != amount):
                return None
            return "provider", amount
    if provider:
        amount = normalize_usd(provider)
        return ("provider", amount) if amount is not None else None
    amount = normalize_usd(headers.get("x-litellm-response-cost", ""), round_estimate=True)
    return ("gateway", amount) if amount is not None else None


class CostCollector:
    """One allocation's bounded counters, shared by all of its model phases."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._calls = 0
        self._last_charge: tuple[CostPhase, str, str] | None = None
        self._groups: dict[tuple[str, str, str], LLMCostGroup] = {}

    def observe(self, model: str, headers: Mapping[str, str], body: bytes | ProviderCost) -> None:
        # Called from the transport thread; copy_context preserves the phase.
        try:
            priced = response_cost(model, headers, body)
        except (ArithmeticError, ValueError, RecursionError):
            # A rejected amount still belongs to a physical attempt (OBS-R122).
            priced = None
        with self._lock:
            self._last_charge = None
            if self._calls == MAX_EXACT_INTEGER:
                return
            self._calls += 1
            if priced is None:
                return
            source, amount = priced
            phase = _PHASE.get()
            key = (model, phase, source)
            prior = self._groups.get(key)
            if prior is not None:
                with localcontext() as context:
                    context.prec = 80
                    total = normalize_usd(format(Decimal(prior.amount) + Decimal(amount), "f"))
                if total is not None:
                    prior.amount = total
                    prior.calls += 1
                    self._last_charge = (phase, source, amount)
                return
            if len(self._groups) >= MAX_LLM_COST_GROUPS:
                return
            try:
                group = LLMCostGroup(
                    model=model, phase=phase, source=source, calls=1, amount=amount
                )
            except ValueError:
                return
            self._groups[key] = group
            self._last_charge = (phase, source, amount)

    def attempt_count(self) -> int:
        with self._lock:
            return self._calls

    def single_charge_since(self, before: int, phase: CostPhase) -> tuple[str, str] | None:
        """Only attribute a price to a serialized interval with one priced attempt."""
        with self._lock:
            if self._calls == MAX_EXACT_INTEGER or self._calls != before + 1:
                return None
            if self._last_charge is None or self._last_charge[0] != phase:
                return None
            _, source, amount = self._last_charge
            return source, amount

    def snapshot(self, minimum_calls: int) -> LLMCost:
        with self._lock:
            return LLMCost(
                currency="USD",
                calls=min(MAX_EXACT_INTEGER, max(self._calls, minimum_calls)),
                groups=[self._groups[k].model_copy(deep=True) for k in sorted(self._groups)],
            )
