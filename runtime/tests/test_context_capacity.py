from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from google.adk.models.llm_request import LlmRequest
from google.genai import types

from contractor_runtime.llm.context_capacity import (
    auxiliary_request_headroom,
    measure_auxiliary_request,
)
from contractor_runtime.llm.request import completion_request


def test_shared_auxiliary_capacity_cases() -> None:
    fixture = json.loads(
        (
            Path(__file__).resolve().parents[2] / "api/testdata/auxiliary-context-capacity.json"
        ).read_text()
    )
    assert fixture["cases"]
    for case in fixture["cases"]:
        remaining = auxiliary_request_headroom(
            case["inputBytes"], case["messages"], case["window"], case["output"], case["total"]
        )
        assert (remaining >= 0) is case["fits"], case["name"]


def test_capacity_measures_unicode_instructions_and_response_schema() -> None:
    request = LlmRequest(
        model="test-model",
        contents=[types.Content(role="user", parts=[types.Part(text="данные🙂" * 4000)])],
        config=types.GenerateContentConfig(
            system_instruction="инструкция🙂" * 200,
            max_output_tokens=8192,
            response_schema={
                "type": "object",
                "properties": {"summary": {"type": "string"}},
                "required": ["summary"],
                "additionalProperties": False,
            },
        ),
    )
    measured = asyncio.run(measure_auxiliary_request("test-model", request))
    payload = completion_request("test-model", request)
    expected = len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode())
    assert measured.input_bytes == expected
    assert measured.messages == 2
    assert measured.input_bytes > len(request.contents[0].parts[0].text.encode())


@pytest.mark.parametrize("count", (8, 9))
def test_final_admission_remeasures_filled_gateway_request(count: int, caplog) -> None:
    from fakes.admission import rejections
    from test_worker_compaction import compactor_policy

    from contractor_runtime.llm.context_capacity import admit_auxiliary_request

    async def scenario() -> None:
        policy = compactor_policy()
        model = policy.model
        header = "prefix"
        body = header + ('\\\n"данные🙂' * 64)

        def request(text: str) -> LlmRequest:
            return LlmRequest(
                model=model,
                contents=[
                    types.Content(
                        role="user" if i % 2 == 0 else "model",
                        parts=[types.Part(text=text if i == count - 1 else "earlier")],
                    )
                    for i in range(count)
                ],
                config=types.GenerateContentConfig(max_output_tokens=policy.max_output_tokens),
            )

        actual = await measure_auxiliary_request(model, request(body))
        assert actual.messages == count
        framing = 1024 + (128 * count if count > 8 else 0)
        policy.max_total_tokens = framing + policy.max_output_tokens + actual.input_bytes
        assert policy.max_total_tokens < policy.context_window_tokens
        envelope = await measure_auxiliary_request(model, request(header))
        budgets = []

        async def build(available: int) -> str:
            budgets.append(available)
            return body

        async def check(limit: int):
            return await admit_auxiliary_request(
                model,
                request(header),
                policy,
                phase="planner_checkpoint_admission",
                fill=(header, build),
                request_limit=limit,
            )

        assert await check(actual.input_bytes) == actual
        assert rejections(caplog) == []
        assert await check(actual.input_bytes - 1) is None
        policy.max_total_tokens -= 1
        assert await check(actual.input_bytes) is None
        request_event, context_event = rejections(caplog)
        assert request_event["capacityRule"] == "request"
        assert context_event["capacityRule"] == "context"
        for row in [request_event, context_event]:
            assert row["inputBytes"] == actual.input_bytes
            assert row["messageCount"] == count
            assert row["framingTokens"] == framing
            assert row["excessBytes"] == 1
            assert row["dispatchCount"] == 0
        space = actual.input_bytes - envelope.input_bytes
        assert budgets == [space, space, space - 1]

    asyncio.run(scenario())


def test_capacity_journal_scalar_and_size_limits(caplog):
    from fakes.admission import rejections

    from contractor_runtime.contracts.base import MAX_EXACT_INTEGER
    from contractor_runtime.core.diagnostics import event
    from contractor_runtime.log import safe_diagnostic_extra

    counts = dict.fromkeys(
        (
            "inputBytes",
            "messageCount",
            "framingTokens",
            "outputReserve",
            "effectiveCeiling",
            "excessBytes",
            "documentBytes",
            "dispatchCount",
        ),
        MAX_EXACT_INTEGER,
    )
    values = dict(counts, capacityRule="document", measurementScope="mandatory")
    event("planner_checkpoint_admission", "rejected", level=30, **values)
    [row] = rejections(caplog)
    assert values.items() <= row.items()
    assert len(json.dumps(row, separators=(",", ":")).encode()) <= 1024
    for invalid in [True, -1, MAX_EXACT_INTEGER + 1, "private", ["private"]]:
        assert safe_diagnostic_extra(dict.fromkeys(values, invalid)) == {}
