from __future__ import annotations

import asyncio
import json
from pathlib import Path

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
