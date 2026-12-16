"""Model-facing inquiry strings versus the checks on the actual decision."""

import asyncio
import json
import re

import pytest
from google.genai import types
from test_inquiry import Session
from test_inquiry_completion import prepare

from contractor_runtime.core.input_errors import ToolInputError
from contractor_runtime.llm.request import _tools
from contractor_runtime.toolsets.text_artifacts.inquiry import MAX_TEXT
from contractor_runtime.worker.function_tools import ContractorFunctionTool


def declaration(tool):
    function = ContractorFunctionTool(
        tool, logical_invocation_id=lambda _: "test"
    )._get_declaration()
    wire = _tools([types.Tool(function_declarations=[function])])
    return json.loads(json.dumps(wire))[0]["function"]["parameters"]


def test_nested_inquiry_strings_keep_length_without_decoder_pattern(tmp_path):
    async def scenario():
        session = Session(tmp_path)
        _, propose = await session.tools("proposal", "propose_questions", state=session.goal)
        _, direct = await session.tools("direct", "ask_question", state=session.goal)
        _, _, terminal, _ = await prepare(tmp_path, design=True)
        menu = declaration(propose)
        assert declaration(terminal["propose_questions"]) == menu
        assert menu["additionalProperties"] is False
        props = menu["properties"]
        assert props["hypotheses"]["items"] == {"type": "string"}
        question = menu["$defs"]["MenuQuestion"]["properties"]
        group = menu["$defs"]["AnswerGroup"]["properties"]
        assert props["questions"]["items"]["$ref"] == "#/$defs/MenuQuestion"
        assert question["groups"]["items"]["$ref"] == "#/$defs/AnswerGroup"
        prediction = declaration(direct)["$defs"]["Prediction"]["properties"]
        for field in (question["question"], group["expected"], *prediction.values()):
            assert field["type"] == "string" and "pattern" not in field
            assert (field["minLength"], field["maxLength"]) == (1, MAX_TEXT)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "text, valid",
    [
        ("A", True),
        ("What changed?", True),
        ("  Which source?\n次の行  ", True),
        ("Я" * MAX_TEXT, True),
        ("Я" * (MAX_TEXT + 1), False),
        ("", False),
        (" \t\n\u2003", False),
    ],
)
def test_inquiry_patterns_and_original_write_checks(tmp_path, text, valid):
    # Compare search, strict full-match and a full-span expression independently
    # of whether a provider actually applies constrained decoding.
    nonblank = bool(re.search(r"\S", text))
    assert bool(re.fullmatch(r"[\s\S]*\S[\s\S]*", text)) == nonblank
    assert bool(re.fullmatch(r"\S", text)) == (nonblank and len(text) == 1)
    assert (nonblank and len(text) <= MAX_TEXT) == valid

    async def scenario():
        s = Session(tmp_path)
        _, menu = await s.tools("proposal", "propose_questions", state=s.goal)
        _, direct = await s.tools("direct", "ask_question", state=s.goal)
        for q, expected in ((text, "Signed."), ("Any change?", text)):
            questions = [
                {"question": q, "groups": [{"expected": expected, "members": [1]}]},
                {"question": "Who attended?", "groups": []},
            ]
            if valid:
                await menu(hypotheses=["Approved"], questions=questions)
                assert s.doc("proposal", "decision")["questions"] == questions
            else:
                with pytest.raises(ToolInputError):
                    await menu(hypotheses=["Approved"], questions=questions)
        for h, expected in ((text, "Signed."), ("Approved", text)):
            predictions = [{"hypothesis": h, "expected": expected}]
            if valid:
                await direct(question="Any change?", predictions=predictions)
                assert s.doc("direct", "decision")["predictions"] == predictions
            else:
                with pytest.raises(ToolInputError):
                    await direct(question="Any change?", predictions=predictions)
        if not valid:
            assert s.client.write_calls == 0

    asyncio.run(scenario())
