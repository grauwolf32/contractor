"""Graph argument repair reaches the next real ADK model request."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from fakes.model import text_result, tool_call
from fakes.worker_state import WorkerState
from pydantic import Field
from test_adk_runtime import CapturingScriptedLlm, create_runtime, stage_request
from test_code_analysis_graph import MutableReader, _close, _tools


class FeedbackModel(CapturingScriptedLlm):
    tool_responses: list[list[dict[str, Any]]] = Field(default_factory=list, exclude=True)

    async def generate_content_async(self, llm_request, stream=False):
        self.tool_responses.append(
            [
                part.function_response.response
                for content in llm_request.contents
                for part in content.parts or []
                if part.function_response is not None
            ]
        )
        async for response in super().generate_content_async(llm_request, stream=stream):
            yield response


def test_graph_rejection_guides_actual_worker_to_reresolve_and_continue(tmp_path: Path):
    async def scenario():
        tools, _, scratch = await _tools(
            tmp_path / "graph",
            MutableReader(
                {"program.py": "def target():\n    return 1\n\ndef entry():\n    return target()\n"}
            ),
        )
        authentic = (await tools["find_symbol"]("entry"))["items"][0]["symbolId"]
        forged = "FORGED_SYMBOL_ARGUMENT_DO_NOT_ECHO"
        model = FeedbackModel(
            model="worker-model",
            responses=[
                tool_call("find_callees", {"symbol_id": forged}, call_id="invalid"),
                tool_call("find_symbol", {"query": "entry"}, call_id="resolve"),
                tool_call("find_callees", {"symbol_id": authentic}, call_id="continue"),
                text_result("Source navigation completed."),
            ],
        )
        runtime = await create_runtime(
            tmp_path / "worker",
            WorkerState(),
            {name: tools[name] for name in ["find_symbol", "find_callees"]},
            model,
        )
        try:
            completion = await runtime.invoke(stage_request())
            assert completion.result is not None
            failure = model.tool_responses[1][0]["error"]
            assert failure["code"] == "code_analysis_symbol_not_found"
            assert failure["retryable"] is False
            assert "find_symbol" in failure["message"]
            assert "exact returned symbolId" in failure["message"]
            assert forged not in failure["message"]
            assert str(scratch) not in failure["message"]
            assert len(failure["message"].encode()) <= 512
            assert any(
                any(item["name"] == "target" for item in response.get("items", []))
                for response in model.tool_responses[3]
            )
        finally:
            await runtime.finalize(datetime.now(UTC) + timedelta(seconds=5))
            await _close(tools)
        assert list(scratch.iterdir()) == []

    asyncio.run(scenario())
