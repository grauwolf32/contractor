"""Opt-in smoke test for a real OpenAI-compatible LLM Gateway."""

from __future__ import annotations

import asyncio
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fakes.worker_state import WorkerState
from google.adk.models.llm_request import LlmRequest
from google.genai import types

from contractor_runtime.contracts.base import API_VERSION, WorkerSessionMode
from contractor_runtime.contracts.settings import (
    ModelPolicyRef,
    ResolvedModelPolicy,
    RuntimeSettings,
)
from contractor_runtime.contracts.worker import StageContentRequest, WorkerModelResult
from contractor_runtime.factories import WorkerBuildContext
from contractor_runtime.llm.client import new_gateway_client
from contractor_runtime.llm.openai import OpenAICompatibleGatewayLlm
from contractor_runtime.telemetry.metrics import MetricsState
from contractor_runtime.worker.factory import AdkWorkerRuntimeFactory
from contractor_runtime.worker.runtime import AdkWorkerRuntime
from contractor_runtime.worker.summarizer import TerminalSummarizer
from contractor_runtime.workspace import AllocationWorkspace

GATEWAY_URL = os.getenv("CONTRACTOR_LIVE_LLM_GATEWAY_URL")
GATEWAY_TOKEN = os.getenv("CONTRACTOR_LIVE_LLM_GATEWAY_TOKEN")
GATEWAY_MODEL = os.getenv("CONTRACTOR_LIVE_LLM_MODEL", "worker-model")


@pytest.mark.skipif(
    not GATEWAY_URL or not GATEWAY_TOKEN,
    reason="live LLM Gateway environment is not configured",
)
def test_live_gateway_returns_content_and_usage_for_worker_metrics() -> None:
    async def scenario() -> None:
        assert GATEWAY_URL is not None
        assert GATEWAY_TOKEN is not None
        model = OpenAICompatibleGatewayLlm(
            model=GATEWAY_MODEL,
            client_handle=new_gateway_client(
                base_url=GATEWAY_URL,
                api_key=GATEWAY_TOKEN,
                timeout_seconds=180.0,
            ),
        )
        request = LlmRequest(
            contents=[
                types.Content(
                    role="user",
                    parts=[types.Part(text='Reply with exactly {"ok":true}.')],
                )
            ],
            config=types.GenerateContentConfig(max_output_tokens=256, temperature=0),
        )
        metrics = MetricsState()
        metrics.record_model_call()
        texts: list[str] = []
        try:
            async for response in model.generate_content_async(request):
                if response.usage_metadata is not None:
                    metrics.record_model_usage(response.usage_metadata)
                if response.content is not None:
                    texts.extend(
                        part.text for part in response.content.parts or [] if part.text is not None
                    )
        finally:
            await model.close()

        assert any('"ok":true' in text.replace(" ", "") for text in texts)
        assert metrics.counters["llm_calls"] == 1
        assert metrics.counters.get("total_tokens", 0) > 0
        report = metrics.build_report(report_id="live-gateway-smoke", duration_ms=1)
        assert report.metrics.total_tokens is not None
        assert GATEWAY_TOKEN not in report.model_dump_json(by_alias=True)

    asyncio.run(scenario())


@pytest.mark.skipif(
    not GATEWAY_URL or not GATEWAY_TOKEN,
    reason="live LLM Gateway environment is not configured",
)
def test_live_terminal_summarizer_returns_one_strict_worker_result() -> None:
    async def scenario() -> None:
        assert GATEWAY_URL is not None
        assert GATEWAY_TOKEN is not None
        model = OpenAICompatibleGatewayLlm(
            model=GATEWAY_MODEL,
            client_handle=new_gateway_client(
                base_url=GATEWAY_URL,
                api_key=GATEWAY_TOKEN,
                timeout_seconds=180.0,
            ),
        )
        policy = ResolvedModelPolicy(
            ref=ModelPolicyRef(
                policyId="live_terminal_summarizer",
                version="1",
                digest="sha256:" + "1" * 64,
            ),
            model=GATEWAY_MODEL,
            contextWindowTokens=131_072,
            maxOutputTokens=2048,
            maxModelCalls=1,
            temperature=0,
        )
        summarizer = TerminalSummarizer(model=model, policy=policy, include_reasoning=False)
        prompt = (
            "Contractor terminal Worker summary input (JSON):\n"
            '{"observations":{"profile":"lean@1","tools":{},"truncated":false},'
            '"task":{"artifacts":{},"instructions":"Return a concise factual result.",'
            '"objective":"Confirm the live terminal summarizer contract",'
            '"parameters":{},"subtaskId":"live-summary-1"},'
            '"transcript":[],"transcriptTruncated":false}'
        )

        try:
            candidate = await summarizer.run(prompt=prompt, invocation_id="live-summary")
            result = WorkerModelResult.model_validate_json(candidate)

            assert result.subtask_id == "live-summary-1"
            assert result.result.strip()
            assert summarizer.usage.model_calls == 1
            assert summarizer.usage.token_usage_unavailable in {0, 1}
        finally:
            await model.close()

    asyncio.run(scenario())


@pytest.mark.skipif(
    not GATEWAY_URL or not GATEWAY_TOKEN,
    reason="live LLM Gateway environment is not configured",
)
def test_live_worker_result_finalizer_separates_tools_and_schema(tmp_path: Path) -> None:
    async def inspect_marker(marker: str) -> dict[str, str]:
        """Return a harmless marker when inspection is useful."""

        return {"marker": marker}

    async def scenario() -> None:
        assert GATEWAY_URL is not None
        assert GATEWAY_TOKEN is not None
        workspace_path = tmp_path / "allocation-live-result-finalizer"
        workspace_path.mkdir()
        policy = ResolvedModelPolicy(
            ref=ModelPolicyRef(
                policyId="live_worker_result_finalizer",
                version="1",
                digest="sha256:" + "2" * 64,
            ),
            model=GATEWAY_MODEL,
            maxOutputTokens=2048,
            maxModelCalls=4,
            maxToolCalls=2,
            maxTotalTokens=32_768,
            temperature=0,
        )
        state = WorkerState()
        context = WorkerBuildContext(
            allocation_id="live-result-finalizer",
            run_id="live-run",
            stage_execution_id="live-stage-execution",
            logical_agent_name="live-worker",
            namespace="live-worker",
            worker_session_mode=WorkerSessionMode.ISOLATED,
            description="Live result-finalizer compatibility probe",
            instruction=(
                "Follow the task exactly. The available tool is optional. "
                "Return a concise terminal answer."
            ),
            card_version="1",
            model_policy=policy,
            workspace=AllocationWorkspace(root=tmp_path, path=workspace_path),
            tools={"inspect_marker": inspect_marker},  # type: ignore[dict-item]
            state=state,
            resources=state.resources,
            a2a_base_url="https://runtime.invalid",
            runtime_settings=RuntimeSettings(
                llmGatewayUrl=GATEWAY_URL,
                llmGatewayToken=GATEWAY_TOKEN,
                artifactApiUrl="https://control.invalid",
                requestTimeoutSeconds=180,
            ),
        )
        runtime = await AdkWorkerRuntimeFactory().create(context)
        assert isinstance(runtime, AdkWorkerRuntime)
        assert runtime._agent is not None
        assert runtime._agent.output_schema is None
        assert runtime._agent.tools
        assert runtime._pipeline.finalizer is not None
        try:
            completion = await runtime.invoke(
                StageContentRequest(
                    apiVersion=API_VERSION,
                    deadline=datetime.now(UTC) + timedelta(hours=1),
                    subtaskId="live-finalizer-1",
                    objective="Confirm the separated result-finalizer path",
                    instructions=(
                        "Return the phrase LIVE_RESULT_FINALIZER_OK in the terminal answer."
                    ),
                    parameters={},
                    artifacts={},
                    resultArtifacts={},
                )
            )
        finally:
            await runtime.finalize(datetime.now(UTC) + timedelta(seconds=5))

        assert completion.failure is None
        assert completion.result is not None
        assert completion.result.subtask_id == "live-finalizer-1"
        assert "LIVE_RESULT_FINALIZER_OK" in completion.result.result
        assert completion.result.summarized is False
        assert completion.result.observations.tools.get("inspect_marker") is None or (
            completion.result.observations.tools["inspect_marker"].calls == 1
        )

    asyncio.run(scenario())


@pytest.mark.skipif(
    not GATEWAY_URL or not GATEWAY_TOKEN,
    reason="live LLM Gateway environment is not configured",
)
def test_live_router_uses_runtime_loop_and_named_workers() -> None:
    from contractor_runtime.contracts.planner import PlannerInvocation, PlannerOperationResult
    from contractor_runtime.planner.loop import PlannerLoop

    async def scenario():
        selected = []

        class Host:
            async def execute(self, name, arguments):
                if name == "execute_current_subtask":
                    selected.append(arguments["worker_name"])
                return PlannerOperationResult(
                    apiVersion=API_VERSION,
                    result={"ok": True},
                    stop=name == "finish",
                    escalate=name == "finish",
                )

        model = OpenAICompatibleGatewayLlm(
            model=GATEWAY_MODEL,
            client_handle=new_gateway_client(
                base_url=GATEWAY_URL, api_key=GATEWAY_TOKEN, timeout_seconds=180.0
            ),
        )
        invocation = PlannerInvocation(
            input="Call builder, then reviewer, then finish. Use the declared tools in that order.",
            tools=[
                {
                    "name": "execute_current_subtask",
                    "description": "Execute the named Worker",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "worker_name": {"type": "string", "enum": ["builder", "reviewer"]}
                        },
                        "required": ["worker_name"],
                        "additionalProperties": False,
                    },
                },
                {
                    "name": "finish",
                    "description": "Finish after both Workers",
                    "parameters": {
                        "type": "object",
                        "properties": {},
                        "additionalProperties": False,
                    },
                },
            ],
        )
        policy = ResolvedModelPolicy(
            ref=ModelPolicyRef(policyId="live-router", version="1", digest="sha256:" + "a" * 64),
            model=GATEWAY_MODEL,
            maxModelCalls=4,
            maxWorkerCalls=2,
            maxOutputTokens=512,
            maxTotalTokens=10000,
        )
        try:
            await asyncio.wait_for(
                PlannerLoop(model, Host(), policy).run(
                    invocation, "Route using exactly one declared tool per turn."
                ),
                timeout=180,
            )
        finally:
            await model.close()
        assert selected == ["builder", "reviewer"]

    asyncio.run(scenario())
