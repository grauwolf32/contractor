"""Ordinary A2A Planner invocation carries safe context into host waits."""

import asyncio
import json
import logging
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from contractor_runtime.core.diagnostics import (
    bind_correlation,
    correlation_fields,
    pending_snapshot,
)
from contractor_runtime.llm.cost import CostCollector
from contractor_runtime.log import JsonFormatter
from contractor_runtime.planner import runtime as planner_runtime
from contractor_runtime.planner import server_host


def test_planner_before_model_wait_has_trusted_context_and_native_deadline(caplog, monkeypatch):
    async def scenario():
        monkeypatch.setattr(asyncio.get_running_loop(), "time", lambda: 100.0)
        now = datetime(2026, 11, 29, tzinfo=UTC)
        clock = Mock(wraps=datetime)
        clock.now.return_value = now
        monkeypatch.setattr(planner_runtime, "datetime", clock)
        monkeypatch.setattr(server_host, "datetime", clock)
        started, finish = asyncio.Event(), asyncio.Event()

        async def blocked(*_args, **_kwargs):
            started.set()
            await finish.wait()

        transport = Mock(planner_operation=AsyncMock(side_effect=blocked))

        class Loop:
            def __init__(self, _model, host, _policy, **_kwargs):
                self.host = host

            async def run(self, _planner, _instruction):
                await self.host.execute("before_model", {"retainedBytes": 0})

        monkeypatch.setattr(planner_runtime, "PlannerLoop", Loop)
        context = SimpleNamespace(
            allocation_id="allocation-1",
            run_id="run-1",
            stage_execution_id="stage-1",
            logical_agent_name="planner_executor",
            description="Planner",
            card_version="1",
            a2a_base_url="https://runtime.test",
            model_policy=object(),
        )
        with bind_correlation(instanceId="runtime-1"):
            runtime = planner_runtime.PlannerRuntime(
                context, object(), transport, Mock(), CostCollector()
            )
        request = SimpleNamespace(
            planner=SimpleNamespace(compaction=None),
            deadline=now + timedelta(seconds=120),
            instructions="private-payload-credential-canary",
        )
        task = asyncio.create_task(runtime.invoke(request), name="private-task-name")
        await started.wait()
        pending_snapshot(allocation_id="allocation-1")
        observed = [
            json.loads(JsonFormatter().format(record))
            for record in caplog.records
            if record.name == "contractor_runtime.core.diagnostics"
        ]
        operation = next(
            item
            for item in observed
            if item.get("phase") == "planner_operation" and item["outcome"] == "pending"
        )
        assert operation["ownerPhase"] == "before_model"
        assert operation["runId"] == "run-1"
        assert operation["stageExecutionId"] == "stage-1"
        assert operation["instanceId"] == "runtime-1"
        assert operation["logicalAgentName"] == "planner_executor"
        assert operation["invocationId"]
        assert operation["remainingMs"] == operation["invocationRemainingMs"] == 120000
        assert transport.planner_operation.call_args.kwargs["timeout_seconds"] == 120
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert runtime._active is None
        assert correlation_fields() == {}
        assert "private-payload-credential-canary" not in json.dumps(observed)
        assert "private-task-name" not in json.dumps(observed)

    caplog.set_level(logging.DEBUG, logger="contractor_runtime.core.diagnostics")
    asyncio.run(scenario())
