from __future__ import annotations

import asyncio
import json
import logging
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, Mock

import pytest

from contractor_runtime.artifacts import ArtifactTransportError
from contractor_runtime.contracts.base import API_VERSION
from contractor_runtime.contracts.planner import MAX_PLANNER_OPERATION_BYTES, PlannerOperationResult
from contractor_runtime.core.diagnostics import bind_correlation
from contractor_runtime.log import JsonFormatter
from contractor_runtime.planner import server_host
from contractor_runtime.planner.host import PlannerStoppedError
from contractor_runtime.planner.server_host import ServerPlannerHost


def test_planner_operation_diagnostics_do_not_log_custom_tool_names_or_arguments(caplog):
    async def scenario():
        reply = PlannerOperationResult(
            apiVersion=API_VERSION, result={}, stop=False, escalate=False
        )
        transport = Mock(planner_operation=AsyncMock(return_value=reply.model_dump(by_alias=True)))
        host = ServerPlannerHost(
            "allocation-1", transport, deadline=datetime.now(UTC) + timedelta(minutes=1)
        )
        with bind_correlation(runId="run-1", allocationId="allocation-1"):
            await host.execute("private_tool_canary", {"payload": "private_argument_canary"})

    caplog.set_level(logging.DEBUG, logger="contractor_runtime.core.diagnostics")
    asyncio.run(scenario())
    observed = [
        json.loads(JsonFormatter().format(record))
        for record in caplog.records
        if record.name == "contractor_runtime.core.diagnostics"
    ]
    assert any(
        item.get("phase") == "planner_operation" and item.get("ownerPhase") == "tool"
        for item in observed
    )
    assert "private_tool_canary" not in json.dumps(observed)
    assert "private_argument_canary" not in json.dumps(observed)


@pytest.mark.parametrize("disconnect", [False, True])
def test_planner_operation_uses_stage_deadline_and_replays_identical_request(
    monkeypatch, disconnect
):
    async def scenario():
        now = datetime(2026, 11, 26, tzinfo=UTC)
        clock = Mock(wraps=datetime)
        clock.now.return_value = now
        monkeypatch.setattr(server_host, "datetime", clock)
        reply = PlannerOperationResult(
            apiVersion=API_VERSION, result={"accepted": True}, stop=True, escalate=True
        )
        response = reply.model_dump(mode="json", by_alias=True, exclude_none=True)
        responses = (
            [ArtifactTransportError("response lost"), response] if disconnect else [response]
        )
        transport = Mock(planner_operation=AsyncMock(side_effect=responses))
        host = ServerPlannerHost("allocation-1", transport, deadline=now + timedelta(hours=1))
        assert await host.execute("execute_current_subtask", {"subtask_id": "0"}) == reply
        attempts = transport.planner_operation.call_args_list
        assert len(attempts) == (2 if disconnect else 1)
        assert all(call.kwargs["timeout_seconds"] == 3600 for call in attempts)
        if disconnect:
            assert attempts[0] == attempts[1]

    asyncio.run(scenario())


def test_planner_host_expires_before_sending_an_operation(monkeypatch):
    async def scenario():
        now = datetime(2026, 11, 26, tzinfo=UTC)
        clock = Mock(wraps=datetime)
        clock.now.return_value = now
        monkeypatch.setattr(server_host, "datetime", clock)
        transport = Mock(planner_operation=AsyncMock())
        host = ServerPlannerHost("allocation-1", transport, deadline=now)
        with pytest.raises(PlannerStoppedError) as error:
            await host.execute("before_model", {})
        assert error.value.code == "planner_deadline_exceeded"
        transport.planner_operation.assert_not_called()

    asyncio.run(scenario())


def test_private_transport_operation_deadline_does_not_change_other_requests():
    from contractor_runtime._allocation_rpc import AllocationRPC

    async def scenario():
        owner = Mock(execute=AsyncMock())
        client = AllocationRPC(owner, "https://control.test", "runtime-1", 1)
        await client.planner_operation("allocation-1", {}, timeout_seconds=3600)
        await client.list_artifacts("allocation-1", {})
        assert [call.args[3] for call in owner.execute.call_args_list] == [3600, 1]

    asyncio.run(scenario())


def test_planner_host_rejects_oversized_operation_without_transport_or_retry():
    async def scenario():
        transport = Mock(planner_operation=AsyncMock())
        host = ServerPlannerHost(
            "allocation-1", transport, deadline=datetime.now(UTC) + timedelta(minutes=1)
        )
        with pytest.raises(PlannerStoppedError) as error:
            await host.execute("add_subtask", {"instructions": "x" * MAX_PLANNER_OPERATION_BYTES})
        assert error.value.code == "planner_operation_invalid"
        assert not error.value.retryable
        transport.planner_operation.assert_not_called()

    asyncio.run(scenario())


@pytest.mark.parametrize("retryable", [False, True])
def test_typed_host_rejection_preserves_planner_failure_contract(retryable):
    import grpc

    from contractor_runtime.artifacts import ArtifactAPIError

    async def scenario():
        transport = Mock(
            planner_operation=AsyncMock(
                side_effect=ArtifactAPIError(
                    grpc.StatusCode.UNAVAILABLE if retryable else grpc.StatusCode.INVALID_ARGUMENT,
                    "internal_error" if retryable else "invalid_request",
                    retryable,
                )
            )
        )
        host = ServerPlannerHost(
            "allocation-1", transport, deadline=datetime.now(UTC) + timedelta(minutes=1)
        )
        with pytest.raises(PlannerStoppedError) as failure:
            await host.execute("before_model", {})
        assert failure.value.code == (
            "planner_execution_failed" if retryable else "planner_operation_invalid"
        )
        assert failure.value.retryable is retryable
        assert transport.planner_operation.call_count == 1

    asyncio.run(scenario())
