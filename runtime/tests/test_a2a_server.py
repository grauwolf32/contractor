from __future__ import annotations

import asyncio
import json
import logging
import tempfile
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

import grpc
import pytest
from a2a.client import ClientConfig, ClientFactory
from a2a.server.agent_execution import RequestContext
from a2a.server.context import ServerCallContext
from a2a.types import (
    AgentCard,
    GetTaskRequest,
    Message,
    Part,
    Role,
    SendMessageConfiguration,
    SendMessageRequest,
    TaskState,
    TaskStatusUpdateEvent,
)
from a2a.utils.constants import TransportProtocol
from fakes.allocation import allocation_context
from fakes.model import scripted_model, text_result
from fakes.spec import allocation_spec
from google.protobuf.json_format import MessageToDict, MessageToJson, ParseDict
from google.protobuf.struct_pb2 import Value
from pydantic import ValidationError

from contractor_runtime.a2a_server import (
    MAX_A2A_REQUEST_BYTES,
    ContractorAgentExecutor,
    _result_message,
    _stage_request,
    register_a2a_gateway,
)
from contractor_runtime.allocation import AllocationService
from contractor_runtime.capabilities import CapabilitySnapshot
from contractor_runtime.contracts.allocation import (
    FinalizeAllocationRequest,
    ReleaseAllocationRequest,
)
from contractor_runtime.contracts.base import API_VERSION
from contractor_runtime.contracts.worker import StageContentRequest, WorkerCompletion, WorkerFailure
from contractor_runtime.factories import built_in_factories
from contractor_runtime.state import RuntimeState

SECRET = "recognizable-a2a-test-token"


def model_result(result: str) -> object:
    return text_result(result)


def test_a2a_sdk_round_trip_and_stale_allocation_rejection(
    tmp_path: Path, runtime_capabilities: CapabilitySnapshot, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="contractor_runtime.core.diagnostics")

    async def scenario() -> None:
        model = scripted_model([model_result("done")])
        _state, service = await allocation_service(tmp_path, model, runtime_capabilities)
        spec = allocation_spec(secret=SECRET)
        prepared = await service.prepare(spec)
        assert (
            allocation_context(service) is not None
            and allocation_context(service).worker is not None
        )
        worker = allocation_context(service).worker
        card_dict = prepared.worker_handle.agent_card
        card = ParseDict(card_dict, AgentCard())
        assert len(card.skills) == 1
        assert card.supported_interfaces[0].tenant == spec.allocation_id
        assert card.supported_interfaces[0].protocol_version == "1.0"
        assert SECRET not in str(card_dict)

        async with native_client(service, card) as client:
            sessions = await worker._session_service.list_sessions(  # type: ignore[attr-defined]
                app_name=worker._app_name,
                user_id=worker._user_id,  # type: ignore[attr-defined]
            )
            assert sessions.sessions == []

            result = await send(client, data_request(spec.allocation_id))
            decisions = [r for r in caplog.records if getattr(r, "phase", None) == "a2a_dispatch"]
            assert len(decisions) == 1
            assert decisions[0].outcome == "accepted"
            assert decisions[0].allocationId == spec.allocation_id
            assert decisions[0].callId.startswith("request_")
            assert "Produce a result" not in str(vars(decisions[0]))
            assert "failure" not in result
            assert result["result"]["result"] == "done"
            assert result["result"]["subtaskId"] == "0"
            assert result["result"]["summarized"] is False
            assert result["stateRevision"] > 0
            assert len(model.requests) == 1

            invalid = await send(client, text_request(spec.allocation_id))
            assert invalid["failure"]["code"] == "invalid_stage_content"
            assert len(model.requests) == 1

            wrong_media = await send(
                client,
                data_request(
                    spec.allocation_id,
                    message_id="wrong-media",
                    media_type="application/json",
                ),
            )
            assert wrong_media["failure"]["code"] == "invalid_stage_content"
            assert len(model.requests) == 1

            wrong_version = await send(
                client,
                data_request(
                    spec.allocation_id,
                    message_id="wrong-version",
                    api_version="contractor.dev/v999",
                ),
            )
            assert wrong_version["failure"]["code"] == "invalid_stage_content"
            assert len(model.requests) == 1

            oversized = data_request(spec.allocation_id, message_id="oversized")
            oversized.message.parts[0].data.CopyFrom(
                ParseDict({"payload": "x" * MAX_A2A_REQUEST_BYTES}, Value())
            )
            with pytest.raises(Exception, match=r"[Rr]esource|[Ll]arger|[Ss]ize|[Ee]xceeds"):
                await send(client, oversized)
            assert len(model.requests) == 1
            sessions = await worker._session_service.list_sessions(  # type: ignore[attr-defined]
                app_name=worker._app_name,
                user_id=worker._user_id,  # type: ignore[attr-defined]
            )
            assert sessions.sessions == []

            await service.finalize(
                FinalizeAllocationRequest(
                    apiVersion=API_VERSION,
                    allocationId=spec.allocation_id,
                    finalizationId="finalization-1",
                    deadline=datetime.now(UTC) + timedelta(seconds=2),
                )
            )
            with pytest.raises(Exception, match="allocation_not_active"):
                await send(client, data_request(spec.allocation_id))
            assert len(model.requests) == 1

            await service.release(
                ReleaseAllocationRequest(apiVersion=API_VERSION, allocationId=spec.allocation_id)
            )
            with pytest.raises(Exception, match="allocation_not_active"):
                await send(client, data_request(spec.allocation_id))
            assert len(model.requests) == 1
            await client.close()

    asyncio.run(scenario())


def test_concurrent_a2a_message_receives_worker_busy(
    tmp_path: Path, runtime_capabilities: CapabilitySnapshot
) -> None:
    async def scenario() -> None:
        model = scripted_model([model_result("first")], block=True)
        _state, service = await allocation_service(tmp_path, model, runtime_capabilities)
        spec = allocation_spec(secret=SECRET)
        prepared = await service.prepare(spec)
        card = ParseDict(prepared.worker_handle.agent_card, AgentCard())
        assert (
            allocation_context(service) is not None
            and allocation_context(service).worker is not None
        )
        worker = allocation_context(service).worker
        async with native_client(service, card) as client:
            first = asyncio.create_task(send(client, data_request(spec.allocation_id)))
            await asyncio.wait_for(model.started.wait(), timeout=1)
            sessions = await worker._session_service.list_sessions(  # type: ignore[attr-defined]
                app_name=worker._app_name,
                user_id=worker._user_id,  # type: ignore[attr-defined]
            )
            assert len(sessions.sessions) == 1
            busy = await send(client, data_request(spec.allocation_id, message_id="second"))
            assert busy["failure"]["code"] == "worker_busy"
            assert len(model.requests) == 1
            sessions = await worker._session_service.list_sessions(  # type: ignore[attr-defined]
                app_name=worker._app_name,
                user_id=worker._user_id,  # type: ignore[attr-defined]
            )
            assert len(sessions.sessions) == 1
            model.release()
            completed = await first
            assert completed["result"]["result"] == "first"
            sessions = await worker._session_service.list_sessions(  # type: ignore[attr-defined]
                app_name=worker._app_name,
                user_id=worker._user_id,  # type: ignore[attr-defined]
            )
            assert sessions.sessions == []
            await service.finalize(
                FinalizeAllocationRequest(
                    apiVersion=API_VERSION,
                    allocationId=spec.allocation_id,
                    finalizationId="finalization-1",
                    deadline=datetime.now(UTC) + timedelta(seconds=2),
                )
            )
            await client.close()

    asyncio.run(scenario())


def test_return_immediately_exposes_working_task_while_worker_continues(
    tmp_path: Path, runtime_capabilities: CapabilitySnapshot
) -> None:
    async def scenario() -> None:
        model = scripted_model([model_result("done")], block=True)
        _state, service = await allocation_service(tmp_path, model, runtime_capabilities)
        spec = allocation_spec(secret=SECRET)
        prepared = await service.prepare(spec)
        card = ParseDict(prepared.worker_handle.agent_card, AgentCard())
        async with native_client(service, card) as client:
            request = data_request(spec.allocation_id)
            request.configuration.CopyFrom(SendMessageConfiguration(return_immediately=True))
            responses = []
            async for response in client.send_message(request):
                responses.append(response)
            assert len(responses) == 1 and responses[0].HasField("task")
            task = responses[0].task
            assert task.status.state == TaskState.TASK_STATE_WORKING
            # RETURN_IMMEDIATELY guarantees an observable working Task, not
            # that every asynchronous before-run callback has already reached
            # the model provider in the same event-loop turn.
            await asyncio.wait_for(model.started.wait(), timeout=1)

            model.release()
            for _ in range(100):
                task = await client.get_task(GetTaskRequest(tenant=spec.allocation_id, id=task.id))
                if task.status.state == TaskState.TASK_STATE_COMPLETED:
                    break
                await asyncio.sleep(0.01)
            assert task.status.state == TaskState.TASK_STATE_COMPLETED
            result = result_from_message(task.status.message)
            assert result["result"]["result"] == "done"
            await client.close()

    asyncio.run(scenario())


@asynccontextmanager
async def native_client(service, card):
    with tempfile.TemporaryDirectory(prefix="ct-grpc-", dir="/tmp") as directory:
        target = f"unix:{directory}/a2a.sock"
        server = grpc.aio.server(
            options=(("grpc.max_receive_message_length", MAX_A2A_REQUEST_BYTES),)
        )
        register_a2a_gateway(server, service)
        server.add_insecure_port(target)
        await server.start()
        client = ClientFactory(
            ClientConfig(
                streaming=False,
                grpc_channel_factory=lambda _: grpc.aio.insecure_channel(
                    target, options=(("grpc.enable_retries", 0),)
                ),
                supported_protocol_bindings=[TransportProtocol.GRPC],
            )
        ).create(card)
        try:
            yield client
        finally:
            await client.close()
            await server.stop(0)
            await server.wait_for_termination()


async def allocation_service(
    tmp_path: Path, model: object, capabilities: CapabilitySnapshot
) -> tuple[RuntimeState, AllocationService]:
    state = RuntimeState(instance_id="runtime-a2a-test")
    await state.mark_registered()
    factories = built_in_factories(
        tmp_path,
        model_factory=lambda _: model,
    )
    service = AllocationService(
        state,
        factories,
        capabilities,
        a2a_base_url="https://runtime.example",
    )
    return state, service


async def send(client: object, request: SendMessageRequest) -> dict[str, object]:
    responses = []
    async for response in client.send_message(request):  # type: ignore[attr-defined]
        responses.append(response)
    assert len(responses) == 1
    response = responses[0]
    if response.HasField("message"):
        message = response.message
    else:
        assert response.HasField("task") and response.task.status.HasField("message")
        message = response.task.status.message
    return result_from_message(message)


def result_from_message(message: Message) -> dict[str, object]:
    assert len(message.parts) == 1 and message.parts[0].HasField("data")
    assert message.parts[0].media_type == "application/vnd.contractor.worker-completion+json"
    value = MessageToDict(message.parts[0].data)
    assert isinstance(value, dict)
    return value


def data_request(
    allocation_id: str,
    *,
    message_id: str = "message-1",
    api_version: str = API_VERSION,
    media_type: str = "application/vnd.contractor.stage-content+json",
) -> SendMessageRequest:
    payload = {
        "apiVersion": api_version,
        "subtaskId": "0",
        "objective": "Produce a result",
        "instructions": "Follow the template instructions.",
        "parameters": {"mode": "test"},
        "artifacts": {},
        "deadline": (datetime.now(UTC) + timedelta(hours=1)).isoformat(),
    }
    return SendMessageRequest(
        tenant=allocation_id,
        message=Message(
            role=Role.ROLE_USER,
            message_id=message_id,
            parts=[Part(data=ParseDict(payload, Value()), media_type=media_type)],
        ),
    )


def text_request(allocation_id: str) -> SendMessageRequest:
    return SendMessageRequest(
        tenant=allocation_id,
        message=Message(
            role=Role.ROLE_USER,
            message_id="invalid-text",
            parts=[Part(text="not a StageContentRequest")],
        ),
    )


EXECUTOR_ALLOCATION = "allocation-executor"


class RecordingQueue:
    def __init__(self) -> None:
        self.events: list[object] = []

    async def enqueue_event(self, event: object) -> None:
        self.events.append(event)

    def terminal(self) -> TaskStatusUpdateEvent:
        updates = [event for event in self.events if isinstance(event, TaskStatusUpdateEvent)]
        assert updates
        return updates[-1]


class ExecutorWorker:
    allocation_id = EXECUTOR_ALLOCATION

    def __init__(self) -> None:
        self.invoke_error: BaseException | None = None
        self.failure_error: Exception | None = None
        self.block = False
        self.started = asyncio.Event()
        self.active: asyncio.Task[object] | None = None
        self.cancelled_owners: list[asyncio.Task[object]] = []
        self.failures: list[tuple[str, bool]] = []

    async def invoke(self, request: StageContentRequest) -> WorkerCompletion:
        del request
        if self.active is not None:
            return await self.failure_completion("worker_busy", "busy", retryable=True)
        self.active = asyncio.current_task()
        try:
            self.started.set()
            if self.block:
                await asyncio.Event().wait()
            if self.invoke_error is not None:
                raise self.invoke_error
            raise AssertionError("scenario must block or fail")
        finally:
            self.active = None

    async def failure_completion(
        self, code: str, message: str, *, retryable: bool = False
    ) -> WorkerCompletion:
        if self.failure_error is not None:
            raise self.failure_error
        self.failures.append((code, retryable))
        return WorkerCompletion(
            apiVersion=API_VERSION,
            failure=WorkerFailure(code=code, message=message, retryable=retryable),
            invocationId="worker-rejected-1",
            stateRevision=1,
        )

    def cancel_active(self, owner: asyncio.Task[object]) -> None:
        self.cancelled_owners.append(owner)
        if self.active is not None and self.active is owner:
            self.active.cancel()


def executor_context(task_id: str) -> RequestContext:
    return RequestContext(
        call_context=ServerCallContext(tenant=EXECUTOR_ALLOCATION),
        request=data_request(EXECUTOR_ALLOCATION, message_id=f"message-{task_id}"),
        task_id=task_id,
        context_id="context-1",
    )


def test_executor_turns_an_escaping_worker_error_into_a_failed_task() -> None:
    async def scenario() -> None:
        worker = ExecutorWorker()
        worker.invoke_error = RuntimeError("Worker State did not produce a terminal revision")
        executor = ContractorAgentExecutor(worker)  # type: ignore[arg-type]
        queue = RecordingQueue()

        await executor.execute(executor_context("task-1"), queue)  # type: ignore[arg-type]

        status = queue.terminal().status
        assert status.state == TaskState.TASK_STATE_FAILED
        result = result_from_message(status.message)
        assert result["failure"] == {
            "code": "worker_execution_failed",
            "message": "Worker execution failed",
            "retryable": True,
        }
        assert "terminal revision" not in str(queue.events)
        assert executor._invocations == {}

        worker.failure_error = RuntimeError("State unavailable")
        second = RecordingQueue()
        await executor.execute(executor_context("task-2"), second)  # type: ignore[arg-type]
        status = second.terminal().status
        assert status.state == TaskState.TASK_STATE_FAILED
        assert not status.HasField("message")

    asyncio.run(scenario())


def test_executor_cancel_targets_only_the_task_owning_the_invocation() -> None:
    async def scenario() -> None:
        worker = ExecutorWorker()
        worker.block = True
        executor = ContractorAgentExecutor(worker)  # type: ignore[arg-type]
        active = asyncio.create_task(
            executor.execute(executor_context("task-active"), RecordingQueue())  # type: ignore[arg-type]
        )
        await asyncio.wait_for(worker.started.wait(), timeout=1)

        busy_queue = RecordingQueue()
        await executor.execute(executor_context("task-busy"), busy_queue)  # type: ignore[arg-type]
        assert result_from_message(busy_queue.terminal().status.message)["failure"]["code"] == (
            "worker_busy"
        )
        for stale in ("task-busy", "task-unknown"):
            await executor.cancel(executor_context(stale), RecordingQueue())  # type: ignore[arg-type]
        await asyncio.sleep(0)
        assert not active.done()

        await executor.cancel(executor_context("task-active"), RecordingQueue())  # type: ignore[arg-type]
        with pytest.raises(asyncio.CancelledError):
            await active
        assert worker.cancelled_owners == [active]
        assert executor._invocations == {}

    asyncio.run(scenario())


def test_executor_publishes_terminal_status_for_a_child_cancelled_worker() -> None:
    async def scenario() -> None:
        worker = ExecutorWorker()
        worker.invoke_error = asyncio.CancelledError()
        executor = ContractorAgentExecutor(worker)
        queue = RecordingQueue()
        owner = asyncio.current_task()
        assert owner is not None and not owner.cancelling()
        await executor.execute(executor_context("task-child-cancelled"), queue)
        assert queue.terminal().status.state == TaskState.TASK_STATE_CANCELED
        assert executor._invocations == {}
        assert worker.failures == []
        assert not owner.cancelling()

    asyncio.run(scenario())


def test_result_message_carries_the_largest_exact_integer_unchanged() -> None:
    """2^53-1 survives the DataPart's double encoding; 2^53 never reaches it."""

    maximum = 2**53 - 1
    completion = {
        "apiVersion": API_VERSION,
        "invocationId": "worker-1",
        "stateRevision": maximum,
        "result": {
            "subtaskId": "1",
            "result": "done",
            "observations": {
                "profile": "lean@1",
                "tools": {"read_file": {"calls": maximum, "failures": 0}},
                "truncated": False,
            },
            "artifacts": {},
            "summarized": False,
        },
    }
    message = _result_message(
        WorkerCompletion.model_validate(completion), executor_context("task-1")
    )
    wire = json.loads(MessageToJson(message))["parts"][0]["data"]
    assert wire["stateRevision"] == maximum
    assert wire["result"]["observations"]["tools"]["read_file"]["calls"] == maximum
    for over in (
        {"stateRevision": maximum + 1},
        {
            "result": {
                **completion["result"],
                "observations": {
                    **completion["result"]["observations"],
                    "tools": {"read_file": {"calls": maximum + 1, "failures": 0}},
                },
            }
        },
    ):
        with pytest.raises(ValidationError):
            WorkerCompletion.model_validate({**completion, **over})


@pytest.mark.parametrize("shadow", [False, True])
def test_a2a_stage_request_rejects_python_field_aliases(shadow: bool) -> None:
    context = executor_context("alias")
    payload = MessageToDict(context.message.parts[0].data)
    payload["subtask_id"] = payload["subtaskId"]
    if not shadow:
        del payload["subtaskId"]
    context.message.parts[0].data.CopyFrom(ParseDict(payload, Value()))
    with pytest.raises(ValueError):
        _stage_request(context)


def test_shared_planner_a2a_struct_restores_only_exact_integral_budgets():
    context = executor_context("planner")
    payload = json.loads(
        (
            Path(__file__).parents[2]
            / "api/testdata/v1alpha1/valid/stage-content-planner-compaction.json"
        ).read_text()
    )
    context.message.parts[0].data.CopyFrom(ParseDict(payload, Value()))
    decoded = _stage_request(context)
    assert decoded.planner.compaction.threshold == 3072
    assert type(decoded.planner.compaction.policy.max_model_calls) is int
    for threshold in (1.5, 9007199254740992):
        payload["planner"]["compaction"]["threshold"] = threshold
        context.message.parts[0].data.CopyFrom(ParseDict(payload, Value()))
        with pytest.raises(ValueError):
            _stage_request(context)


@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        ((("x-request-id", "a2a-correlation-1"),), "a2a-correlation-1"),
        ((), None),
        ((("x-request-id", "invalid value"),), None),
        ((("x-request-id", "first"), ("x-request-id", "second")), None),
    ],
)
@pytest.mark.parametrize(
    ("tenant", "expected_status"),
    [
        ("lookup-failure", grpc.StatusCode.INTERNAL),
        ("released-1", grpc.StatusCode.FAILED_PRECONDITION),
        ("a.b:c-" + "x" * 250, grpc.StatusCode.FAILED_PRECONDITION),
        ("x" * 257, grpc.StatusCode.INVALID_ARGUMENT),
    ],
)
def test_native_a2a_rejection_carries_bounded_correlation(
    metadata, expected, tenant, expected_status, caplog
):
    from a2a.types import a2a_pb2_grpc

    from contractor_runtime._grpc_metadata import REQUEST_ID_PATTERN

    class ReleasedAllocation:
        async def active_a2a_application(self, allocation_id):
            if allocation_id == "lookup-failure":
                raise RuntimeError(SECRET)
            return None

    async def scenario():
        with tempfile.TemporaryDirectory(prefix="ct-a2a-meta-", dir="/tmp") as directory:
            target = f"unix:{directory}/a2a.sock"
            server = grpc.aio.server()
            register_a2a_gateway(server, ReleasedAllocation())
            server.add_insecure_port(target)
            await server.start()
            try:
                async with grpc.aio.insecure_channel(target) as channel:
                    call = a2a_pb2_grpc.A2AServiceStub(channel).GetTask(
                        GetTaskRequest(id="task-1", tenant=tenant), metadata=metadata
                    )
                    with pytest.raises(grpc.aio.AioRpcError) as error:
                        await call
                    assert error.value.code() == expected_status
                    values = [v for k, v in await call.initial_metadata() if k == "x-request-id"]
                    assert len(values) == 1 and REQUEST_ID_PATTERN.fullmatch(values[0])
                    records = [
                        r for r in caplog.records if getattr(r, "phase", None) == "a2a_lookup"
                    ]
                    assert len(records) == 1
                    assert records[0].outcome == "rejected"
                    assert records[0].callId == values[0]
                    assert records[0].ownerPhase == "GetTask"
                    assert records[0].errorCode == error.value.details()
                    assert SECRET not in str(vars(records[0]))
                    if expected:
                        assert values == [expected]
                    else:
                        assert values[0].startswith("request_")
            finally:
                await server.stop(0)
                await server.wait_for_termination()

    asyncio.run(scenario())


@pytest.mark.parametrize("streaming", [False, True])
def test_a2a_response_keeps_its_bound_with_larger_state_envelope(streaming):
    from a2a.types import a2a_pb2 as pb
    from a2a.types import a2a_pb2_grpc

    from contractor_runtime.contracts.grpc_wire.limits import MAX_STATE_MESSAGE_BYTES

    class Handler:
        async def GetTask(self, request, context):
            return pb.Task(id="x" * MAX_A2A_REQUEST_BYTES)

        async def SubscribeToTask(self, request, context):
            yield pb.StreamResponse(task=pb.Task(id="x" * MAX_A2A_REQUEST_BYTES))

    class Provider:
        async def active_a2a_application(self, allocation_id):
            return Handler()

    async def scenario():
        with tempfile.TemporaryDirectory(prefix="ct-a2a-size-", dir="/tmp") as directory:
            target = f"unix:{directory}/a2a.sock"
            options = (
                ("grpc.max_send_message_length", MAX_STATE_MESSAGE_BYTES),
                ("grpc.max_receive_message_length", MAX_STATE_MESSAGE_BYTES),
            )
            server = grpc.aio.server(options=options)
            register_a2a_gateway(server, Provider())
            server.add_insecure_port(target)
            await server.start()
            try:
                async with grpc.aio.insecure_channel(target, options=options) as channel:
                    client = a2a_pb2_grpc.A2AServiceStub(channel)
                    with pytest.raises(grpc.aio.AioRpcError) as caught:
                        if streaming:
                            async for _ in client.SubscribeToTask(
                                pb.SubscribeToTaskRequest(id="t", tenant="a"), timeout=3
                            ):
                                raise AssertionError("oversized frame escaped")
                        else:
                            await client.GetTask(pb.GetTaskRequest(id="t", tenant="a"), timeout=3)
                    assert caught.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
                    assert caught.value.details() == "a2a_response_too_large"
            finally:
                await server.stop(0)
                await server.wait_for_termination()

    asyncio.run(scenario())
