"""Real ownership boundaries retain safe metadata before cancellation settles."""

from __future__ import annotations

import asyncio
import json
import logging
import threading

import httpx
import pytest
from fakes.clock import advance_clock, run_with_advanceable_clock

from contractor_runtime.core.async_tasks import join_owned_task
from contractor_runtime.core.diagnostics import (
    MAX_PENDING_TASKS,
    MAX_SNAPSHOT_BYTES,
    SLOW_PHASE_SECONDS,
    bind_correlation,
    correlation_fields,
    invocation_deadline,
    pending_snapshot,
    phase,
)
from contractor_runtime.llm.client import _close_response, new_gateway_client
from contractor_runtime.llm.recovery import RecoveryDecision
from contractor_runtime.log import JsonFormatter

SECRET = "private-payload-URL-credential-canary"
IDENTITY = {
    "instanceId": "runtime-1",
    "allocationId": "allocation-1",
    "runId": "run-1",
    "stageExecutionId": "stage-1",
    "invocationId": "worker-1",
    "traceId": "a" * 32,
}


def events(caplog):
    return [
        json.loads(JsonFormatter().format(record))
        for record in caplog.records
        if record.name == "contractor_runtime.core.diagnostics"
    ]


def test_phase_uses_injected_clock_and_preserves_allocation_context(caplog):
    async def scenario():
        clock = [100.0]
        with bind_correlation(**IDENTITY):
            async with invocation_deadline(150):
                with phase("transport_body", clock=lambda: clock[0], deadline=140, attempt=2):
                    clock[0] += 2
        assert correlation_fields() == {}

    caplog.set_level(logging.DEBUG, logger="contractor_runtime.core.diagnostics")
    asyncio.run(scenario())
    observed = events(caplog)
    assert [item["outcome"] for item in observed] == ["started", "succeeded"]
    assert all(all(item[key] == value for key, value in IDENTITY.items()) for item in observed)
    assert observed[-1]["durationMs"] == 2000
    assert observed[-1]["remainingMs"] == 38000
    assert observed[-1]["invocationRemainingMs"] == 48000
    assert observed[-1]["attempt"] == 2


def test_long_phase_warns_once_and_cancels_its_scoped_timer(caplog):
    async def scenario():
        with bind_correlation(**IDENTITY), phase("recovery_wait"):
            advance_clock(SLOW_PHASE_SECONDS + 1)
            for _ in range(3):
                await asyncio.sleep(0)
            advance_clock(SLOW_PHASE_SECONDS + 1)
            for _ in range(3):
                await asyncio.sleep(0)
        advance_clock(SLOW_PHASE_SECONDS + 1)
        await asyncio.sleep(0)

    caplog.set_level(logging.DEBUG, logger="contractor_runtime.core.diagnostics")
    run_with_advanceable_clock(scenario())
    observed = events(caplog)
    assert len([item for item in observed if item["outcome"] == "slow"]) == 1
    assert observed[-1]["outcome"] == "succeeded"


@pytest.mark.parametrize("projection_fails", [False, True])
def test_slow_join_observes_current_child_frames_without_abandoning_child(
    caplog, monkeypatch, projection_fails
):
    if projection_fails:

        def broken_projection(_task):
            raise RuntimeError(SECRET)

        monkeypatch.setattr("contractor_runtime.core.diagnostics._safe_frames", broken_projection)

    async def scenario():
        child = asyncio.create_task(asyncio.sleep(1000), name=SECRET)
        with bind_correlation(**IDENTITY):
            owner = asyncio.create_task(join_owned_task(child), name=SECRET)
        for _ in range(3):
            await asyncio.sleep(0)
        advance_clock(SLOW_PHASE_SECONDS + 1)
        for _ in range(3):
            await asyncio.sleep(0)
        slow = [item for item in events(caplog) if item["outcome"] == "slow"]
        assert len(slow) == 1
        if projection_fails:
            assert "ownedTaskFrames" not in slow[0]
        else:
            assert "asyncio.tasks.sleep" in slow[0]["ownedTaskFrames"]
            assert len(slow[0]["ownedTaskFrames"]) <= 256
        assert slow[0]["runId"] == IDENTITY["runId"]
        owner.cancel()
        await asyncio.sleep(0)
        owner.cancel()
        await asyncio.sleep(0)
        assert not owner.done() and not child.done()
        child.cancel()
        assert await owner
        assert child.cancelled()

    caplog.set_level(logging.DEBUG, logger="contractor_runtime.core.diagnostics")
    run_with_advanceable_clock(scenario())
    assert SECRET not in json.dumps(events(caplog))


@pytest.mark.parametrize("boundary", ["transport_headers", "recovery_acquire", "recovery_wait"])
def test_hanging_gateway_transport_and_authority_expose_the_last_phase(caplog, boundary):
    async def scenario():
        started = asyncio.Event()
        block = asyncio.Event()

        class Authority:
            async def update(self, _model, _request_id, action, *_args):
                if action == "acquire":
                    started.set()
                    if boundary == "recovery_acquire":
                        await block.wait()
                    return RecoveryDecision(
                        allowed=False, retry_after_seconds=60, requires_retry=True
                    )
                return RecoveryDecision(allowed=True, retry_after_seconds=0, requires_retry=False)

        async def gateway(_request):
            started.set()
            await block.wait()
            return httpx.Response(200, json={"ok": True})

        async with httpx.AsyncClient(transport=httpx.MockTransport(gateway)) as http:
            handle = new_gateway_client(
                base_url="https://private.example/" + SECRET,
                api_key=SECRET,
                timeout_seconds=900,
                http_client=http,
                recovery=Authority() if boundary.startswith("recovery") else None,
            )
            with bind_correlation(**IDENTITY):
                task = asyncio.create_task(
                    handle.complete({"model": "worker", "prompt": SECRET}), name=SECRET
                )
            await started.wait()
            if boundary == "recovery_wait":
                await asyncio.sleep(0)
            with bind_correlation(**IDENTITY):
                pending_snapshot(allocation_id="allocation-1")
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            await handle.close()

    caplog.set_level(logging.DEBUG, logger="contractor_runtime.core.diagnostics")
    asyncio.run(scenario())
    observed = events(caplog)
    pending = [
        item for item in observed if item["outcome"] == "pending" and item["phase"] == boundary
    ]
    assert len(pending) == 1
    assert pending[0]["runId"] == "run-1" and pending[0]["callId"]
    assert pending[0]["ownedTaskFrames"]
    assert SECRET not in json.dumps(observed)
    assert "private.example" not in json.dumps(observed)
    assert "https" not in json.dumps(observed)
    assert any(item["phase"] == boundary and item["outcome"] == "cancelled" for item in observed)
    if boundary == "transport_headers":
        assert pending[0]["requestTimeoutMs"] == 900000


def test_response_close_is_joined_after_repeated_cancel_and_is_visible_before_return(caplog):
    async def scenario():
        started, finish = asyncio.Event(), asyncio.Event()

        class Stream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b"ok"

            async def aclose(self):
                started.set()
                await finish.wait()

        response = httpx.Response(200, stream=Stream())
        with bind_correlation(**IDENTITY):
            close = asyncio.create_task(_close_response(response), name=SECRET)
        await started.wait()
        close.cancel()
        await asyncio.sleep(0)
        close.cancel()
        await asyncio.sleep(0)
        assert not close.done()
        with bind_correlation(**IDENTITY):
            pending_snapshot(allocation_id="allocation-1")
        pending = [item for item in events(caplog) if item["outcome"] == "pending"]
        assert any(item["phase"] == "response_close" for item in pending)
        assert any(item.get("ownerPhase") == "response_close_join" for item in pending)
        finish.set()
        with pytest.raises(asyncio.CancelledError):
            await close
        assert response.is_closed

    caplog.set_level(logging.DEBUG, logger="contractor_runtime.core.diagnostics")
    asyncio.run(scenario())
    observed = events(caplog)
    assert SECRET not in json.dumps(observed)
    assert (
        len(
            [
                item
                for item in observed
                if item["phase"] == "owned_task_join" and item["outcome"] == "cancelled"
            ]
        )
        == 1
    )


def test_cost_observation_native_thread_keeps_its_owner_until_joined(caplog):
    async def scenario():
        started, unblock = asyncio.Event(), threading.Event()
        loop = asyncio.get_running_loop()

        def cost(_model, _headers, _body):
            loop.call_soon_threadsafe(started.set)
            unblock.wait()

        async def gateway(_request):
            return httpx.Response(200, json={"ok": True})

        async with httpx.AsyncClient(transport=httpx.MockTransport(gateway)) as http:
            handle = new_gateway_client(
                base_url="https://private.example",
                api_key=SECRET,
                timeout_seconds=900,
                http_client=http,
            )
            handle.cost_observer = cost
            with bind_correlation(**IDENTITY):
                task = asyncio.create_task(handle.complete({"model": "worker", "prompt": SECRET}))
            await started.wait()
            task.cancel()
            await asyncio.sleep(0)
            try:
                assert not task.done()
                with bind_correlation(**IDENTITY):
                    pending_snapshot(allocation_id="allocation-1")
                pending = [item for item in events(caplog) if item["outcome"] == "pending"]
                assert any(item.get("ownerPhase") == "cost_observation" for item in pending)
            finally:
                unblock.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            await handle.close()

    caplog.set_level(logging.DEBUG, logger="contractor_runtime.core.diagnostics")
    asyncio.run(scenario())
    assert SECRET not in json.dumps(events(caplog))


def test_snapshot_is_bounded_and_correlations_do_not_mix_four_allocations(caplog):
    async def scenario():
        started = [asyncio.Event() for _ in range(20)]
        unblock = asyncio.Event()

        async def owned(index):
            with (
                bind_correlation(**{**IDENTITY, "allocationId": f"allocation-{index % 4}"}),
                phase("transport_body"),
            ):
                started[index].set()
                await unblock.wait()

        tasks = [asyncio.create_task(owned(index), name=SECRET) for index in range(20)]
        await asyncio.gather(*(gate.wait() for gate in started))
        try:
            pending_snapshot(allocation_id="allocation-2")
            selected = [
                item for item in events(caplog) if item["message"] == "Runtime pending operation"
            ]
            assert len(selected) == 5
            assert all(item["allocationId"] == "allocation-2" for item in selected)
            caplog.clear()
            pending_snapshot()
            selected = [
                item for item in events(caplog) if item["message"] == "Runtime pending operation"
            ]
            assert len(selected) <= MAX_PENDING_TASKS
            assert len(json.dumps(events(caplog)).encode()) <= MAX_SNAPSHOT_BYTES
            assert any(item.get("snapshotTruncated") is True for item in events(caplog))
        finally:
            unblock.set()
            await asyncio.gather(*tasks)

    caplog.set_level(logging.DEBUG, logger="contractor_runtime.core.diagnostics")
    asyncio.run(scenario())


def test_owned_join_never_cancels_the_child_and_drops_arbitrary_task_name(caplog):
    async def scenario():
        finish = asyncio.Event()
        child = asyncio.create_task(finish.wait(), name=SECRET)
        with bind_correlation(**IDENTITY):
            owner = asyncio.create_task(join_owned_task(child))
        await asyncio.sleep(0)
        owner.cancel()
        await asyncio.sleep(0)
        assert not child.cancelling() and not owner.done()
        pending_snapshot(allocation_id="allocation-1")
        finish.set()
        assert await owner is True
        await child

    caplog.set_level(logging.DEBUG, logger="contractor_runtime.core.diagnostics")
    asyncio.run(scenario())
    assert SECRET not in json.dumps(events(caplog))


def test_worker_stop_logs_pending_owner_before_exit_when_flush_is_unconfirmed(
    tmp_path,
    monkeypatch,
    caplog,
):
    from fakes.allocation import allocation_context, allocation_owner
    from test_allocation_stop import make_adk_service, release

    from contractor_runtime.allocation import AllocationError

    async def scenario():
        state, service, exits = await make_adk_service(tmp_path)
        owner = allocation_owner(service)
        context = allocation_context(service)
        original_abort = context.worker.abort
        original_flush = context.adapter_host.flush

        async def reject(_deadline):
            raise RuntimeError(SECRET)

        async def failed_flush(**_kwargs):
            return False

        with monkeypatch.context() as patch:
            patch.setattr(context.worker, "abort", reject)
            patch.setattr(context.adapter_host, "flush", failed_flush)
            patch.setattr(
                type(context.adapter_host), "flush_timeout_seconds", property(lambda _: 5)
            )
            with pytest.raises(AllocationError):
                await service.expire_control_lease(30)
        assert exits == [70]
        observed = events(caplog)
        failure = next(
            item
            for item in observed
            if item["phase"] == "allocation_fence" and item["outcome"] == "failed"
        )
        assert failure["ownerPhase"] == "worker" and failure["exceptionType"] == "RuntimeError"
        assert failure["instanceId"] == state.instance_id
        assert failure["allocationId"] == context.allocation_id
        assert failure["runId"] == context.run_id
        assert failure["stageExecutionId"] == context.stage_execution_id
        assert any(item.get("flushSettled") is False for item in observed)
        pending_index = next(
            index
            for index, item in enumerate(observed)
            if item["phase"] == "allocation_fence" and item["outcome"] == "pending"
        )
        exit_index = next(
            index for index, item in enumerate(observed) if item["outcome"] == "exit_requested"
        )
        assert pending_index < exit_index
        assert SECRET not in json.dumps(observed)
        assert (
            context.worker.abort == original_abort and context.adapter_host.flush == original_flush
        )
        # Injected force_exit returns. Finish only the test-owned resources.
        await service.expire_control_lease(30)
        await release(service)
        assert owner.exit_requested

    caplog.set_level(logging.DEBUG, logger="contractor_runtime.core.diagnostics")
    asyncio.run(scenario())


def test_existing_otlp_trace_identity_matches_protobuf_and_erases_on_close():
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

    from contractor_runtime.adapters.host import RuntimeAdapterMetricsState
    from contractor_runtime.adapters.instrumentation import diagnostic_trace_id
    from contractor_runtime.adapters.otlp_http import OTLPInstrumentation

    instrumentation = OTLPInstrumentation(
        RuntimeAdapterMetricsState(),
        {"service.name": "test"},
        secret_values=(SECRET,),
        max_pending_spans=10,
        max_pending_bytes=65536,
    )
    identity = diagnostic_trace_id(instrumentation)
    span = instrumentation.start_span("contractor.worker.model")
    span.end(outcome="succeeded")
    exported = ExportTraceServiceRequest.FromString(instrumentation.export_request())
    actual = exported.resource_spans[0].scope_spans[0].spans[0].trace_id.hex()
    assert identity == actual
    instrumentation.close()
    assert diagnostic_trace_id(instrumentation) is None
    assert diagnostic_trace_id(None) is None

    class Unsafe:
        diagnostic_trace_id = "https://private.example/" + SECRET

    assert diagnostic_trace_id(Unsafe()) is None

    class Broken:
        @property
        def diagnostic_trace_id(self):
            raise RuntimeError(SECRET)

    assert diagnostic_trace_id(Broken()) is None


@pytest.mark.parametrize("broken_provider", ["snapshot", "report_metrics", "logger"])
def test_optional_diagnostic_failure_cannot_prevent_fence_or_exit(
    tmp_path,
    monkeypatch,
    broken_provider,
):
    from fakes.allocation import allocation_context
    from test_allocation_stop import make_adk_service, release

    from contractor_runtime.allocation import AllocationError

    async def scenario():
        state, service, exits = await make_adk_service(tmp_path)
        context = allocation_context(service)

        async def reject(_deadline):
            raise RuntimeError(SECRET)

        def fail(*_args, **_kwargs):
            raise RuntimeError(SECRET)

        async def settled_flush(**_kwargs):
            return True

        with monkeypatch.context() as patch:
            patch.setattr(context.worker, "abort", reject)
            patch.setattr(
                type(context.adapter_host), "flush_timeout_seconds", property(lambda _: 5)
            )
            patch.setattr(context.adapter_host, "flush", settled_flush)
            if broken_provider == "snapshot":
                patch.setattr("contractor_runtime.core.diagnostics._safe_frames", fail)
            elif broken_provider == "logger":
                patch.setattr("contractor_runtime.core.diagnostics.logger.log", fail)
            else:
                patch.setattr(context.adapter_host, "report_metrics", fail)
            with pytest.raises(AllocationError) as caught:
                await service.expire_control_lease(30)
            assert caught.value.code == "worker_stop_unconfirmed"
            assert exits == [70]
            assert (await state.snapshot("allocation-1")).process_state.value == "fenced"
        await service.expire_control_lease(30)
        await release(service)

    asyncio.run(scenario())


def test_one_call_identity_links_assembly_transport_and_adaptation(caplog):
    from google.adk.models.llm_request import LlmRequest
    from google.genai import types

    from contractor_runtime.llm.openai import OpenAICompatibleGatewayLlm

    async def scenario():
        async def gateway(_request):
            return httpx.Response(
                200,
                json={
                    "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(gateway)) as http:
            handle = new_gateway_client(
                base_url="https://private.example",
                api_key=SECRET,
                timeout_seconds=900,
                http_client=http,
            )
            model = OpenAICompatibleGatewayLlm(model="worker", client_handle=handle)
            request = LlmRequest(
                contents=[types.Content(role="user", parts=[types.Part(text=SECRET)])]
            )
            with bind_correlation(**IDENTITY):
                async for _response in model.generate_content_async(request):
                    assert correlation_fields() == IDENTITY
            await model.close()

    caplog.set_level(logging.DEBUG, logger="contractor_runtime.core.diagnostics")
    asyncio.run(scenario())
    observed = events(caplog)
    selected = [
        item
        for item in observed
        if item["phase"]
        in {
            "request_assembly",
            "transport_headers",
            "transport_body",
            "response_decode",
            "response_adapt",
        }
    ]
    assert {item["phase"] for item in selected} == {
        "request_assembly",
        "transport_headers",
        "transport_body",
        "response_decode",
        "response_adapt",
    }
    assert len({item["callId"] for item in selected}) == 1
    assert SECRET not in json.dumps(observed)


def test_child_close_snapshot_keeps_request_and_invocation_deadlines(caplog):
    async def scenario():
        clock = [100.0]
        started, finish = asyncio.Event(), asyncio.Event()

        async def close():
            with phase("response_close", clock=lambda: clock[0]):
                started.set()
                await finish.wait()

        with bind_correlation(**IDENTITY):
            async with invocation_deadline(150):
                with phase("transport_attempt", clock=lambda: clock[0], deadline=140):
                    task = asyncio.create_task(close())
                    await started.wait()
                    clock[0] = 102
                    pending_snapshot(allocation_id="allocation-1")
                    finish.set()
                    await task
        pending = [
            item
            for item in events(caplog)
            if item["phase"] == "response_close" and item["outcome"] == "pending"
        ]
        assert len(pending) == 1
        assert pending[0]["remainingMs"] == 38000
        assert pending[0]["invocationRemainingMs"] == 48000

    caplog.set_level(logging.DEBUG, logger="contractor_runtime.core.diagnostics")
    asyncio.run(scenario())


def test_gateway_response_links_are_observed_before_owned_close_and_do_not_leak(caplog):
    async def scenario():
        closing, finish = asyncio.Event(), asyncio.Event()
        requests = []

        class ClosingResponse(httpx.Response):
            async def aclose(self):
                closing.set()
                await finish.wait()
                await super().aclose()

        async def gateway(request):
            requests.append(request)
            if len(requests) == 1:
                return ClosingResponse(
                    200,
                    headers={
                        "x-litellm-call-id": "litellm-call-1234",
                        "x-other-secret": SECRET,
                    },
                    json={"id": "chatcmpl-response-5678", "privateContent": SECRET},
                )
            return httpx.Response(200, json={"ok": True})

        async with httpx.AsyncClient(transport=httpx.MockTransport(gateway)) as http:
            handle = new_gateway_client(
                base_url="https://private.example",
                api_key=SECRET,
                timeout_seconds=900,
                http_client=http,
            )
            with bind_correlation(**IDENTITY):
                first = asyncio.create_task(handle.complete({"model": "worker", "prompt": SECRET}))
            await closing.wait()
            try:
                assert not first.done()
                observed = [item for item in events(caplog) if item["outcome"] == "observed"]
                assert len(observed) == 2
                assert observed[0]["phase"] == "transport_headers"
                assert observed[0]["gatewayRequestId"] == "litellm-call-1234"
                assert observed[1]["phase"] == "response_decode"
                assert observed[1]["providerResponseId"] == "chatcmpl-response-5678"
                assert len({item["callId"] for item in observed}) == 1
                assert all(item["runId"] == IDENTITY["runId"] for item in observed)
                assert SECRET not in json.dumps(events(caplog))
                first_call = observed[0]["callId"]
            finally:
                finish.set()
            assert await first == {"id": "chatcmpl-response-5678", "privateContent": SECRET}
            caplog.clear()
            with bind_correlation(**IDENTITY):
                assert await handle.complete({"model": "worker"}) == {"ok": True}
            later = events(caplog)
            assert all(item.get("callId") != first_call for item in later)
            assert all(
                "gatewayRequestId" not in item and "providerResponseId" not in item
                for item in later
            )
            assert "x-litellm-call-id" not in requests[0].headers
            assert "gatewayRequestId" not in requests[0].headers
            assert "providerResponseId" not in requests[0].headers
            await handle.close()

    caplog.set_level(logging.DEBUG, logger="contractor_runtime.core.diagnostics")
    asyncio.run(scenario())


def test_gateway_header_link_survives_a_blocked_cost_observation(caplog):
    async def scenario():
        started, unblock = asyncio.Event(), threading.Event()
        loop = asyncio.get_running_loop()

        def cost(_model, _headers, _body):
            loop.call_soon_threadsafe(started.set)
            unblock.wait()

        async def gateway(_request):
            return httpx.Response(
                200,
                headers={"x-litellm-call-id": "litellm-header-1234"},
                json={"id": "chatcmpl-body-5678", "privateContent": SECRET},
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(gateway)) as http:
            handle = new_gateway_client(
                base_url="https://private.example",
                api_key=SECRET,
                timeout_seconds=900,
                http_client=http,
            )
            handle.cost_observer = cost
            with bind_correlation(**IDENTITY):
                pending = asyncio.create_task(handle.complete({"model": "worker"}))
            await started.wait()
            try:
                observed = [item for item in events(caplog) if item["outcome"] == "observed"]
                assert len(observed) == 1
                assert observed[0]["gatewayRequestId"] == "litellm-header-1234"
                assert "providerResponseId" not in observed[0]
                assert not pending.done()
                assert SECRET not in json.dumps(events(caplog))
            finally:
                unblock.set()
            assert (await pending)["id"] == "chatcmpl-body-5678"
            await handle.close()

    caplog.set_level(logging.DEBUG, logger="contractor_runtime.core.diagnostics")
    asyncio.run(scenario())


@pytest.mark.parametrize(
    "unsafe_id", ["https://private.example/secret", "bad id", "x" * 257, SECRET]
)
def test_gateway_response_observations_drop_unsafe_ids_and_other_headers(caplog, unsafe_id):
    async def scenario():
        async def gateway(_request):
            return httpx.Response(
                200,
                headers={
                    "x-litellm-call-id": unsafe_id,
                    "x-request-id": SECRET,
                    "x-other-secret": SECRET,
                },
                json={"id": unsafe_id, "privateContent": SECRET},
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(gateway)) as http:
            handle = new_gateway_client(
                base_url="https://private.example",
                api_key=SECRET,
                timeout_seconds=900,
                http_client=http,
            )
            with bind_correlation(**IDENTITY):
                assert await handle.complete({"model": "worker"}) == {
                    "id": unsafe_id,
                    "privateContent": SECRET,
                }
            await handle.close()

    caplog.set_level(logging.DEBUG, logger="contractor_runtime.core.diagnostics")
    asyncio.run(scenario())
    observed = [item for item in events(caplog) if item["outcome"] == "observed"]
    assert len(observed) == 2
    assert all(
        "gatewayRequestId" not in item and "providerResponseId" not in item for item in observed
    )
    assert SECRET not in json.dumps(events(caplog))


def test_optional_gateway_header_link_failure_never_retries_a_success(caplog):
    async def scenario():
        calls = 0

        class BrokenDiagnosticHeaders(httpx.Headers):
            def get(self, key, default=None):
                if key == "x-litellm-call-id":
                    raise RuntimeError(SECRET)
                return super().get(key, default)

        async def gateway(_request):
            nonlocal calls
            calls += 1
            response = httpx.Response(200, json={"id": "chatcmpl-1234", "ok": True})
            response.headers = BrokenDiagnosticHeaders(response.headers)
            return response

        async with httpx.AsyncClient(transport=httpx.MockTransport(gateway)) as http:
            handle = new_gateway_client(
                base_url="https://private.example",
                api_key=SECRET,
                timeout_seconds=900,
                http_client=http,
            )
            with bind_correlation(**IDENTITY):
                assert await handle.complete({"model": "worker"}) == {
                    "id": "chatcmpl-1234",
                    "ok": True,
                }
            assert calls == 1
            await handle.close()

    caplog.set_level(logging.DEBUG, logger="contractor_runtime.core.diagnostics")
    asyncio.run(scenario())
    assert SECRET not in json.dumps(events(caplog))
