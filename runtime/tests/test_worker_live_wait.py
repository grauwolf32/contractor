"""Probe the ADK boundary only. The test driver stands in for Server admission."""

import asyncio
import json
from contextlib import aclosing
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
from fakes.model import text_result, tool_call
from fakes.worker_state import WorkerState
from google.adk.events import Event
from google.genai import types
from test_adk_runtime import (
    AdkWorkerRuntime,
    CapturingScriptedLlm,
    agent_template,
    assert_balanced_tool_calls,
    build_context,
    stage_request,
)
from test_worker_checkpoint import Transfer, _ask, _author

from contractor_runtime.contracts.allocation import HumanQuestionPolicy
from contractor_runtime.contracts.base import WorkerSessionMode

REPORT = '# Rivers\n\nRivers run downhill.\n\n{"direction":"downhill"}'


class Transport(Transfer):
    def __init__(self):
        self.writes = []
        self.reads = []

    async def write_artifact(self, ref, **kwargs):
        self.writes.append(len(kwargs["data"]))
        return await super().write_artifact(ref, **kwargs)

    async def read_artifact(self, ref, **kwargs):
        self.reads.append(ref)
        return await super().read_artifact(ref, **kwargs)


async def probe(path, *, eager, elapsed, store=None):
    effects = []

    async def read_artifact():
        effects.append("read")
        return {"result": "Rivers run downhill."}

    store = store or Transport()
    path.mkdir()
    context = build_context(path, WorkerState(), {"read_artifact": read_artifact})
    context = replace(
        context,
        worker_session_mode=WorkerSessionMode.ISOLATED,
        template_ref=agent_template().ref,
        ask_human=HumanQuestionPolicy(
            sourceStageExecutionId=context.stage_execution_id, options=["markdown", "both"]
        ),
    )
    request = stage_request().model_copy(update={"artifacts": {}, "parameters": {}})
    model = CapturingScriptedLlm(
        model="scripted",
        responses=[tool_call("read_artifact", {}, call_id="read-1"), _ask(), text_result(REPORT)],
    )
    worker = AdkWorkerRuntime(context, model, feedback_client_factory=lambda *_: store)
    await worker.start()
    runner = worker._runner
    run = runner.run_async
    conversation = worker._conversation
    upload = conversation.upload
    lifecycle = worker._session_lifecycle
    ledger = worker._tool_history
    opened = asyncio.get_running_loop().create_future()
    wake = asyncio.get_running_loop().create_future()

    async def upload_once(*args):
        # The expiry path in _run_adk must return the original pause receipt.
        if conversation.pause is None:
            await upload(*args)

    async def run_with_wait(**kwargs):
        async with aclosing(run(**kwargs)) as events:
            async for event in events:
                yield event
        # The SDK runner and ordinary tools have joined. Stay inside the
        # original turn so the invocation finalizer cannot delete this Session.
        ledger.joined()
        session = await lifecycle.active_session()
        budget = worker._invocation.budget
        operation = ledger.question_operation
        assert operation == 2 and not ledger.needs_seal
        if eager:
            await upload(session, request, budget, kwargs["invocation_id"], operation, None)
        opened.set_result((session.id, budget))
        if await wake >= timedelta(minutes=5):
            # Let the regular Worker pause path run. No local answer after expiry.
            return
        assert worker._runner is runner and worker._context.allocation_id == context.allocation_id
        assert worker._invocation.budget is budget
        assert lifecycle.active_session_id == kwargs["session_id"] == session.id
        assert len(model.payloads) == 2
        (call,) = [
            call
            for event in session.events
            for call in event.get_function_calls()
            if call.name == "ask_human" and call.id in event.long_running_tool_ids
        ]
        await lifecycle.service.append_event(
            session=session,
            event=Event(
                id="answer-req1",
                author="user",
                invocation_id=kwargs["invocation_id"],
                content=types.Content(
                    role="user",
                    parts=[
                        types.Part(
                            function_response=types.FunctionResponse(
                                id=call.id,
                                name="ask_human",
                                response={"choice": "both", "operationId": operation},
                            )
                        )
                    ],
                ),
            ),
        )
        # Today ordinary continuation requires a fresh SDK ID. The probe
        # permits exactly the active one after its pending external answer,
        # keeping all the plugin's other checks and the accounting reducer.
        plugin = worker._plugin
        sdk = kwargs["invocation_id"]
        assert plugin._active_sdk_invocation_id == plugin._active_invocation_id == sdk
        plugin._used_sdk_invocation_ids.remove(sdk)
        plugin.prepare_continuation(invocation_id=sdk, sdk_invocation_id=sdk)
        ledger.question_operation = None
        conversation.pause = None
        worker._agent.tools = [t for t in worker._agent.tools if t.name != "ask_human"]
        # The same SDK invocation consumes the external event without appending
        # another prompt, starting a second tool ledger or reading ArtifactStore.
        async with aclosing(run(**{**kwargs, "new_message": None})) as events:
            async for event in events:
                yield event

    runner.run_async = run_with_wait
    conversation.upload = upload_once
    task = asyncio.create_task(worker.invoke(request))
    try:
        done, _ = await asyncio.wait([opened, task], return_when=asyncio.FIRST_COMPLETED)
        assert opened in done, task.result().failure
        session_id, budget = opened.result()
        assert lifecycle.active_session_id == session_id and worker._invocation.lock.locked()
        assert (budget.model_calls, budget.tool_calls, budget.total_tokens) == (2, 2, 20)
        assert len(model.payloads) == 2 and effects == ["read"] and not task.done()
        assert len(store.writes) == int(eager) and not store.reads
        assert (store.snapshot is not None) == eager
        if elapsed is None:
            worker.cancel_active(task)
            with pytest.raises(asyncio.CancelledError):
                await task
            assert len(model.payloads) == 2 and len(store.writes) == int(eager)
            return
        wake.set_result(timedelta(seconds=elapsed))
        result = await task
        assert result.failure is None
        assert not store.reads
        if elapsed < 300:
            assert len(store.writes) == int(eager)
            assert result.pause is None and result.result.result == REPORT
            assert len(model.payloads) == 3
            assert (budget.model_calls, budget.tool_calls, budget.total_tokens) == (3, 2, 30)
            final_request = model.payloads[-1]
        else:
            assert len(store.writes) == 1 and result.pause == store.ref
            assert len(model.payloads) == 2
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await worker.finalize(datetime.now(UTC) + timedelta(seconds=10))
        assert not lifecycle.active_session_id and not worker._invocation.lock.locked()
        if opened.done():
            assert (
                await lifecycle.service.get_session(
                    app_name=worker._app_name,
                    user_id=worker._user_id,
                    session_id=opened.result()[0],
                )
                is None
            )

    if elapsed >= 300:
        receiver, payloads = await _author(path / "new", store, [text_result(REPORT)], effects)
        assert not receiver.failure and receiver.result.result == REPORT
        assert receiver.invocation_id == result.invocation_id
        assert len(payloads) == 1 and store.reads == [store.ref]
        final_request = payloads[0]
    assert_balanced_tool_calls(final_request)
    body = json.dumps(final_request["messages"])
    assert body.count("Rivers run downhill.") == body.count("both") == 1
    assert effects == ["read"]
    return final_request


@pytest.mark.parametrize("eager", [True, False], ids=["on-question", "on-expiry"])
def test_shared_live_or_replaced_author(tmp_path, eager):
    async def scenario():
        held = await probe(tmp_path / "live", eager=eager, elapsed=299)
        restored = await probe(tmp_path / "expired", eager=eager, elapsed=300)
        assert held["messages"] == restored["messages"]
        assert held.get("tools") == restored.get("tools")

    asyncio.run(asyncio.wait_for(scenario(), timeout=30))


@pytest.mark.parametrize("eager", [True, False], ids=["on-question", "on-expiry"])
def test_shared_cancel_held_author(tmp_path, eager):
    asyncio.run(asyncio.wait_for(probe(tmp_path / "cancel", eager=eager, elapsed=None), timeout=30))


@pytest.mark.parametrize("eager", [True, False], ids=["on-question", "on-expiry"])
def test_shared_snapshot_available_after_local_session_loss(tmp_path, eager):
    async def scenario():
        # Simulate loss of in-memory state before the reply by stopping the
        # local invocation. Only the test transport survives. Run cancellation
        # itself would revoke the right to continue on Server.
        store = Transport()
        await probe(tmp_path / "lost", eager=eager, elapsed=None, store=store)
        if not eager:
            assert store.snapshot is None and not store.writes
            return
        effects = []
        receiver, payloads = await _author(
            tmp_path / "replacement", store, [text_result(REPORT)], effects
        )
        assert not receiver.failure and receiver.result.result == REPORT
        assert receiver.invocation_id == store.snapshot["invocationId"]
        assert len(payloads) == 1 and store.reads == [store.ref] and not effects
        assert_balanced_tool_calls(payloads[0])

    asyncio.run(asyncio.wait_for(scenario(), timeout=30))
