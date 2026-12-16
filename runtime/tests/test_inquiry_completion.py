"""Terminal inquiry design and review, using the real inquiry tool and ADK runner."""

import asyncio
from datetime import UTC, datetime, timedelta

import pytest
from fakes.model import scripted_model, text_result, tool_call
from fakes.worker_state import WorkerState
from test_adk_runtime import create_runtime, stage_request
from test_inquiry import Session
from test_text_artifacts_toolset import runtime_settings

from contractor_runtime.contracts.artifacts import ArtifactRef
from contractor_runtime.toolsets.text_artifacts.tools import (
    InquiryDesignToolsetFactory,
    InquiryReviewToolsetFactory,
    TextArtifactsToolsetFactory,
)
from contractor_runtime.workspace import AllocationWorkspace


async def prepare(path, *, terminal=True, design=False):
    s = Session(path)
    _, ask = await s.tools("ask", "ask_question", state=s.goal)
    await ask(
        question="Was there a correction?",
        predictions=[{"hypothesis": "An amendment", "expected": "Signed correction."}],
    )
    decision = s.ref("ask", "decision")
    _, observe = await s.tools(
        "observe", "record_observation", state=s.goal, decision=decision, material=s.material
    )
    await observe(interpretation="Amended", quote="Signed correction.")
    _, assess = await s.tools(
        "assess",
        "assess_evidence",
        state=s.goal,
        decision=decision,
        observation=s.ref("observe", "observation"),
    )
    await assess(reason="Provisional", gap="Check for repeal", citations=[1], leader="H1")
    state = WorkerState()
    factory = InquiryReviewToolsetFactory if terminal else TextArtifactsToolsetFactory
    names = ["read_inquiry", "finish_inquiry"]
    if design:
        factory = InquiryDesignToolsetFactory if terminal else TextArtifactsToolsetFactory
        names = ["read_inquiry", "propose_questions", "request_review"]
    tools = await factory(lambda *_: s.client).create_selected(
        selected=names,
        allocation_id="allocation-1",
        run_id="run-1",
        namespace="builder",
        runtime_settings=runtime_settings(),
        workspace=AllocationWorkspace(root=path, path=path),
        resources=state.resources,
    )
    request = stage_request().model_copy(
        update={
            "artifacts": {"history": s.ref("assess", "state"), "material": s.material},
            "result_artifacts": {"review": ArtifactRef(namespace="builder", name="review")},
        }
    )
    if design:
        request = request.model_copy(
            update={
                "artifacts": {"state": s.ref("assess", "state")},
                "result_artifacts": {"decision": ArtifactRef(namespace="builder", name="decision")},
            }
        )
    s.client.write_calls = 0
    return s, state, dict(tools), request


def finish(winner="H1", call_id="write"):
    args = {"reason": "Independent assessment", "citations": [1]}
    if winner is not None:
        args["winner"] = winner
    return tool_call("finish_inquiry", args, call_id=call_id)


async def close(runtime):
    await runtime.finalize(datetime.now(UTC) + timedelta(seconds=5))


@pytest.mark.parametrize("winner", ["H1", None])
def test_review_last_call_preserves_exact_artifact_and_only_removes_echo(tmp_path, winner):
    async def scenario():
        docs = []
        for terminal in (False, True):
            s, state, tools, request = await prepare(tmp_path, terminal=terminal)
            script = [tool_call("read_inquiry", {}, call_id="read"), finish(winner)]
            if not terminal:
                script.append(text_result("Model commentary"))
            calls = len(script)
            model = scripted_model(script)
            runtime = await create_runtime(tmp_path, state, tools, model, max_model_calls=calls)
            try:
                reply = await runtime.invoke(request)
                assert reply.failure is None, reply.failure
                assert len(model.requests) == calls
                assert s.client.write_calls == 1
                assert reply.result.subtask_id == request.subtask_id
                assert reply.result.artifacts == {"review": s.ref("builder", "review")}
                assert reply.result.result == (
                    "Review saved. See the review artifact for the decision, reason and evidence."
                    if terminal
                    else "Model commentary"
                )
                assert not reply.result.summarized
                metrics = state.metrics.build_report(report_id="r", duration_ms=1).metrics
                assert metrics.model_calls == calls
                assert metrics.model_phases.finalization.model_calls == 0
                doc = s.doc("builder", "review")
                assert doc["winner"] == winner
                assert doc["decision"] == ("sufficient" if winner else "insufficient")
                assert doc["reason"] == "Independent assessment"
                assert doc["evidence"][0]["quote"] == "Signed correction."
                docs.append(s.client.bindings["builder", "review"].data)
            finally:
                await close(runtime)
        assert docs[0] == docs[1]

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "problem", ["invalid", "parallel", "mixed", "text", "read", "binding", "stale"]
)
def test_only_a_single_valid_write_can_finish(tmp_path, problem):
    async def scenario():
        s, state, tools, request = await prepare(tmp_path)
        call = finish()
        if problem == "invalid":
            call = finish("H7")
        if problem in {"parallel", "mixed"}:
            sibling = (
                finish(None, "second")
                if problem == "parallel"
                else tool_call("read_inquiry", {}, call_id="sibling")
            )
            call.content.parts.extend(sibling.content.parts)
        if problem == "read":
            call = tool_call("read_inquiry", {}, call_id="read")
        if problem == "binding":
            request = stage_request()
        if problem == "stale":
            request.artifacts["material"] = s.seed("material", "New material.")
        prose = text_result(
            "Review saved. See the review artifact for the decision, reason and evidence."
        )
        model = scripted_model([prose] if problem == "text" else [call, prose])
        runtime = await create_runtime(tmp_path, state, tools, model)
        try:
            reply = await runtime.invoke(request)
            assert reply.result is None
            if problem == "binding":
                assert reply.failure.code == "invalid_worker_result_binding"
                assert not model.requests
            else:
                assert reply.failure.code == "worker_result_missing"
            assert s.client.write_calls == 0
            assert ("builder", "review") not in s.client.bindings
        finally:
            await close(runtime)

    asyncio.run(scenario())


def test_correction_succeeds_and_a_later_invocation_cannot_reuse_it(tmp_path):
    async def scenario():
        s, state, tools, request = await prepare(tmp_path)
        model = scripted_model(
            [
                finish("H9", "invalid"),
                finish(),
                tool_call("read_inquiry", {}, call_id="later"),
                text_result("Already saved"),
            ]
        )
        runtime = await create_runtime(tmp_path, state, tools, model)
        try:
            first = await runtime.invoke(request)
            assert first.result.artifacts == {"review": s.ref("builder", "review")}
            assert len(model.requests) == 2
            later = await runtime.invoke(request.model_copy(update={"subtask_id": "1"}))
            assert later.result is None and later.failure.code == "worker_result_missing"
            assert len(model.requests) == 4 and s.client.write_calls == 1
        finally:
            await close(runtime)

    asyncio.run(scenario())


@pytest.mark.parametrize("issue", ["lost", "conflict", "foreign", "unobserved", "wrong_revision"])
@pytest.mark.parametrize("design", [False, True])
def test_confirm_exact_committed_write_before_stopping(tmp_path, issue, design):
    import grpc

    from contractor_runtime.artifacts import ArtifactAPIError, ArtifactTransportError

    async def scenario():
        s, state, tools, request = await prepare(tmp_path, design=design)
        original = s.client.write_artifact
        attempts = []

        async def write(target, **kw):
            attempts.append((target, kw))
            if issue == "conflict" or len(attempts) > 1:
                raise ArtifactAPIError(grpc.StatusCode.ABORTED, "artifact_conflict", False)
            answer = await original(target, **kw)
            if issue == "lost":
                raise ArtifactTransportError("ack lost")
            if issue == "unobserved":
                s.client._observed.pop()
                return answer
            fields = (
                {"revision": "not-this-revision"}
                if issue == "wrong_revision"
                else {"namespace": "foreign"}
            )
            return answer.model_copy(update={"artifact": answer.artifact.model_copy(update=fields)})

        s.client.write_artifact = write
        model = scripted_model([menu() if design else finish(), text_result("Done")])
        runtime = await create_runtime(tmp_path, state, tools, model)
        try:
            reply = await runtime.invoke(request)
            if issue == "lost":
                assert reply.failure is None
                slot = "decision" if design else "review"
                assert reply.result.artifacts == {slot: s.ref("builder", slot)}
                assert len(model.requests) == 1
                assert len(attempts) == 2 and attempts[0] == attempts[1]
                assert s.client.write_calls == 1
                assert len([r for r in s.client.history if r[:2] == ("builder", slot)]) == 1
            else:
                assert reply.result is None
                assert len(attempts) == 1
                if issue == "conflict":
                    assert s.client.write_calls == 0
                else:
                    assert reply.failure.code == "invalid_worker_result_binding"
                    assert len(model.requests) == 1
        finally:
            await close(runtime)

    asyncio.run(scenario())


@pytest.mark.parametrize("end", ["cancel", "timeout"])
@pytest.mark.parametrize("design", [False, True])
def test_no_success_when_cancelled_or_expired_after_write(tmp_path, end, design):
    from fakes.clock import advance_clock, run_with_advanceable_clock
    from test_adk_runtime import PAST_STAGE_DEADLINE_SECONDS

    async def scenario():
        s, state, tools, request = await prepare(tmp_path, design=design)
        original = s.client.write_artifact
        entered = asyncio.Event()
        joined = asyncio.Event()

        async def write(*args, **kw):
            result = await original(*args, **kw)
            try:
                entered.set()
                if end == "cancel":
                    await asyncio.Event().wait()
                else:
                    advance_clock(PAST_STAGE_DEADLINE_SECONDS)
                return result
            finally:
                joined.set()

        s.client.write_artifact = write
        model = scripted_model([menu() if design else finish()])
        runtime = await create_runtime(tmp_path, state, tools, model)
        try:
            task = asyncio.create_task(runtime.invoke(request))
            if end == "cancel":
                await asyncio.wait_for(entered.wait(), timeout=5)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                reply = await task
                assert reply.result is None and reply.failure.code == "worker_timeout"
            assert joined.is_set()
            assert s.client.write_calls == 1 and len(model.requests) == 1
        finally:
            await close(runtime)

    run_with_advanceable_clock(scenario())


@pytest.mark.parametrize(
    "kind", ["eligible", "missing_required", "wrong_media", "allocation_unavailable"]
)
def test_terminal_write_keeps_result_checks_without_reopening_a_saved_verdict(tmp_path, kind):
    from types import SimpleNamespace

    import grpc

    from contractor_runtime.artifacts import ArtifactAPIError

    async def scenario():
        s, state, tools, request = await prepare(tmp_path)
        model = scripted_model([finish()])
        runtime = await create_runtime(tmp_path, state, tools, model)
        checks = []

        async def check(allocation_id, document):
            checks.append(document)
            if kind == "allocation_unavailable":
                raise ArtifactAPIError(grpc.StatusCode.FAILED_PRECONDITION, kind, False)
            if kind == "wrong_media":
                return {
                    "kind": kind,
                    "slot": "review",
                    "expected": "text/plain",
                    "actual": "application/json",
                }
            if kind == "missing_required":
                return {"kind": kind, "slot": "review"}
            return {"kind": kind}

        runtime._feedback_client_factory = lambda *_: SimpleNamespace(
            allocation_id="test", transport=SimpleNamespace(check_result_artifacts=check)
        )
        try:
            answer = await runtime.invoke(
                request.model_copy(update={"check_result_artifacts": True})
            )
            ref = s.ref("builder", "review")
            assert checks == [{"artifacts": [{"slot": "review", "artifact": ref.model_dump()}]}]
            if kind == "eligible":
                assert answer.result.artifacts == {"review": ref}
            else:
                assert answer.result is None
                assert answer.failure.code == (
                    "worker_draining"
                    if kind == "allocation_unavailable"
                    else "invalid_worker_result_binding"
                )
            assert s.client.write_calls == len(model.requests) == 1
        finally:
            await close(runtime)

    asyncio.run(scenario())


@pytest.mark.parametrize("extra", ["second_writer", "editor", "summarizer"])
def test_terminal_review_has_one_completion_owner(tmp_path, extra):
    async def scenario():
        _, state, tools, _ = await prepare(tmp_path)
        model = scripted_model([])
        summary = None
        if extra == "second_writer":
            tools["other"] = tools["finish_inquiry"]
        elif extra == "editor":
            tools["write_text_artifact"] = object()
        else:
            summary = scripted_model([], model="worker-summary-model")
        with pytest.raises(ValueError, match="Terminal write"):
            await create_runtime(tmp_path, state, tools, model, summary_model=summary)
        assert not model.requests

    asyncio.run(scenario())


def menu(call_id="write"):
    questions = [{"question": q, "groups": []} for q in ("What changed?", "Who signed?")]
    return tool_call(
        "propose_questions", {"hypotheses": [], "questions": questions}, call_id=call_id
    )


def stop_design():
    return tool_call("request_review", {"reason": "No more questions."}, call_id="stop")


@pytest.mark.parametrize("kind", ["discovery", "menu", "stop"])
def test_design_ends_before_scripted_repeat(tmp_path, kind):
    async def scenario():
        for terminal in (False, True):
            s, state, tools, request = await prepare(tmp_path, terminal=terminal, design=True)
            script = []
            if kind == "discovery":
                request.artifacts["state"] = s.goal
                script.append(stop_design())  # No observation yet. Allow correction.
            script.append(stop_design() if kind == "stop" else menu())
            expected = len(script)
            script.extend([menu("repeat"), text_result("Done")])
            model = scripted_model(script)
            runtime = await create_runtime(tmp_path, state, tools, model)
            try:
                reply = await runtime.invoke(request)
                if terminal:
                    assert reply.failure is None, reply.failure
                    assert reply.result.artifacts == {"decision": s.ref("builder", "decision")}
                    assert reply.result.result == "Inquiry decision saved."
                    doc = s.doc("builder", "decision")
                    assert doc["kind"] == ("stop" if kind == "stop" else "menu")
                    assert s.client.write_calls == 1
                    assert len(model.requests) == expected
                else:
                    assert len(model.requests) == expected + 2
                    assert s.client.write_calls == 2
            finally:
                await close(runtime)

    asyncio.run(scenario())


@pytest.mark.parametrize("other", ["duplicate", "alternative", "read"])
def test_mixed_decisions_cannot_write_and_can_be_corrected_on_last_call(tmp_path, other):
    async def scenario():
        s, state, tools, request = await prepare(tmp_path, design=True)
        invalid = menu()
        sibling = {
            "duplicate": menu("other"),
            "alternative": stop_design(),
            "read": tool_call("read_inquiry", {}, call_id="read"),
        }[other]
        invalid.content.parts.extend(sibling.content.parts)
        model = scripted_model([invalid, stop_design()])
        runtime = await create_runtime(tmp_path, state, tools, model, max_model_calls=2)
        try:
            reply = await runtime.invoke(request)
            assert reply.failure is None, reply.failure
            assert reply.result.artifacts == {"decision": s.ref("builder", "decision")}
            assert s.doc("builder", "decision")["kind"] == "stop"
            assert s.client.write_calls == 1 and len(model.requests) == 2
        finally:
            await close(runtime)

    asyncio.run(scenario())


@pytest.mark.parametrize("other", ["missing", "foreign", "alias"])
def test_inquiry_design_requires_one_complete_prepared_owner(tmp_path, other):
    async def scenario():
        _, state, tools, _ = await prepare(tmp_path, design=True)
        if other == "missing":
            del tools["request_review"]
        elif other == "foreign":
            _, _, independent, _ = await prepare(tmp_path, design=True)
            tools["request_review"] = independent["request_review"]
        else:
            tools["request_review"] = tools["propose_questions"]
        with pytest.raises(ValueError, match="Terminal write"):
            await create_runtime(tmp_path, state, tools, scripted_model([]))

    asyncio.run(scenario())
