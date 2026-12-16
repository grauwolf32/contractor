"""Portable compact@1 state using real isolated ADK Workers and one external reply."""

import asyncio
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
from fakes.model import text_result, tool_call
from fakes.worker_state import WorkerState
from test_adk_runtime import AdkWorkerRuntime, CapturingScriptedLlm, agent_template, stage_request
from test_run_artifacts_toolset import FakeArtifactClient, RunArtifactsToolsetFactory, create_tools
from test_worker_checkpoint import Transfer, _ask
from test_worker_compaction import compact_context, summary, usage

from contractor_runtime.contracts.allocation import HumanQuestionPolicy, WorkerCheckpoint


async def _run(path, transfer, script, effects, *, tools=None):
    async def read_artifact(tag: str):
        effects.append(tag)
        return {"result": "source-" + tag}

    context = compact_context(
        path, WorkerState(), {"read_artifact": read_artifact, **(tools or {})}
    )
    resume = transfer.snapshot is not None
    context = replace(
        context,
        template_ref=agent_template().ref,
        ask_human=HumanQuestionPolicy(
            sourceStageExecutionId=context.stage_execution_id, options=["markdown", "both"]
        ),
        stage_execution_id="resume-1" if resume else context.stage_execution_id,
        allocation_id="allocation-2" if resume else context.allocation_id,
        checkpoint=WorkerCheckpoint(mode="resume", artifact=transfer.ref) if resume else None,
    )
    model = CapturingScriptedLlm(model="scripted", responses=script)
    compactor = CapturingScriptedLlm(
        model="compactor", responses=[summary("After reply" if resume else "First summary")]
    )
    runtime = AdkWorkerRuntime(
        context,
        model,
        model_factory=lambda _: compactor,
        feedback_client_factory=lambda *_: transfer,
    )
    await runtime.start()
    try:
        request = stage_request().model_copy(update={"artifacts": {}, "parameters": {}})
        result = await runtime.invoke(request)
        return result, model.payloads, compactor.payloads, context.state.compaction_progress()
    finally:
        await runtime.finalize(datetime.now(UTC) + timedelta(seconds=10))


def _read(tag, prompt=10):
    return usage(tool_call("read_artifact", {"tag": tag}, call_id="read-" + tag), prompt)


def _history(group, prompt):
    return usage(
        tool_call("read_context_history", {"group": group}, call_id=f"history-{group}"), prompt
    )


@pytest.mark.parametrize("args", [{"namespace": "inputs"}, {"namespace": "inputs", "cursor": None}])
def test_last_artifact_page_survives_compaction_and_restore(tmp_path, args):
    async def scenario():
        client = FakeArtifactClient()
        factory = RunArtifactsToolsetFactory(lambda _allocation, _settings: client)
        tools = await create_tools(factory, WorkerState(), ["list_artifacts"])
        store = Transfer()
        result, _, summaries, _ = await _run(
            tmp_path / "pause",
            store,
            [
                usage(tool_call("list_artifacts", args, call_id="page"), 10),
                _read("b"),
                _read("c", 520),
                usage(_ask(), 12),
            ],
            [],
            tools=tools,
        )
        assert result.pause == store.ref and len(summaries) == 1
        result, calls, _, progress = await _run(
            tmp_path / "resume", store, [_history(1, 20), text_result("Done")], [], tools=tools
        )
        assert not result.failure and progress.archive_reads == 1 and client.list_calls == 1
        assert "memory.allowed_input" in json.dumps(calls[-1]["messages"])

    asyncio.run(scenario())


@pytest.mark.parametrize("incoming", [True, False])
def test_compacted_pause_refuses_private_artifact_cursors(tmp_path, incoming):
    async def list_artifacts(cursor: str | None = None):
        return {"artifacts": [], "nextCursor": None if cursor else "private"}

    async def scenario():
        store = Transfer()
        args = {"cursor": "private"} if incoming else {}
        result, _, _, _ = await _run(
            tmp_path,
            store,
            [usage(tool_call("list_artifacts", args, call_id="page"), 10), usage(_ask(), 12)],
            [],
            tools={"list_artifacts": list_artifacts},
        )
        assert result.failure and result.failure.code == "worker_checkpoint_failed"
        assert store.snapshot is None

    asyncio.run(scenario())


async def _pause(path):
    store = Transfer()
    effects = []
    result, calls, summaries, progress = await _run(
        path,
        store,
        [
            _read("a"),
            _read("b"),
            _read("c", 520),
            usage(_ask(), 12),
        ],
        effects,
    )
    assert result.failure is None and result.pause == store.ref
    assert len(calls) == 4 and len(summaries) == progress.generation == 1
    assert effects == ["a", "b", "c"]
    return store


def test_compact_then_restore_and_compact_again(tmp_path):
    async def scenario():
        store = await _pause(tmp_path / "pause")
        saved = store.snapshot
        assert saved["compact"]["markers"][0]["lastGroup"] == 2
        assert saved["compact"]["modelBase"] == 4 and saved["compact"]["toolBase"] == 3
        assert json.dumps(saved).count("source-a") == 1
        effects = []
        result, calls, summaries, progress = await _run(
            tmp_path / "resume",
            store,
            [
                _history(1, 520),
                _history(4, 20),
                text_result("Done"),
            ],
            effects,
        )
        assert not result.failure and not effects
        assert progress.generation == 2 and progress.archive_reads == 2
        first, second, final = [json.dumps(c["messages"]) for c in calls]
        assert "First summary" in first and "source-a" not in first
        assert first.count("both") == first.count("source-c") == 1
        assert len(summaries) == 1 and json.dumps(summaries[0]["messages"]).count("both") == 1
        assert "After reply" in second and "source-a" in second and "source-b" in second
        assert "both" not in second and final.count("both") == 1

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "damage",
    [
        "marker",
        "boundary",
        "shortened",
        "turn",
        "digest",
        "base",
        "summary",
        "oversize",
        "missing",
        "private",
        "thought",
    ],
)
def test_compact_reject_before_inference(tmp_path, damage):
    from test_adk_runtime import SECRET

    async def scenario():
        store = await _pause(tmp_path / "pause")
        snapshot = store.snapshot
        saved = snapshot["compact"]
        match damage:
            case "marker":
                saved["markers"].clear()
            case "boundary":
                saved["markers"][0]["lastGroup"] = 3
            case "shortened":
                saved["markers"][0]["lastGroup"] = 1
            case "turn":
                snapshot["events"][-1]["invocation_id"] = snapshot["invocationId"]
            case "digest":
                saved["archiveDigest"] = "0" * 64
            case "base":
                saved["modelBase"] += 1
            case "summary":
                saved["summary"] = "x" * (24 * 1024 + 1)
                saved["progress"]["summaryBytes"] = len(saved["summary"])
            case "oversize":
                snapshot["events"][0]["content"]["parts"][0]["text"] = "x" * (4 << 20)
            case "missing":
                snapshot["events"].pop(1)
            case "private":
                saved["summary"] = SECRET
                saved["progress"]["summaryBytes"] = len(SECRET.encode())
            case "thought":
                snapshot["events"][1]["content"]["parts"][0]["thought"] = True
        result, calls, summaries, _ = await _run(
            tmp_path / "resume", store, [text_result("Unexpected")], []
        )
        assert result.failure and not calls and not summaries

    asyncio.run(scenario())


def test_uncompacted_author_keeps_first_answer_in_future_history(tmp_path):
    async def scenario():
        store = Transfer()
        result, _, summaries, _ = await _run(tmp_path / "pause", store, [usage(_ask(), 10)], [])
        assert result.pause and not summaries
        result, calls, summaries, progress = await _run(
            tmp_path / "resume",
            store,
            [
                _read("tail", 520),
                _history(1, 20),
                text_result("Done"),
            ],
            [],
        )
        assert not result.failure and len(summaries) == progress.generation == 1
        assert json.dumps(calls[-1]["messages"]).count("both") == 1

    asyncio.run(scenario())


def test_continuous_archive_and_budget_match_resume(tmp_path, monkeypatch):
    """Continue the in-memory owner beside a freshly restored archive."""
    from copy import deepcopy

    from contractor_runtime.worker.checkpoint import Conversation
    from contractor_runtime.worker.compaction import CompactionCoordinator

    source = {}
    snapshot = CompactionCoordinator.snapshot
    restore = CompactionCoordinator.restore
    install = Conversation.install
    upload = Conversation.upload

    def budget_values(budget):
        return tuple(
            getattr(budget, name)
            for name in (
                "model_calls",
                "tool_calls",
                "total_tokens",
                "checkpoint_model_calls",
                "checkpoint_tool_calls",
                "checkpoint_generation",
                "latest_prompt_tokens",
            )
        )

    async def keep_budget(self, session, request, budget, *args):
        source["budget"] = budget_values(budget)
        return await upload(self, session, request, budget, *args)

    async def compare_budget(self, lifecycle, budget):
        await install(self, lifecycle, budget)
        assert budget_values(budget) == source["budget"]

    def keep(self, events, progress, **kwargs):
        source["owner"] = deepcopy(self)
        source["events"] = deepcopy(events)
        return snapshot(self, events, progress, **kwargs)

    async def compare(self, saved, events):
        continuous = source["owner"]
        await continuous.observe(events[-1])
        original = [*source["events"], events[-1]]
        restored = await restore(self, saved, events)
        assert self.project(restored) == continuous.project(original)
        for group in (1, 2):
            assert self.history_page(
                saved.progress.invocation_id, group, 0
            ) == continuous.history_page(saved.progress.invocation_id, group, 0)
        current, reference = await self.plan(), await continuous.plan()
        assert current == reference
        assert self.compacted_event_ids == continuous.compacted_event_ids
        source["matched"] = True
        return restored

    monkeypatch.setattr(Conversation, "upload", keep_budget)
    monkeypatch.setattr(Conversation, "install", compare_budget)
    monkeypatch.setattr(CompactionCoordinator, "snapshot", keep)
    monkeypatch.setattr(CompactionCoordinator, "restore", compare)

    async def scenario():
        store = await _pause(tmp_path / "pause")
        result, *_ = await _run(tmp_path / "resume", store, [text_result("Done")], [])
        assert result.failure is None and source["matched"]

    asyncio.run(scenario())


def test_large_history_fragment_can_continue_after_resume(tmp_path):
    async def scenario():
        store = Transfer()
        effects = []
        first = _read("a")
        first.content.parts.insert(
            0,
            first.content.parts[0].model_copy(update={"function_call": None, "text": "a" * 48000}),
        )
        result, calls, _, _ = await _run(
            tmp_path / "pause",
            store,
            [first, _read("b"), _read("c", 520), _history(1, 10), usage(_ask(), 10)],
            effects,
        )
        assert result.pause and len(calls) == 5
        page = next(
            part["function_response"]["response"]
            for e in store.snapshot["events"]
            for part in e["content"]["parts"]
            if part.get("function_response", {}).get("name") == "read_context_history"
        )
        follow = usage(
            tool_call(
                "read_context_history",
                {"group": 1, "position": page["nextPosition"]},
                call_id="follow",
            ),
            10,
        )
        result, calls, _, progress = await _run(
            tmp_path / "resume", store, [follow, text_result("Done")], effects
        )
        assert result.failure is None and progress.archive_reads == 2
        assert "invalid_history_position" not in json.dumps(calls[-1]["messages"])
        assert effects == ["a", "b", "c"]

    asyncio.run(scenario())
