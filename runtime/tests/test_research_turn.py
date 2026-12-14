import asyncio
import hashlib
import json

import pytest
from fakes.worker_state import WorkerState
from test_text_artifacts_toolset import MemoryArtifactClient, runtime_settings

from contractor_runtime.core.input_errors import ToolInputError
from contractor_runtime.toolsets.text_artifacts.tools import TextArtifactsToolsetFactory
from contractor_runtime.workspace import AllocationWorkspace


def digest(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


def measured():
    state = {"schema": "contractor.research.state.v1", "goal": "Check the schedule"}
    state["turn"] = 2
    state["candidates"] = [
        {"key": "days@1", "reserve": False},
        {"key": "week@2", "reserve": False},
        {"key": "other@1", "reserve": True},
        {"key": "old@1", "reserve": False, "supersededBy": "week@2"},
    ]
    state["table"] = {
        "checks": [
            {
                "id": "morning",
                "question": "First shift?",
                "group": "camera",
                "outcomes": [True, False],
            },
            {
                "id": "weekend",
                "question": "Second shift?",
                "group": "clock",
                "outcomes": [True, False],
            },
        ]
    }
    for q in state["table"]["checks"]:
        q["channel"] = "evidence"
        q["predictions"] = {"days": {"value": True}, "week": {"value": False}}
    state["observations"] = [{"id": "weekend", "observed": False}]
    return state


async def assigned(tmp_path, state, **other):
    runtime = WorkerState()
    client = MemoryArtifactClient()
    refs = {}
    for key, value in {"state": state, **other}.items():
        raw = json.dumps(value).encode()
        refs[key] = client.seed("inputs", key, "application/json", raw)
        client.seed("inputs", key, "application/json", b"{}")
    runtime.resources.invocation_artifacts = refs
    runtime.resources.selected_versions.assign(list(refs.values()))
    tools = await TextArtifactsToolsetFactory(lambda *_: client).create_selected(
        selected=["read_research_context", "record_research_review"],
        allocation_id="allocation-1",
        run_id="run-1",
        namespace="judge",
        runtime_settings=runtime_settings(),
        workspace=AllocationWorkspace(root=tmp_path, path=tmp_path),
        resources=runtime.resources,
    )
    return tools["read_research_context"], tools["record_research_review"], client, refs


def test_observer_sees_only_exact_selected_material(tmp_path):
    async def scenario():
        state = measured()
        decision = {
            "schema": "contractor.research.next.v1",
            "kind": "execute",
            "turn": 2,
            "target": "morning@1",
            "action": "observe",
            "state": {"digest": digest(json.dumps(state).encode())},
            "predictions": {"days@1": {"value": True}},
        }
        original = {
            "morning": {"question": "First shift?", "group": "camera", "material": "Yes"},
            "weekend": {"question": "Second shift?", "group": "clock", "material": "Unrelated"},
        }
        for change in ("none", "group", "question", "absent", "digest", "extra"):
            readings = {k: v.copy() for k, v in original.items()}
            args = {"decision": decision.copy(), "measurements": readings}
            if change in ("group", "question"):
                readings["morning"][change] = "different"
            elif change == "absent":
                del readings["morning"]
            elif change == "digest":
                args["decision"]["state"] = {"digest": "stale"}
            elif change == "extra":
                args["source"] = {}
            read, record, client, _ = await assigned(tmp_path, state, **args)
            with pytest.raises(ToolInputError):
                await record("insufficient", "", [], "wrong role")
            if change in ("digest", "extra"):
                with pytest.raises(ToolInputError):
                    await read()
                continue
            assert await read() == {
                "turn": 2,
                "action": "observe",
                "target": "morning@1",
                "question": "First shift?",
                "group": "camera",
                "outcomes": [True, False],
                "material": readings["morning"]["material"] if change == "none" else None,
            }
            assert client.write_calls == 0

    asyncio.run(scenario())


def test_review_binds_exact_state_and_observed_ids(tmp_path):
    async def scenario():
        state = measured()
        read, record, client, refs = await assigned(tmp_path, state)
        assert (await read())["observations"] == state["observations"]
        for key, ids in [
            ("week@1", ["weekend"]),
            ("week@2", []),
            ("week@2", ["weekend"] * 2),
            ("week@2", ["morning"]),
            ("week@2", ["other"]),
            ("days@1", ["weekend"]),
            ("old@1", ["weekend"]),
            ("other@1", ["weekend"]),
        ]:
            with pytest.raises(ToolInputError):
                await record("sufficient", key, ids, "reason")
        for reason in ("  ", "я" * 1025):
            with pytest.raises(ToolInputError):
                await record("insufficient", "", [], reason)
        assert client.write_calls == 0
        await record("sufficient", "week@2", ["weekend"], "я" * 1024)
        result = json.loads(client.bindings["judge", "review"].data)
        assert result["state"] == {
            "ref": refs["state"].model_dump(),
            "digest": digest(json.dumps(state).encode()),
        }
        assert result["candidate"] == "week@2" and result["observations"] == ["weekend"]
        # The judgement can differ for identical observations.
        await record("insufficient", "", ["weekend"], "Need another origin")
        assert json.loads(client.bindings["judge", "review"].data)["decision"] == "insufficient"

    asyncio.run(scenario())


def test_review_does_not_count_unknown_or_override_hard_conflicts(tmp_path):
    async def scenario():
        for cell in ({"value": 0}, {"outside": "wrong scope"}, {"unknown": "late"}):
            state = measured()
            state["table"]["checks"][1]["predictions"]["week"] = cell
            _, record, _, _ = await assigned(tmp_path, state)
            with pytest.raises(ToolInputError):
                await record("sufficient", "week@2", ["weekend"], "reason")
        state = measured()
        state["observations"].append({"id": "morning", "observed": True})
        state["table"]["checks"][0]["channel"] = "fact"
        _, record, _, _ = await assigned(tmp_path, state)
        with pytest.raises(ToolInputError, match="contradicts"):
            await record("sufficient", "week@2", ["weekend"], "reason")
        state["table"]["checks"][0]["channel"] = "evidence"
        _, record, _, _ = await assigned(tmp_path, state)
        await record("sufficient", "week@2", ["weekend"], "Morning source is noisy")

    asyncio.run(scenario())


def test_review_at_maximum_table_size(tmp_path):
    async def scenario():
        state = measured()
        state["candidates"] = [{"key": f"v{i}@1", "reserve": False} for i in range(16)]
        rows = [
            {
                "id": f"q{q}",
                "question": str(q),
                "channel": "evidence",
                "group": "shared",
                "outcomes": [True, False],
                "predictions": {f"v{i}": {"value": i == q % 16} for i in range(16)},
            }
            for q in range(24)
        ]
        state["table"]["checks"] = rows
        state["observations"] = [{"id": q["id"], "observed": True} for q in rows]
        _, record, client, _ = await assigned(tmp_path, state)
        await record("sufficient", "v0@1", [q["id"] for q in rows], "Includes conflicting evidence")
        assert client.write_calls == 1
        rows.append(rows[0])
        read, _, _, _ = await assigned(tmp_path, state)
        with pytest.raises(ToolInputError):
            await read()

    asyncio.run(scenario())
