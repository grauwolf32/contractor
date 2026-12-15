import asyncio
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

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


async def assigned(
    tmp_path,
    state,
    *,
    writer="record_research_review",
    reader="read_research_context",
    compact=False,
    **other,
):
    runtime = WorkerState()
    client = MemoryArtifactClient()
    refs = {}
    for key, value in {"state": state, **other}.items():
        raw = (
            value.encode()
            if key == "draft"
            else json.dumps(value, separators=(",", ":") if compact else None).encode()
        )
        media = "text/plain" if key == "draft" else "application/json"
        refs[key] = client.seed("inputs", key, media, raw)
        client.seed("inputs", key, "application/json", b"{}")
    runtime.resources.invocation_artifacts = refs
    runtime.resources.selected_versions.assign(list(refs.values()))
    tools = await TextArtifactsToolsetFactory(lambda *_: client).create_selected(
        selected=[reader, writer],
        allocation_id="allocation-1",
        run_id="run-1",
        namespace="judge",
        runtime_settings=runtime_settings(),
        workspace=AllocationWorkspace(root=tmp_path, path=tmp_path),
        resources=runtime.resources,
    )
    return tools[reader], tools[writer], client, refs


def test_observer_sees_only_exact_selected_material(tmp_path):
    async def scenario():
        state = measured()
        decision = {
            "schema": "contractor.research.next.v1",
            "kind": "execute",
            "turn": 2,
            "target": "morning@1",
            "action": "observe",
            "actionKind": "observe",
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
                "actionKind": "observe",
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


def selection(state, action, target, source=None):
    decision = {
        "schema": "contractor.research.next.v1",
        "kind": "execute",
        "turn": state["turn"],
        "action": action,
        "actionKind": action,
        "target": target,
        "state": {"digest": digest(json.dumps(state).encode())},
    }
    if source is not None:
        decision["source"] = {"digest": digest(json.dumps(source).encode())}
    return decision


@pytest.mark.parametrize("value", [False, 0, "0"])
def test_observation_binds_exact_reading_without_model_supplied_destination(tmp_path, value):
    async def scenario():
        state = measured()
        row = state["table"]["checks"][0]
        row["outcomes"] = [True, value]
        params = dict(
            writer="record_research_observation",
            decision=selection(state, "observe", "morning@1"),
            measurements={
                "morning": {"group": "camera", "question": "First shift?", "material": "meter"}
            },
        )
        params["decision"]["action"] = "read"
        _, record, client, _ = await assigned(tmp_path, state, **params)
        for bad in [v for v in (False, 0, "0", 1) if type(v) is not type(value) or v != value]:
            with pytest.raises(ToolInputError):
                await record("meter", bad)
        with pytest.raises(ToolInputError):
            await record("я" * 161, value)
        assert client.write_calls == 0
        result = await record("meter", value)
        assert result["artifact"]["name"] == "observation"
        doc = json.loads(client.bindings["judge", "observation"].data)
        assert doc == dict(
            schema="contractor.research.result.v1",
            kind="reading",
            turn=2,
            action="read",
            target="morning@1",
            reason="meter",
            observed=value,
        )
        assert type(doc["observed"]) is type(value)
        params["measurements"]["morning"]["group"] = "another"
        _, record, client, _ = await assigned(tmp_path, state, **params)
        with pytest.raises(ToolInputError):
            await record("guess", value)
        assert client.write_calls == 0
        await record("missing")
        doc = json.loads(client.bindings["judge", "observation"].data)
        assert doc["kind"] == "inconclusive" and "observed" not in doc

    asyncio.run(scenario())


def test_initial_proposals_freeze_questions_and_correct_before_write(tmp_path):
    async def scenario():
        state = measured()
        del state["table"]
        state.update(turn=0, observations=[], candidates=[])
        source = {
            "checks": [
                dict(id=f"q{i}", question=f"Reading {i}?", group="meter", outcomes=[True, False])
                for i in range(24)
            ]
        }
        args = dict(decision=selection(state, "explore", "behavior@1", source), source=source)
        _, draft, client, _ = await assigned(
            tmp_path, state, writer="record_research_draft", **args
        )
        with pytest.raises(ToolInputError):
            await draft("я" * 16385)
        await draft("compare two schedules")
        assert client.bindings["judge", "draft"].data == b"compare two schedules"
        _, record, client, _ = await assigned(
            tmp_path, state, writer="record_research_candidates", **args
        )
        with pytest.raises(ToolInputError):
            await record([], "author cannot interpret")
        assert client.write_calls == 0
        _, record, client, _ = await assigned(
            tmp_path, state, writer="record_research_candidates", draft="draft", **args
        )
        fc = [dict(check=q["id"], value=True) for q in reversed(source["checks"])]
        first = dict(rule="always on", assumptions="nominal", scope="local", forecasts=fc)
        for bad in [
            fc[:-1],
            fc[1:] + fc[1:2],
            [dict(check="unknown", value=True), *fc[1:]],
            [dict(check="q23", value=1), *fc[1:]],
            [dict(check="q23", value=False, unknown="maybe"), *fc[1:]],
        ]:
            with pytest.raises(ToolInputError):
                await record([dict(first, forecasts=bad)], "bad")
        for bad in [
            dict(first, predictions={}),
            dict(first, scope="я" * 129),
            dict(first, parent=None),
        ]:
            with pytest.raises(ToolInputError):
                await record([bad], "bad")
        assert client.write_calls == 0
        second = dict(
            first,
            rule="depends",
            forecasts=[
                dict(check="q23", unknown="missing"),
                dict(check="q22", outside="holiday"),
                *fc[2:],
            ],
        )
        await record([first, second], "contrast")
        doc = json.loads(client.bindings["judge", "proposals"].data)
        assert doc["kind"] == "candidates" and doc["target"] == "behavior@1"
        assert all(c["predictions"] == {} and "parent" not in c for c in doc["candidates"])
        assert [q["id"] for q in doc["checks"]] == [q["id"] for q in source["checks"]]
        assert all(q["channel"] == "evidence" for q in doc["checks"])
        assert doc["checks"][-1]["predictions"] == {
            "proposal_1": {"value": True},
            "proposal_2": {"unknown": "missing"},
        }
        assert doc["checks"][-2]["predictions"]["proposal_2"] == {"outside": "holiday"}

    asyncio.run(scenario())


def test_refinement_preserves_target_and_only_adds_a_column(tmp_path):
    async def scenario():
        state = measured()
        source = {}
        args = dict(
            decision=selection(state, "refine", "week@2", source), source=source, draft="refine"
        )
        args["decision"]["action"] = "improve"
        _, record, client, _ = await assigned(
            tmp_path, state, writer="record_research_candidates", **args
        )
        candidate = dict(
            rule="before noon",
            assumptions="",
            scope="hours",
            forecasts=[dict(check="morning", value=True), dict(check="weekend", value=False)],
        )
        await record([candidate], "time of day")
        doc = json.loads(client.bindings["judge", "proposals"].data)
        assert doc["action"] == "improve"
        assert doc["checks"] == []
        assert doc["candidates"][0]["parent"] == "week@2"
        assert doc["candidates"][0]["predictions"] == {
            "morning": {"value": True},
            "weekend": {"value": False},
        }
        _, record, client, _ = await assigned(
            tmp_path, state, writer="record_research_observation", **args
        )
        with pytest.raises(ToolInputError):
            await record("wrong role", True)
        assert client.write_calls == 0

    asyncio.run(scenario())


@pytest.mark.parametrize("kind", [None, "explore"])
def test_observation_alias_cannot_authorize_another_kind(tmp_path, kind):
    async def scenario():
        state = measured()
        decision = selection(state, "observe", "morning@1")
        if kind is None:
            del decision["actionKind"]
        else:
            decision["actionKind"] = kind
        read, record, client, _ = await assigned(
            tmp_path,
            state,
            reader="read_research_options",
            writer="record_research_observation",
            decision=decision,
            measurements={},
        )
        with pytest.raises(ToolInputError):
            await read(SimpleNamespace(invocation_id="first"))
        with pytest.raises(ToolInputError):
            await record("missing")
        assert client.write_calls == 0

    asyncio.run(scenario())


def test_shared_observation_options_preserve_types_and_bind_to_this_turn(tmp_path):
    async def scenario():
        state = measured()
        row = state["table"]["checks"][0]
        values = [False, 0, "false", "0", *range(1, 13)]
        row["outcomes"] = values
        # The selected reading is the only measurement the observer may see.
        args = dict(
            reader="read_research_options",
            writer="record_research_choice",
            decision=selection(state, "observe", "morning@1"),
            measurements={
                "morning": {"group": "camera", "question": "First shift?", "material": "log"},
                "weekend": {"group": "clock", "question": "Second shift?", "material": "private"},
            },
        )
        pin = Path(__file__).parents[2] / "api/testdata/research-observation-action.json"
        args["decision"].update(json.loads(pin.read_text()))
        ctx = SimpleNamespace(invocation_id="first")
        other = SimpleNamespace(invocation_id="second")
        for i in range(4):
            read, record, client, _ = await assigned(tmp_path, state, **args)
            view = await read(ctx)
            assert "private" not in str(view) and "predictions" not in view
            assert "outcomes" not in view and len(view["options"]) == len(values)
            assert len({x["id"] for x in view["options"]}) == len(values)
            option = view["options"][i]
            assert option["type"] == ["boolean", "integer", "string", "string"][i]
            assert type(option["value"]) is type(values[i]) and option["value"] == values[i]
            assert await read(ctx) == view
            for bad in (
                False,
                0,
                "0",
                "morning@1",
                "invented",
                [],
                (await read(other))["options"][i]["id"],
            ):
                with pytest.raises(ToolInputError):
                    await record(ctx, "invented", bad)
            assert client.write_calls == 0
            await record(ctx, "instrument", option["id"])
            result = json.loads(client.bindings["judge", "observation"].data)
            assert result["action"] == "read"
            assert result["kind"] == "reading" and result["target"] == "morning@1"
            assert type(result["observed"]) is type(values[i]) and result["observed"] == values[i]
            assert option["id"] not in str(result)

        read, record, client, _ = await assigned(tmp_path, state, **dict(args, measurements={}))
        assert (await read(ctx))["material"] is None
        with pytest.raises(ToolInputError):
            await record(ctx, "guess", (await read(ctx))["options"][0]["id"])
        assert client.write_calls == 0
        await record(ctx, "missing")
        assert json.loads(client.bindings["judge", "observation"].data)["kind"] == "inconclusive"
        args["decision"] = selection(state, "observe", "weekend@1")
        _, record, client, _ = await assigned(tmp_path, state, **args)
        with pytest.raises(ToolInputError):
            await record(ctx, "wrong target", option["id"])
        assert client.write_calls == 0
        args["decision"] = selection(state, "observe", "other@1")
        read, record, client, _ = await assigned(tmp_path, state, **args)
        with pytest.raises(ToolInputError):
            await read(ctx)
        with pytest.raises(ToolInputError):
            await record(ctx, "bad", option["id"])
        assert client.write_calls == 0

    asyncio.run(scenario())


def test_observation_raw_repair_explains_json_types_before_write(tmp_path):
    async def scenario():
        state = measured()
        _, record, client, _ = await assigned(
            tmp_path,
            state,
            writer="record_research_observation",
            decision=selection(state, "observe", "morning@1"),
            measurements={
                "morning": {"group": "camera", "question": "First shift?", "material": "meter"}
            },
        )
        with pytest.raises(ToolInputError, match=r"boolean.*without quotes"):
            await record("meter", "false")
        assert client.write_calls == 0
        await record("meter", False)
        assert json.loads(client.bindings["judge", "observation"].data)["observed"] is False

    asyncio.run(scenario())


def review_fixture():
    state = measured()
    state["candidates"] = [
        {"key": "days@1", "reserve": False, "scope": "meters"},
        {"key": "week@2", "reserve": False, "scope": "meters"},
    ]
    state["observations"] = []
    state["table"]["checks"] = []
    values = [False, 0, "0", "false"]
    for i, v in enumerate([*values, None]):
        key = f"q{i}"
        state["table"]["checks"].append(
            dict(
                id=key,
                question=f"Meter {i}?",
                group="shared",
                channel="evidence",
                outcomes=values,
                predictions={
                    "days": {"unknown": "pending"} if i == 4 else {"value": v},
                    "week": {"outside": "scope"},
                },
            )
        )
        if v is not None:
            state["observations"].insert(
                0, {"id": key, "observed": v, "treeDigest": "sha256:" + "d" * 64}
            )
    state["history"] = [{"hidden": "never include this"}]
    return state


@pytest.mark.parametrize("reader", ["read_research_answers", "read_research_rows"])
def test_review_views_keep_identity_exact_types_and_absence(tmp_path, reader):
    async def scenario():
        state = review_fixture()
        read, record, client, refs = await assigned(tmp_path, state, reader=reader)
        result = await read()
        assert "history" not in result and result["candidates"] == state["candidates"]
        for i, row in enumerate(result["checks"]):
            original = state["table"]["checks"][i]
            assert {k: row[k] for k in original} == original
            if reader == "read_research_answers":
                assert result["checks"] == state["table"]["checks"]
                assert result["observations"] == [
                    {"id": a["id"], "measuredValue": a["observed"], "treeDigest": a["treeDigest"]}
                    for a in state["observations"]
                ]
                if i == 4:
                    continue
                answer = result["observations"][3 - i]
            else:
                assert "observations" not in result
                answer = row["measurement"]
                if i == 4:
                    assert answer == {"available": False}
                    continue
                assert answer["available"] is True
            value = state["observations"][3 - i]["observed"]
            assert answer["measuredValue"] == value and type(answer["measuredValue"]) is type(value)
            assert "observed" not in answer and answer["treeDigest"] == "sha256:" + "d" * 64
        with pytest.raises(ToolInputError):
            await record("sufficient", "days@1", ["q4"], "unmeasured")
        assert client.write_calls == 0
        await record("sufficient", "days@1", ["q0", "q1"], "authors agree")
        saved = json.loads(client.bindings["judge", "review"].data)
        assert saved["state"] == {
            "ref": refs["state"].model_dump(),
            "digest": digest(json.dumps(state).encode()),
        }
        assert saved["observations"] == ["q0", "q1"]
        assert await read() == result

    asyncio.run(scenario())


def test_review_views_reject_invalid_joins_and_oversized_projection(tmp_path):
    async def scenario():
        for fault in ("duplicate", "dangling", "collision", "domain", "shadow"):
            state = review_fixture()
            if fault == "duplicate":
                state["observations"].append(state["observations"][0])
            if fault == "dangling":
                state["observations"][0]["id"] = "absent"
            if fault == "collision":
                state["table"]["checks"][1]["id"] = "q0"
            if fault == "domain":
                state["observations"][0]["observed"] = True
            if fault == "shadow":
                state["observations"][0]["available"] = False
            read, record, client, _ = await assigned(tmp_path, state, reader="read_research_rows")
            with pytest.raises(ToolInputError):
                await read()
            with pytest.raises(ToolInputError):
                await record("insufficient", "", [], "ambiguous")
            assert client.write_calls == 0
        state = measured()
        state["observations"] = []
        state["candidates"] = [{"key": f"v{i}@1", "reserve": False} for i in range(16)]
        state["table"]["checks"] = [
            dict(
                id=f"x{i}",
                question="?",
                group="one",
                outcomes=[0, 1],
                predictions={f"v{j}": {"value": 0} for j in range(16)},
            )
            for i in range(24)
        ]
        read, _, _, _ = await assigned(tmp_path, state, reader="read_research_rows")
        assert len((await read())["checks"]) == 24
        # Compact input just under the byte limit. Adding explicit gaps must fail intact.
        state["goal"] = ""
        state["goal"] = "x" * (65536 - len(json.dumps(state, separators=(",", ":"))))
        read, _, _, _ = await assigned(tmp_path, state, reader="read_research_rows", compact=True)
        with pytest.raises(ToolInputError, match="64 KiB"):
            await read()

    asyncio.run(scenario())


def evidence_pair():
    root = Path(__file__).parents[2] / "api/testdata/research-cycle"
    return tuple(
        json.loads((root / f"review-{part}.json").read_bytes()) for part in ("state", "comparison")
    )


def test_shared_review_evidence_on_exact_shared_state(tmp_path):
    async def scenario():
        state, table = evidence_pair()
        for extra in ({}, {"comparison": table}):
            read, record, client, refs = await assigned(tmp_path, state, compact=True, **extra)
            view = await read()
            assert view["observations"] == state["observations"]
            assert view["checks"] == state["table"]["checks"]
            if extra:
                assert view["evidenceTable"]["rows"] == table["rows"]
                assert view["evidenceTable"]["versions"] == ["a@2", "b@2"]
            else:
                assert "evidenceTable" not in view
            with pytest.raises(ToolInputError):
                await record("sufficient", "a@2", ["q4"], "not observed")
            with pytest.raises(ToolInputError):
                await record("sufficient", "b@2", ["q0"], "false is not zero")
            assert client.write_calls == 0
            await record("insufficient", "", ["q0"], "Need a measurement on q4")
            saved = json.loads(client.bindings["judge", "review"].data)
            assert saved["decision"] == "insufficient" and saved["observations"] == ["q0"]
            assert saved["state"] == table["state"]
            assert saved["state"]["ref"] == refs["state"].model_dump()
            await record("sufficient", "a@2", ["q1", "q2"], "All measured conditions match")
            assert json.loads(client.bindings["judge", "review"].data)["candidate"] == "a@2"

    asyncio.run(scenario())


@pytest.mark.parametrize("binding", ["comparison", "typed_comparison"])
def test_shared_review_evidence_rejects_stale_or_forged_join_before_read_or_write(
    tmp_path, binding
):
    async def scenario():
        for mutate in (
            lambda x: x["state"]["ref"].update(revision="revision-2"),
            lambda x: x["state"].update(digest=digest(b"stale")),
            lambda x: x["versions"].reverse(),
            lambda x: x["rows"].pop(),
            lambda x: x["rows"][0].update(id="q1"),
            lambda x: x["rows"][1].update(originGroup="independent"),
            lambda x: x["rows"][3].update(readingRef={"name": "unknown"}),
            lambda x: x["rows"][0].update(cells=["match", "match"]),
            lambda x: x["rows"][2].update(cells=["match", "outside"]),
            lambda x: x["rows"][-1].update(measured=True),
        ):
            state, table = evidence_pair()
            mutate(table)
            read, record, client, _ = await assigned(
                tmp_path, state, compact=True, **{binding: table}
            )
            with pytest.raises(ToolInputError):
                await read()
            with pytest.raises(ToolInputError):
                await record("insufficient", "", [], "wrong binding")
            assert client.write_calls == 0

    asyncio.run(scenario())


@pytest.mark.parametrize("binding", ["comparison", "typed_comparison"])
def test_shared_review_evidence_preserves_reading_ref_and_rejects_projection_overflow(
    tmp_path, binding
):
    async def scenario():
        state, table = evidence_pair()
        reading = {
            "ref": {"namespace": "observed", "name": "result", "revision": "r3"},
            "digest": digest(b"reading"),
        }
        state["history"] = [{"trace": {"target": "q0@1", "readingRevision": 1, "result": reading}}]
        table["rows"][0]["readingRef"] = reading
        for oversized in (False, True):
            if oversized:
                for i in range(5, 24):
                    key = f"q{i}"
                    state["table"]["checks"].append({**state["table"]["checks"][-1], "id": key})
                    table["rows"].append({**table["rows"][-1], "id": key})
                state["goal"] = "x" * (65500 - len(json.dumps(state, separators=(",", ":"))))
            table["state"]["digest"] = digest(json.dumps(state, separators=(",", ":")).encode())
            read, _, client, _ = await assigned(tmp_path, state, compact=True, **{binding: table})
            if oversized:
                with pytest.raises(ToolInputError, match="64 KiB"):
                    await read()
            else:
                view = await read()
                row = view.get("evidenceTable", view)["rows"][0]
                assert row["readingRef"] == reading and client.read_calls == 2

    asyncio.run(scenario())


def test_shared_compact_review_typed_rows_and_unchanged_publication(tmp_path):
    async def scenario():
        state, table = evidence_pair()
        state["observations"].reverse()
        table["state"]["digest"] = digest(json.dumps(state, separators=(",", ":")).encode())
        read, record, client, _ = await assigned(
            tmp_path, state, compact=True, typed_comparison=table
        )
        view = await read()
        assert set(view) == {"goal", "turn", "candidates", "rows", "provenance"}
        rows = view["rows"]
        assert rows[0]["reading"]["observed"] == {"boolean": False}
        assert rows[0]["reading"]["index"] == 3
        assert rows[0]["forecasts"]["b@2"] == {"integer": 0, "status": "conflict"}
        assert rows[1]["reading"]["observed"] == {"integer": 0}
        assert rows[2]["reading"]["observed"] == {"string": "0"}
        assert rows[2]["forecasts"]["b@2"] == {"unknown": "not specified", "status": "unknown"}
        assert rows[3]["forecasts"]["b@2"] == {"outside": "different mode", "status": "outside"}
        assert "reading" not in rows[4] and not rows[4]["measured"]
        assert rows[4]["forecasts"]["a@2"]["status"] == "unmeasured"
        assert client.read_calls == 2
        for candidate, ids in (
            ("b@2", ["q0"]),
            ("a@2", ["q4"]),
            ("b@2", ["q2", "q3"]),
            ("a@1", ["q1"]),
        ):
            with pytest.raises(ToolInputError):
                await record("sufficient", candidate, ids, "wrong")
        assert client.write_calls == 0
        await record("sufficient", "a@2", ["q0", "q1"], "Both match")
        saved = json.loads(client.bindings["judge", "review"].data)
        assert saved["state"] == table["state"] and saved["candidate"] == "a@2"
        read, record, client, _ = await assigned(
            tmp_path, state, compact=True, typed_comparison=table, comparison=table
        )
        with pytest.raises(ToolInputError):
            await read()
        with pytest.raises(ToolInputError):
            await record("insufficient", "", [], "mixed")
        assert client.write_calls == client.read_calls == 0

    asyncio.run(scenario())


def test_shared_compact_review_rejects_oversize_on_direct_write(tmp_path):
    async def scenario():
        state, table = evidence_pair()
        # With enough versions the tagged row is larger than the normal table.
        # Size the original just below the cap so only the typed projection exceeds it.
        for i in range(2, 16):
            key = f"alternative{i}"
            state["candidates"].append({**state["candidates"][0], "key": key + "@2"})
            state["table"]["versions"].append(
                {"key": key, "revision": 2, "id": "hypothesis_" + key}
            )
            table["versions"].append(key + "@2")
            for check, row in zip(state["table"]["checks"], table["rows"], strict=True):
                check["predictions"][key] = check["predictions"]["a"]
                row["cells"].append(row["cells"][0])
        for i in range(5, 24):
            key = f"q{i}"
            state["table"]["checks"].append({**state["table"]["checks"][-1], "id": key})
            table["rows"].append({**table["rows"][-1], "id": key})

        def pin():
            table["state"]["digest"] = digest(json.dumps(state, separators=(",", ":")).encode())

        pin()
        read, _, _, _ = await assigned(tmp_path, state, compact=True, comparison=table)
        size = len(json.dumps(await read(), separators=(",", ":")))
        state["goal"] += "x" * (65535 - size)
        pin()
        read, _, _, _ = await assigned(tmp_path, state, compact=True, comparison=table)
        assert len(json.dumps(await read(), separators=(",", ":"))) == 65535
        read, record, client, _ = await assigned(
            tmp_path, state, compact=True, typed_comparison=table
        )
        with pytest.raises(ToolInputError, match="64 KiB"):
            await read()
        with pytest.raises(ToolInputError, match="64 KiB"):
            await record("insufficient", "", [], "missing")
        assert client.write_calls == 0

    asyncio.run(scenario())
