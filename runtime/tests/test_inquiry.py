import asyncio
import json

import pytest
from fakes.worker_state import WorkerState
from test_text_artifacts_toolset import MemoryArtifactClient, runtime_settings

from contractor_runtime.core.input_errors import ToolInputError
from contractor_runtime.toolsets.text_artifacts.tools import TextArtifactsToolsetFactory
from contractor_runtime.workspace import AllocationWorkspace


class Session:
    def __init__(self, path):
        self.path = path
        self.client = MemoryArtifactClient()
        self.goal = self.seed("goal", "Resolve the discrepancy")
        self.material = self.seed(
            "material", "Original note. Signed correction. A different outcome."
        )

    def seed(self, name, txt):
        return self.client.seed("inputs", name, "text/plain", txt.encode())

    async def tools(self, name, writer, **refs):
        resources = WorkerState().resources
        factory = TextArtifactsToolsetFactory(lambda *_: self.client)
        selected = ["read_inquiry", writer]
        tools = await factory.create_selected(
            selected=selected,
            allocation_id="allocation-1",
            run_id="run-1",
            namespace=name,
            runtime_settings=runtime_settings(),
            workspace=AllocationWorkspace(root=self.path, path=self.path),
            resources=resources,
        )
        resources.invocation_artifacts = refs
        resources.selected_versions.assign([r for r in refs.values() if r.revision is not None])
        assert set(tools) == set(selected)
        return tools["read_inquiry"], tools[writer]

    def ref(self, ns, key):
        row = self.client.bindings[(ns, key)]
        return self.client._known[ns, key, row.revision]

    def doc(self, ns, key):
        return json.loads(self.client.bindings[ns, key].data)


def test_open_inquiry_leader_change_and_independent_abstention(tmp_path):
    async def scenario():
        s = Session(tmp_path)
        state = s.goal
        for n in range(1, 4):
            q, o, a = f"q{n}", f"o{n}", f"a{n}"
            read, ask = await s.tools(q, "ask_question", state=state)
            before = await read()
            assert "material" not in before
            if n == 3:
                assert before["history"][1]["assessment"]["leader"] == "H2"
            await ask(
                question=f"Check {n}",
                predictions=[
                    {"hypothesis": "Initial reading", "expected": "Original note."},
                    {"hypothesis": "Amended reading", "expected": "Signed correction."},
                ],
            )
            d = s.ref(q, "decision")
            read, observe = await s.tools(
                o, "record_observation", state=state, decision=d, material=s.material
            )
            assert set(await read()) == {"question", "material"}
            with pytest.raises(ToolInputError):
                await observe(interpretation="Guess", quote="Invented")
            assert (o, "observation") not in s.client.bindings
            quote = ["Original note.", "Signed correction.", None][n - 1]
            await observe(interpretation="Check source", quote=quote)
            witness = s.ref(o, "observation")
            read, assess = await s.tools(
                a, "assess_evidence", state=state, decision=d, observation=witness
            )
            view = await read()
            assert len(view["history"]) == n
            assert "assessment" not in str(view) and "material" not in view
            assert [v["id"] for v in view["history"][-1]["predictions"]] == ["H1", "H2"]
            with pytest.raises(ToolInputError):
                await assess(reason="Guess", gap="Unclear", citations=[n], leader="H9")
            if n == 3:
                with pytest.raises(ToolInputError):
                    await assess(reason="No support", gap="Missing", citations=[3], leader="H1")
            await assess(
                reason="Reconsidered",
                gap="Check independence",
                citations=[n] if n < 3 else [],
                leader=f"H{n}" if n < 3 else None,
            )
            state = s.ref(a, "state")
        read, finish = await s.tools("final", "finish_inquiry", history=state, material=s.material)
        final = await read()
        assert "Reconsidered" not in str(final)
        assert [x["assessment"]["leader"] for x in s.doc("a3", "state")["turns"]] == [
            "H1",
            "H2",
            None,
        ]
        for citations in ([], [True], [0], [3], [1, 1], [9], ["1"]):
            with pytest.raises(ToolInputError):
                await finish("Unjustified", citations, "H1")
        assert ("final", "review") not in s.client.bindings
        await finish("Conflicting accounts", [1, 2])
        result = s.doc("final", "review")
        assert result["decision"] == "insufficient" and result["conclusion"] is None
        assert [r["quote"] for r in result["evidence"]] == ["Original note.", "Signed correction."]
        _, publish = await s.tools("check", "finish_inquiry", history=state, material=s.material)
        await publish("The correction supersedes the first note", [2], "H2")
        report = s.doc("check", "review")
        assert report["conclusion"] == "Amended reading"
        witness = report["evidence"][0]
        assert witness["source"]["revision"] == s.material.revision
        assert witness["decision"]["revision"] == s.ref("q2", "decision").revision
        assert witness["predictions"][1]["id"] == "H2"
        assert witness["quote"] == witness["predictions"][1]["expected"]
        read, _ = await s.tools("again", "ask_question", state=state)
        with pytest.raises(ToolInputError):
            await read()
        read, _ = await s.tools(
            "changed", "finish_inquiry", history=state, material=s.seed("material", "Unrelated")
        )
        with pytest.raises(ToolInputError):
            await read()

    asyncio.run(scenario())


def test_open_inquiry_assignment_and_discovery(tmp_path):
    async def scenario():
        s = Session(tmp_path)
        _, stop = await s.tools("first", "request_review", state=s.goal)
        with pytest.raises(ToolInputError):
            await stop("There is no observation")
        _, ask = await s.tools("first", "ask_question", state=s.goal)
        p = {"hypothesis": "An explanation", "expected": "A reading"}
        for predictions in ([p, p], [p] * 4, [{**p, "unexpected": True}], [{**p, "expected": " "}]):
            with pytest.raises(ToolInputError):
                await ask("Question", predictions)
        await ask("What is known?", [])
        d = s.ref("first", "decision")
        for changed in [s.seed("goal", "Changed"), s.goal.model_copy(update={"revision": None})]:
            read, _ = await s.tools(
                "observer", "record_observation", state=changed, decision=d, material=s.material
            )
            with pytest.raises(ToolInputError):
                await read()
        _, observe = await s.tools(
            "observer", "record_observation", state=s.goal, decision=d, material=s.material
        )
        await observe("An initial clue", "Original note.")
        result = s.ref("observer", "observation")
        other = s.client.seed(
            "other", "decision", "application/json", s.client.bindings["first", "decision"].data
        )
        read, _ = await s.tools(
            "assess", "assess_evidence", state=s.goal, decision=other, observation=result
        )
        with pytest.raises(ToolInputError):
            await read()
        _, assess = await s.tools(
            "assess", "assess_evidence", state=s.goal, decision=d, observation=result
        )
        with pytest.raises(ToolInputError):
            await assess("Premature", "unknown", [1], "H1")
        await assess("Discovery only", "Need a prediction", [])
        state = s.ref("assess", "state")
        _, finish = await s.tools("review", "finish_inquiry", history=state, material=s.material)
        with pytest.raises(ToolInputError):
            await finish("Premature", [1], "H1")
        for raw in [b'{"goal":"bad","goal":"duplicate"}', b"{}", b"[]"]:
            ref = s.client.seed("wrong", "state", "application/json", raw)
            read, _ = await s.tools("bad", "ask_question", state=ref)
            with pytest.raises(ToolInputError):
                await read()

    asyncio.run(scenario())


def test_shared_frozen_menu_and_blind_observation(tmp_path):
    from pathlib import Path

    menu = json.loads((Path(__file__).parents[2] / "api/testdata/inquiry-menu.json").read_bytes())

    async def scenario():
        s = Session(tmp_path)
        _, propose = await s.tools("generate", "propose_questions", state=s.goal)
        for indices in ([1, 1], [1, 3], [0], [4], [], [True]):
            bad = json.loads(json.dumps(menu["questions"]))
            bad[1]["groups"][1]["members"] = indices
            with pytest.raises(ToolInputError):
                await propose(hypotheses=menu["hypotheses"], questions=bad)
        await propose(hypotheses=menu["hypotheses"], questions=menu["questions"])
        frozen = s.ref("generate", "decision")
        read, choose = await s.tools("select", "choose_question", state=s.goal, menu=frozen)
        assert (await read())["menu"]["questions"] == menu["questions"]
        for n in (0, 3, True):
            with pytest.raises(ToolInputError):
                await choose(number=n)
        await choose(number=2)
        d = s.doc("select", "decision")
        assert d["state"] == s.goal.model_dump()
        assert d["question"] == menu["questions"][1]["question"]
        assert [p["hypothesis"] for p in d["predictions"]] == menu["hypotheses"]
        assert [p["expected"] for p in d["predictions"]] == ["Yes", "Yes", "No"]
        view, _ = await s.tools(
            "observe",
            "record_observation",
            state=s.goal,
            decision=s.ref("select", "decision"),
            material=s.material,
        )
        assert set(await view()) == {"question", "material"}
        _, wrong = await s.tools("wrong", "choose_question", state=s.material, menu=frozen)
        with pytest.raises(ToolInputError):
            await wrong(number=1)
        _, explore = await s.tools("explore", "propose_questions", state=s.goal)
        await explore(
            hypotheses=[],
            questions=[{"question": "When?", "groups": []}, {"question": "Where?", "groups": []}],
        )
        _, pick = await s.tools(
            "pick", "choose_question", state=s.goal, menu=s.ref("explore", "decision")
        )
        await pick(number=1)
        assert s.doc("pick", "decision")["predictions"] == []

    asyncio.run(scenario())
