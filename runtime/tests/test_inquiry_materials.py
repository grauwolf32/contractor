"""One Project selection, distinct sources with overlapping passages."""

import asyncio
import copy
import hashlib

import jcs
import pytest
from fakes.worker_state import WorkerState
from test_inquiry import Session
from test_text_artifacts_toolset import runtime_settings

from contractor_runtime.core.input_errors import ToolInputError
from contractor_runtime.toolsets.text_artifacts.inquiry_materials import Documents
from contractor_runtime.toolsets.text_artifacts.tools import InquiryMaterialsToolsetFactory
from contractor_runtime.workspace import AllocationWorkspace


def digest(b):
    return hashlib.sha256(b).hexdigest()


class Collection(Session):
    def __init__(self, path, raw=(b"echo echo", b"echo echo")):
        super().__init__(path)
        self.origins = []
        self.members = []
        for i, b in enumerate(raw):
            o = dict(
                scope_kind="project",
                scope_id="p",
                ref=dict(namespace="notes", name=f"note{i:02}", revision="saved"),
                size_bytes=len(b),
                media_type="text/plain",
                digest="sha256:" + digest(b),
            )
            handle = "material-" + digest(jcs.canonicalize(o))
            ref = self.client.seed("material-inputs", handle, "text/plain", b)
            self.members.append(dict(o, scope_kind="run", scope_id="run-1", ref=ref.model_dump()))
            self.origins.append(o)
        self.bind()

    def bind(self):
        def doc(rows):
            return jcs.canonicalize({"schema": "contractor.material-set.v1", "materials": rows})

        self.client.seed(
            "material-inputs",
            "selection-" + digest(b"materials"),
            "application/json",
            doc(self.origins),
        )
        self.view = self.client.seed(
            "inputs", "materials", "application/json", doc(self.members[::-1])
        )

    async def role(self, ns, writer, **refs):
        resources = WorkerState().resources
        factory = InquiryMaterialsToolsetFactory(lambda *_: self.client)
        assert not factory.exported_tools.intersection(
            {"read_input", "read_artifact", "read_file", "list_project_findings"}
        )
        tools = await factory.create_selected(
            selected=["read_inquiry", writer],
            allocation_id="allocation",
            run_id="run-1",
            namespace=ns,
            runtime_settings=runtime_settings(),
            workspace=AllocationWorkspace(root=self.path, path=self.path),
            resources=resources,
        )
        resources.invocation_artifacts = dict(refs, materials=self.view)
        resources.selected_versions.assign(list(resources.invocation_artifacts.values()))
        return tools["read_inquiry"], tools[writer]

    async def begin(self):
        read, ask = await self.role("r1_ask", "ask_question", state=self.goal)
        assert set(await read()) == {"goal", "history"}
        with pytest.raises(ToolInputError):
            await read(handle="D1")
        await ask(
            question="What was repeated?",
            predictions=[{"hypothesis": "private", "expected": "test"}],
        )
        self.decision = self.ref("r1_ask", "decision")
        return await self.role(
            "r1_observe", "record_observation", state=self.goal, decision=self.decision
        )

    async def assessment(self):
        return await self.role(
            "r1_assess",
            "assess_evidence",
            state=self.goal,
            decision=self.decision,
            observation=self.ref("r1_observe", "observation"),
        )

    def change(self, ns, key, edit):
        data = self.doc(ns, key)
        edit(data)
        return self.client.seed(ns, key, "application/json", jcs.canonicalize(data))


def test_select_exact_passage_recheck_retained_turn_and_reconcile_loss(tmp_path):
    async def run():
        s = Collection(tmp_path)
        read, record = await s.begin()
        v = await read()
        assert set(v) == {"question", "documents"}
        assert "private" not in str(v) and "echo" not in str(v)
        assert [x["origin"]["name"] for x in v["documents"]] == ["note00", "note01"]
        assert (await read(handle="D1"))["text"] == "echo echo"
        for h in ["note00", "D3", s.members[1]["digest"], s.members[0]["ref"]["name"]]:
            with pytest.raises(ToolInputError):
                await read(handle=h)
        for h, quote, start in [
            ("D1", "echo", None),
            ("D1", "echo", 2),
            ("D2", "other", 1),
            (None, "echo", 0),
            ("D1", None, None),
            (None, None, 5),
            ("D2", "echo", False),
            ("D3", "echo", 0),
        ]:
            with pytest.raises(ToolInputError):
                await record(interpretation="x", handle=h, quote=quote, start=start)
        await record(interpretation="again", handle="D2", quote="echo", start=5)
        read, assess = await s.assessment()
        with pytest.raises(ToolInputError):
            await read(handle="D2")
        view = await read()
        assert "documents" not in view and view["history"][0]["passage"]["handle"] == "D2"
        for cites in [[0], [1, 1], [2]]:
            with pytest.raises(ToolInputError):
                await assess(reason="x", leader="H1", gap="why", citations=cites)
        await assess(reason="private assessment", leader="H1", gap="why", citations=[1])
        pin = s.ref("r1_assess", "state")
        original = copy.deepcopy(s.doc("r1_assess", "state"))
        read, finish = await s.role("r2_early", "finish_inquiry", history=pin)
        assert "private assessment" not in str(await read())
        assert (await read(handle="D2", start=5))["text"] == "echo"
        for citations in [[1, 1], [2], []]:
            with pytest.raises(ToolInputError):
                await finish(reason="why", citations=citations, winner="H1")
        import grpc

        from contractor_runtime.artifacts import ArtifactAPIError, ArtifactTransportError

        writer = s.client.write_artifact
        attempts = []

        async def lose(target, **kw):
            attempts.append((target, kw))
            if len(attempts) > 1:
                raise ArtifactAPIError(grpc.StatusCode.ABORTED, "artifact_conflict", False)
            await writer(target, **kw)
            raise ArtifactTransportError("lost reply")

        s.client.write_artifact = lose
        await finish(reason="confirmed", citations=[1], winner="H1")
        assert len(attempts) == 2 and attempts[0] == attempts[1]
        assert len([r for r in s.client.history if r[:2] == ("r2_early", "review")]) == 1
        e = s.doc("r2_early", "review")["evidence"][0]
        assert e["passage"] == dict(
            handle="D2", member=s.members[1]["ref"], origin=s.origins[1]["ref"], start=5, end=9
        )
        assert e["source"] == s.view.model_dump() and e["decision"] == s.decision.model_dump()
        for edit in [
            lambda t: t["observation"]["passage"].update(start=0, end=4),
            lambda t: t["observation"]["passage"].update(start=6),
            lambda t: t["observation"]["passage"].update(
                handle="D1", member=s.members[0]["ref"], origin=s.origins[0]["ref"]
            ),
            lambda t: t["observation"]["source"].update(revision="other"),
            lambda t: t["observation"].pop("passage"),
            lambda t: t["observation"]["decision"].update(namespace="other"),
            lambda t: t["plan"]["predictions"][0].update(hypothesis="changed"),
            lambda t: t["assessment"].update(citations=[1, 1]),
            lambda t: t["record"].update(namespace="r2_observe"),
        ]:
            changed = copy.deepcopy(original)
            edit(changed["turns"][0])
            ref = s.client.seed("r1_assess", "state", "application/json", jcs.canonicalize(changed))
            read, _ = await s.role("r2_early", "finish_inquiry", history=ref)
            with pytest.raises(ToolInputError):
                await read()
        s.bind()
        read, _ = await s.role("r2_early", "finish_inquiry", history=pin)
        with pytest.raises(ToolInputError):
            await read()

    asyncio.run(run())


def test_gap_and_invalid_pending_observation(tmp_path):
    async def run():
        s = Collection(tmp_path)
        _, record = await s.begin()
        await record(interpretation="missing")
        read, assess = await s.assessment()
        assert (await read())["history"][0]["passage"] is None
        await assess(reason="insufficient", gap="check", citations=[])
        _, finish = await s.role("r2_early", "finish_inquiry", history=s.ref("r1_assess", "state"))
        with pytest.raises(ToolInputError):
            await finish(reason="missing", winner="H1", citations=[1])
        await finish(reason="missing", citations=[])
        assert s.doc("r2_early", "review")["decision"] == "insufficient"
        s.change("r1_observe", "observation", lambda d: d.update(quote="echo"))
        read, _ = await s.assessment()
        with pytest.raises(ToolInputError):
            await read()

    asyncio.run(run())


@pytest.mark.parametrize(
    "problem", ["size", "count", "utf8", "handle", "duplicate", "digest", "media", "run", "origin"]
)
def test_invalid_sources_fail_without_a_write(tmp_path, problem):
    async def run():
        data = {"size": [b"a" * 32768, b"b"], "count": [b"a"] * 32, "utf8": [b"\x80"]}.get(
            problem, [b"same", b"same"]
        )
        s = Collection(tmp_path, data)
        if problem == "handle":
            s.members[0]["ref"]["name"] = "material-" + "f" * 64
        if problem == "duplicate":
            s.members[0] = s.members[1]
        if problem == "digest":
            s.members[0]["digest"] = "sha256:" + "a" * 64
        if problem == "media":
            s.origins[0]["media_type"] = "image/png"
        if problem == "run":
            s.members[0]["scope_id"] = "another"
        if problem == "origin":
            s.origins[0]["ref"]["revision"] = "new"
        s.bind()
        read, _ = await s.role("r1_ask", "ask_question", state=s.goal)
        if problem == "utf8":
            read, _ = await s.begin()
            with pytest.raises(ToolInputError):
                await read(handle="D1")
        else:
            before = s.client.read_calls
            with pytest.raises(ToolInputError):
                await read()
            assert s.client.read_calls - before <= 3
        assert ("r1_observe", "observation") not in s.client.bindings

    asyncio.run(run())


def test_windows_use_exact_utf8_boundaries_at_both_budgets(tmp_path):
    async def run():
        raw = b"a" * 4095 + "я".encode() + b"c" * (32768 - 4097 - 30)
        s = Collection(tmp_path, [raw] + [b"x"] * 30)
        docs = Documents(s.client, "run-1")
        await docs.bind(s.view)
        assert len(docs.summary()) == 31
        window = await docs.window("D1", 0)
        assert window["end"] == 4095 and window["more"]
        assert (await docs.window("D1", window["end"]))["text"].startswith("я")
        for pos in [-1, 4096, len(raw) + 1, True]:
            with pytest.raises(ToolInputError):
                await docs.window("D1", pos)
        with pytest.raises(ToolInputError):
            await docs.locate("D1", "я", 4096)
        assert (await docs.locate("D1", "я", None)).end == 4097

    asyncio.run(run())
