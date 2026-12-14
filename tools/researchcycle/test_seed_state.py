"""Fixtures for deterministic generation handoff and consumer recovery."""

import copy
import tempfile
import unittest
from pathlib import Path

from assignment import Assignment, validate, verify_handoff
from collect import assemble
from documents import decode
from experiment import canonical, digest
from seed_state import seed, verify_consumer, verify_free_selection, verify_source
from test_assignment import Transport, consumer_workflow
from test_collect import delivery, plan


class SeedStateTest(unittest.TestCase):
    def setUp(self):
        self.raw = (
            Path(__file__).resolve().parents[2]
            / "tests/e2e/testdata/research-collection/seed.json"
        ).read_bytes()
        doc = decode(self.raw)
        p = plan("generation")
        p["source"]["digest"] = digest(self.raw)
        p.update(
            purpose="seed",
            observations=doc["observations"],
            checks=[q["id"] for q in doc["questions"][:-1]],
            selector=dict(plan()["selector"], output="result", actions=["separate"]),
        )
        self.plan = validate(p)
        verify_source(p, self.raw)
        self.row = {
            "id": "A",
            "parent": "",
            "rule": "At least 100",
            "scope": "orders",
            "assumptions": "net amount",
            "snapshot": digest(self.raw),
            "predictions": {
                "amount_99": {"value": 0},
                "amount_100": {"value": 1},
                "amount_101": {"unknown": "missing rate"},
                "amount_102": {"outside": "exempt order"},
            },
        }

    def build(self, left, right):
        outputs = {
            "right": delivery(canonical(right), "right"),
            "left": delivery(canonical(left), "left"),
        }
        raw, origins = assemble(dict(self.plan, purpose="generation"), outputs)
        return seed(self.plan, raw, origins, self.raw)

    def test_scoped_parents_duplicate_forecasts_and_no_peer_import(self):
        child = dict(self.row, id="B", parent="A")
        order = [self.row, child]
        raw, lineage = self.build(order, order)
        self.assertEqual(self.build(order, order), (raw, lineage))
        self.assertNotIn(b"run-left", raw)
        s = decode(raw)
        self.assertEqual(len(s["observations"]), 1)
        self.assertEqual(s["table"]["versions"][1]["parent"], "P1_1")
        self.assertEqual(s["table"]["versions"][3]["parent"], "P2_1")
        self.assertEqual(
            s["table"]["checks"][1]["predictions"]["P2_1"]["unknown"], "missing rate"
        )
        self.assertEqual(len(lineage), 4)
        self.assertEqual([x["localId"] for x in lineage], ["A", "B", "A", "B"])
        with self.assertRaises(ValueError):
            self.build(order, [child])
        with self.assertRaises(ValueError):
            self.build([self.row, self.row], [])
        self.assertEqual(
            decode(self.build([], [self.row])[0])["candidates"][0]["key"], "P2_1@1"
        )
        self.assertEqual(decode(self.build([], [])[0])["candidates"], [])

    def test_new_subject_uses_its_own_channels_and_typed_answers(self):
        self.raw = (
            Path(__file__).resolve().parents[2]
            / "tests/e2e/testdata/research-collection/library.json"
        ).read_bytes()
        doc = decode(self.raw)
        self.plan["checks"] = [q["id"] for q in doc["questions"][:-1]]
        self.plan["observations"] = doc["observations"]
        self.plan["selector"]["actions"] = ["challenge", "other"]
        self.plan["source"]["digest"] = digest(self.raw)
        validate(self.plan)
        row = dict(
            self.row,
            snapshot=digest(self.raw),
            rule="The west desk handles short loans",
            scope="loans",
            assumptions="open",
            predictions={
                "loan_duration": {"value": 7},
                "collection": {"value": "west"},
                "renewal": {"value": False},
                "display_code": {"value": "0"},
            },
        )
        raw, _ = self.build([row], [])
        result = decode(raw)
        self.assertEqual(result["goal"], doc["goal"])
        self.assertEqual(
            result["table"]["checks"][0]["question"], "Loan length in days?"
        )
        self.assertEqual(result["table"]["checks"][1]["channel"], "fact")
        self.assertEqual(result["observations"][0]["observed"], "0")
        self.assertEqual(len(result["menu"]), 6)
        self.assertEqual(
            [x["action"] for x in result["menu"][:2]], ["challenge", "other"]
        )
        row["predictions"]["renewal"] = {"value": 0}
        with self.assertRaises(ValueError):
            self.build([row], [])

    def test_missing_unknown_or_unbound(self):
        for cell in (
            None,
            {},
            {"kind": "unknown"},
            {"kind": "outside", "value": 0},
            {"value": True},
            {"value": 2},
        ):
            candidate = copy.deepcopy(self.row)
            if cell is None:
                del candidate["predictions"]["amount_101"]
            else:
                candidate["predictions"]["amount_101"] = cell
            with self.assertRaises(ValueError):
                self.build([candidate], [self.row])
        for bad in (dict(self.row, snapshot="a" * 64), dict(self.row, observed=1)):
            with self.assertRaises(ValueError):
                self.build([bad], [])
        with self.assertRaises(ValueError):
            verify_source(self.plan, self.raw + b" ")
        with self.assertRaises(ValueError):
            verify_source(dict(self.plan, checks=["another"]), self.raw)
        with self.assertRaises(ValueError):
            validate(dict(self.plan, tokenBudget=199))
        with self.assertRaises(ValueError):
            validate(dict(self.plan, checks=["q"] * 25))

    def test_state_size_and_version_count(self):
        rows = [dict(self.row, id=f"x{i}") for i in range(9)]
        self.assertEqual(
            len(decode(self.build(rows[:8], rows[:8])[0], 65536)["candidates"]), 16
        )
        with self.assertRaises(ValueError):
            self.build(rows[:8], rows)
        with self.assertRaises(ValueError):
            self.build([dict(x, scope="*" * 257) for x in rows], [])

    def job(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        api = Transport()
        api.source = self.raw
        job = Assignment(
            self.plan,
            temp.name,
            api,
            now=lambda: api.clock,
            sleep=lambda n: setattr(api, "clock", api.clock + n),
        )
        read = job.read_artifact

        def read_original(scope, ref, limit, media="application/json"):
            if ref == self.plan["source"]["ref"]:
                return self.raw
            return read(scope, ref, limit, media)

        job.read_artifact = read_original
        job.log["preflight"] = True
        submit = job.submit

        def submit_with_frozen_outputs(slot, selection):
            submit(slot, selection)
            record = job.log["runs"][slot]
            if slot != "selector":
                api.outputs[record["runId"]] = canonical([self.row])

        job.submit = submit_with_frozen_outputs
        return job, api

    def test_unpriced_is_not_missing_usage(self):
        cost = {
            "coverage": "unavailable",
            "pending": False,
            "calls": "0",
            "unknownReports": "0",
        }
        balance = {
            "maxTotalTokens": 0,
            "held": 0,
            "spent": "0",
            "uncertain": False,
            "overrun": False,
        }
        verify_free_selection({"cost": cost, "balance": balance})
        for b in (
            None,
            {},
            dict(balance, held=1),
            dict(balance, spent="1"),
            dict(balance, uncertain=True),
        ):
            with self.assertRaises(ValueError):
                verify_free_selection({"cost": cost, "balance": b})

    def test_consumer_reconciliation(self):
        job, api = self.job()
        submit = job.submit

        def lost_reply(position, selection):
            if position == "selector" and position not in job.log["runs"]:
                api.lost = True
            submit(position, selection)

        job.submit = lost_reply
        original = api.request

        def answer(method, path, *args):
            if path.endswith("run_selector/llm-cost"):
                return canonical(
                    {
                        "calls": "0",
                        "coverage": "unavailable",
                        "tokenBudget": {
                            "maxTotalTokens": 0,
                            "held": 0,
                            "spent": "0",
                            "uncertain": False,
                            "overrun": False,
                        },
                        "pending": False,
                        "unknownReports": "0",
                    }
                ), {}
            return original(method, path, *args)

        api.request = answer
        result = job.run()
        self.assertEqual(result["state"], "complete", result.get("failureDetail"))
        self.assertEqual(api.posts.count("test-selector"), 2)
        self.assertEqual(len(api.created), 3)
        self.assertEqual(result["usage"]["knownTokens"], 40)
        self.assertTrue(result["usage"]["complete"])
        self.assertEqual(result["runs"]["selector"]["verifiedTokens"], 0)
        self.assertEqual(
            result["runs"]["selector"]["request"]["artifacts"],
            {"source": self.plan["source"]["ref"]},
        )
        self.assertEqual(result["runs"]["selector"]["input"], api.handoff_ref)
        self.assertEqual(result["runs"]["selector"]["original"], api.source_ref)
        self.assertEqual(
            api.requests["test-selector"]["parameters"],
            {"collected": result["collected"]["text"]},
        )
        self.assertEqual(job.run()["state"], "complete")
        self.assertEqual(len(api.posts), 4)

    def test_empty_incomplete_and_unverified_deliveries(self):
        for mode in ("empty", "incomplete", "unverified", "overspend"):
            job, api = self.job()
            submit = job.submit

            def deliver(slot, selection, submit=submit, mode=mode, api=api):
                submit(slot, selection)
                if mode == "empty":
                    api.outputs["run_" + slot] = b"[]"
                elif slot == "right":
                    if mode == "incomplete":
                        api.outputs["run_right"] = canonical(
                            [dict(self.row, predictions={})]
                        )
                    else:
                        m = api.created["test-right"]["attempts"][0]["metrics"]
                        if mode == "unverified":
                            m["reportsComplete"] = False
                        else:
                            m["totalTokens"] = 101

            job.submit = deliver
            result = job.run()
            self.assertEqual(
                result["state"], "empty_pool" if mode == "empty" else "failed"
            )
            self.assertNotIn("selector", result["runs"])
            self.assertEqual(
                result["runs"]["left"]["attempts"][0]["metrics"]["totalTokens"], 20
            )
            self.assertEqual(len(api.created), 2)
            if mode == "unverified":
                self.assertEqual(result["usage"]["knownTokens"], 20)
                self.assertFalse(result["usage"]["complete"])
                self.assertIsNone(result["usage"]["slots"]["right"]["tokens"])
            if mode == "overspend":
                self.assertEqual(result["usage"]["knownTokens"], 121)

    def test_resolved_repeat_uses_the_run_handoff_and_one_project_source(self):
        wf = consumer_workflow("r1_check", "state")
        wf["inputs"] = {
            "source": {"required": True, "mediaTypes": ["application/json"]}
        }
        wf["tokenBudget"] = {"maxTotalTokens": 0}
        stage = wf["stages"]["r1_check"]
        stage["contextArtifacts"]["source"] = {
            "required": True,
            "namespace": "inputs",
            "name": "source",
        }
        stage["actionGate"] = {"choices": {"separate": {"kind": "discriminate"}}}
        stage["operation"] = {"ref": "research-next@1"}
        wf["stages"]["r1_update"] = {"operation": {"ref": "artifact-copy@1"}}
        self.assertIs(verify_handoff(wf, "selector", True), stage)
        verify_consumer(wf, ["separate"], stage)
        with self.assertRaises(ValueError):
            verify_consumer(wf, ["unknown"], stage)
        stage["contextArtifacts"]["state"] = {
            "required": True,
            "namespace": "inputs",
            "name": "state",
        }
        with self.assertRaises(ValueError):
            verify_consumer(wf, ["separate"], stage)

    def test_seed_rechecks_run_original_and_private_state_bytes(self):
        for which in ("original", "state"):
            with self.subTest(which=which):
                job, api = self.job()
                original = api.request

                def mismatched(
                    method, path, *args, original=original, which=which, api=api
                ):
                    if path == "/v1/runs/run_selector":
                        if which == "original":
                            api.source += b" "
                        else:
                            api.handoffs["run_selector"] += b" "
                    return original(method, path, *args)

                api.request = mismatched
                result = job.run()
                self.assertEqual(result["state"], "failed")
                self.assertEqual(
                    result["failureDetail"],
                    "Run snapshot mismatch"
                    if which == "original"
                    else "changed Run handoff",
                )
                self.assertNotIn("output", result["runs"]["selector"])
