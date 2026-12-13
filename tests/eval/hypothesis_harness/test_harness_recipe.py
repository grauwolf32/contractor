import copy
import json
import unittest

import harness_live as live
import harness_recipe as r


class PilotProtocolTests(unittest.TestCase):
    def test_control_and_candidate_share_task_material_budget_and_owner(self):
        root = r.REPO / "configs/evals/hypothesis-harness"
        programs = []
        workflows = []
        for variant in r.VARIANTS:
            profile = json.loads(
                (
                    root
                    / "audit-profiles"
                    / ("eval_hypothesis_harness_" + variant + ".yaml")
                ).read_text()
            )
            program = profile["spec"]
            self.assertEqual(program["initial_work"][0]["objective"], r.OBJECTIVE)
            self.assertEqual(program["limits"]["max_hypotheses"], 4)
            program["workflows"]["generate"].pop("ref")
            programs.append(program)
            wf = json.loads(
                (
                    root
                    / "workflows"
                    / ("eval_hypothesis_harness_" + variant + ".yaml")
                ).read_text()
            )["spec"]
            self.assertEqual(wf["stageTimeoutSeconds"], 3600)
            stage = wf["stages"]["generate"]
            stage.pop("instructions")
            stage["agents"]["generator"].pop("template")
            workflows.append(wf)
        self.assertEqual(programs[0], programs[1])
        self.assertEqual(workflows[0], workflows[1])

    def test_candidate_changes_only_instruction_and_skill_in_template(self):
        baseline = json.loads(
            (
                r.REPO
                / "configs/evals/hypothesis-materials/agent-templates/eval_hypothesis_generator_v2.yaml"
            ).read_text()
        )["spec"]
        candidate = json.loads(
            (
                r.REPO
                / "configs/evals/hypothesis-harness/agent-templates/eval_hypothesis_generator_v3.yaml"
            ).read_text()
        )["spec"]
        self.assertEqual(
            candidate.pop("skills"),
            [{"namespace": "skills", "name": "stride-grounded"}],
        )
        baseline.pop("skills")
        baseline.pop("instructions")
        candidate.pop("instructions")
        self.assertEqual(baseline, candidate)

    def test_actual_operation_inventory_and_source_free_bundle(self):
        checked = r.verify_documents()
        self.assertEqual(checked["sourceInterfaceOperations"], 6)
        self.assertEqual(len(checked["sourceFreeMembers"]), 2)
        self.assertNotIn(b"def dispatch", r.bundle("document-hub"))
        self.assertNotIn(b"team_notes.py", r.bundle("document-hub"))
        self.assertIn(b"def dispatch", r.bundle("team-notes"))
        self.assertEqual(r.EXPECTED, len(r.CASES) * len(r.VARIANTS) * 4)
        self.assertEqual(r.CONCURRENCY, 8)

    def test_per_item_review_pins_and_publication_are_independent(self):
        proposal = {
            "name": "one",
            "statement": "A bounded actor is denied",
            "scope": {},
            "grounds": "Selected control",
        }
        label = {
            "proposalSha256": r.digest(r.encoded(proposal)),
            "grounded": True,
            "testable": True,
            "useful": True,
            "unsupportedProof": False,
            "duplicateOf": None,
            "knownRisks": [],
            "reason": "The selected path has the stated guard",
        }
        passed = r.review_summary([proposal], [label], structural=True)
        self.assertEqual((passed["status"], passed["usefulUnique"]), ("pass", 1))
        failed = r.review_summary([proposal], [label], structural=False)
        self.assertEqual(
            (failed["status"], failed["usefulUnique"], failed["reviewedUseful"]),
            ("fail", 0, 1),
        )
        self.assertNotIn("knownRiskDenominator", passed)
        for field, value in [
            ("proposalSha256", "sha256:" + "0" * 64),
            ("knownRisks", ["owner-approval"]),
        ]:
            changed = label | {field: value}
            with self.assertRaises(ValueError):
                r.review_summary([proposal], [changed], structural=True)
        with self.assertRaises(ValueError):
            r.review_summary([proposal], [], structural=True)

    def test_empty_and_unsupported_sets_do_not_pass(self):
        self.assertEqual(r.review_summary([], [], structural=True)["status"], "fail")
        proposal = {
            "name": "one",
            "statement": "A bounded actor is denied",
            "scope": {},
            "grounds": "Selected control",
        }
        label = {
            "proposalSha256": r.digest(r.encoded(proposal)),
            "grounded": True,
            "testable": True,
            "useful": True,
            "unsupportedProof": True,
            "duplicateOf": None,
            "knownRisks": [],
            "reason": "Claim goes beyond the selected control",
        }
        self.assertEqual(
            r.review_summary([proposal], [label], structural=True)["status"], "fail"
        )

    def test_skill_pin_checks_actual_audit_snapshot(self):
        pin = {
            "name": "stride-grounded",
            "source": {
                "namespace": "skills",
                "name": "stride-grounded",
                "revision": "r1",
            },
            "sourceDigest": "sha256:" + "1" * 64,
            "sourceSize": 123,
        }
        manifest = {"skills": {"stride-grounded": {"snapshot": pin}}}
        live.verify_skill_pin({"skillPins": [pin]}, manifest, "candidate")
        changed = copy.deepcopy(pin)
        changed["source"]["revision"] = "r2"
        with self.assertRaises(ValueError):
            live.verify_skill_pin({"skillPins": [changed]}, manifest, "candidate")

    def test_current_selection_drift_is_read_only(self):
        manifest = {
            "modelSelection": {"revision": 1},
            "skills": {
                "stride": {
                    "ref": {"namespace": "skills", "name": "stride", "revision": "r1"}
                }
            },
        }

        class Client:
            def __init__(self):
                self.reads = []
                self.artifact = manifest["skills"]["stride"]["ref"]

            def request(self, method, path):
                if method != "GET":
                    raise AssertionError("pin verification must have no effects")
                self.reads.append(path)
                return (
                    manifest["modelSelection"]
                    if path.endswith("models")
                    else {"artifact": self.artifact}
                )

        client = Client()
        live.verify_current_selections(client, manifest)
        client.artifact = client.artifact | {"revision": "r2"}
        with self.assertRaises(ValueError):
            live.verify_current_selections(client, manifest)
        self.assertEqual(len(client.reads), 4)

    def test_exact_bundle_hashes_are_distinct_and_bounded(self):
        self.assertNotEqual(
            r.digest(r.bundle("team-notes")), r.digest(r.bundle("document-hub"))
        )
        for case_id in r.CASES:
            self.assertLessEqual(len(r.bundle(case_id)), 65536)
        self.assertTrue(all(pin["bytes"] > 0 for pin in r.source_pins().values()))
        self.assertEqual(r.implementation_digest(), r.implementation_digest())
        for filename in ["team_notes.openapi.json", "document_hub.openapi.json"]:
            document = json.loads((r.ROOT / "visible" / filename).read_text())
            self.assertEqual(document["openapi"], "3.1.0")


if __name__ == "__main__":
    unittest.main()
