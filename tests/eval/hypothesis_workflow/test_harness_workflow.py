import json
import unittest

import harness_live as live
import harness_recipe as r


class WorkflowFollowupTests(unittest.TestCase):
    def test_native_inputs_source_free_boundary_and_denominator(self):
        self.assertEqual(r.verify_documents()["sourceInterfaceOperations"], 4)
        self.assertNotIn(b"def dispatch", r.bundle("asset-registry"))
        self.assertEqual(r.EXPECTED, len(r.CASES) * len(r.VARIANTS) * 4)
        self.assertEqual(r.CONCURRENCY, 8)

    def test_ordinary_workflow_keeps_capabilities_and_uses_immutable_new_refs(self):
        baseline = json.loads(
            (r.REPO / "configs/workflows/audit_hypothesis_generation.yaml").read_text()
        )["spec"]
        candidate = json.loads(
            (
                r.REPO / "configs/workflows/audit_hypothesis_generation_v2.yaml"
            ).read_text()
        )["spec"]
        self.assertEqual(candidate.pop("stageTimeoutSeconds"), 3600)
        for spec in [baseline, candidate]:
            spec["stages"]["generate"].pop("instructions")
            spec["stages"]["generate"]["agents"]["generator"].pop("template")
        self.assertEqual(baseline, candidate)
        self.assertIn("results", candidate["inputs"])
        self.assertTrue(candidate["inputs"]["materials"]["materialSet"])

    def test_pilot_only_changes_instructions_template_with_equal_bounds(self):
        roots = []
        for arm in r.VARIANTS:
            root = r.REPO / "configs/evals/hypothesis-workflow"
            wf = json.loads(
                (
                    root / "workflows" / ("eval_hypothesis_workflow_" + arm + ".yaml")
                ).read_text()
            )["spec"]
            self.assertEqual(wf["stageTimeoutSeconds"], 3600)
            self.assertEqual(
                wf["executionConfig"]["workers"]["modelPolicy"],
                "eval-hypothesis-materials@1",
            )
            wf["stages"]["generate"].pop("instructions")
            wf["stages"]["generate"]["agents"]["generator"].pop("template")
            roots.append(wf)
        self.assertEqual(*roots)

    def test_actual_skill_pin_callback_uses_new_candidate(self):
        snapshot = {"name": "stride-grounded-v2", "sourceDigest": "exact"}
        manifest = {"skills": {"stride-grounded-v2": {"snapshot": snapshot}}}
        live.verify_skill_pin({"skillPins": [snapshot]}, manifest, "candidate")
        with self.assertRaises(ValueError):
            live.verify_skill_pin({"skillPins": []}, manifest, "candidate")


if __name__ == "__main__":
    unittest.main()
