import json
import unittest

import trace_recipe as r
import yaml


class ControlledProtocolTests(unittest.TestCase):
    def test_same_tools_model_policy_budgets_and_output_owners(self):
        root = r.REPO / "configs/evals/trace-annotations"
        templates = []
        workflows = []
        for version in ["1", "3"]:
            a = json.loads(
                (
                    root / "agent-templates" / ("eval_trace_analyst_v" + version + ".yaml")
                ).read_text()
            )
            spec = a["spec"]
            spec.pop("instructions")
            spec.pop("skills")
            templates.append(spec)
            workflow = json.loads(
                (root / "workflows" / ("eval_trace_annotations_v" + version + ".yaml")).read_text()
            )["spec"]
            self.assertEqual(workflow["stageTimeoutSeconds"], 3600)
            self.assertEqual(
                set(workflow["outputs"]), {"taint_report", "workspace_state", "workspace_diff"}
            )
            trace = workflow["stages"]["trace"]
            self.assertEqual(trace["on"]["failed"], {"fail": {}})
            self.assertNotIn("summarized", trace["on"])
            self.assertNotIn("true", trace)
            trace["agents"]["analyst"].pop("template")
            workflows.append(workflow)
        self.assertEqual(templates[0], templates[1])
        self.assertEqual(workflows[0], workflows[1])

    def test_baseline_instruction_and_skill_remain_stock(self):
        root = r.REPO
        stock = yaml.safe_load(
            (root / "configs/agent-templates/workspace_taint_analyst.yaml").read_text()
        )
        stock["spec"].pop("summarizer")
        baseline = json.loads(
            (
                root / "configs/evals/trace-annotations/agent-templates/eval_trace_analyst_v1.yaml"
            ).read_text()
        )
        self.assertEqual(stock["spec"], baseline["spec"])
        self.assertEqual(r.EXPECTED, len(r.CASES) * 2 * r.REPETITIONS)
        self.assertEqual(r.CONCURRENCY, 8)

    def test_native_tasks_inherit_target_context_and_reject_nested_placeholders(self):
        intended = {"target": "GET:/example", "context": "neutral selector", "objective": "trace"}
        cases = {
            "c": {
                "task": {
                    "objective": "trace",
                    "parameters": {"target": intended["target"], "context": intended["context"]},
                }
            }
        }
        frozen = {"c": {"parameters": intended}}
        variants = [{"parameters": r.native_parameters()}]
        r.validate_native_tasks(variants, cases, frozen)
        for wrong in [
            {"target": "$task.parameters.target"},
            {"context": "$task.parameters.context"},
        ]:
            with self.subTest(wrong=wrong), self.assertRaisesRegex(ValueError, "inherit"):
                r.validate_native_tasks(
                    [{"parameters": {**r.native_parameters(), **wrong}}], cases, frozen
                )
        cases["c"]["task"]["parameters"]["target"] = "GET:/wrong"
        with self.assertRaisesRegex(ValueError, "intention"):
            r.validate_native_tasks(variants, cases, frozen)

    def test_report_tool_candidate_changes_only_authoring_surface(self):
        root = r.REPO / "configs/evals/trace-annotations"
        prior = json.loads((root / "agent-templates/eval_trace_analyst_v3.yaml").read_text())[
            "spec"
        ]
        report = json.loads((root / "agent-templates/eval_trace_analyst_v4.yaml").read_text())[
            "spec"
        ]
        prior.pop("instructions")
        report.pop("instructions")
        for selection in prior["toolsets"]:
            if selection["ref"] == "text-artifacts@1":
                selection["tools"] = ["write_report"]
        self.assertEqual(prior, report)
        text = (root / "instructions/eval-trace-report-v4.md").read_text()
        self.assertIn("write_report(text)", text)
        self.assertNotIn("write_text_artifact", text)
        self.assertNotIn("{", text)

    def test_candidate_instruction_does_not_require_adk_state_substitution(self):
        text = (
            r.REPO / "configs/evals/trace-annotations/instructions/eval-trace-evidence-v3.md"
        ).read_text()
        self.assertNotIn("{", text)
        self.assertNotIn("}", text)
        self.assertNotIn("vulnyapi", text)
        self.assertNotIn("vaultpay", text)


if __name__ == "__main__":
    unittest.main()
