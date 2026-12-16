"""Model configuration tests use synthetic sources, never the shipped configs tree."""

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

from generate_model_config import (
    MAX_BYTES,
    OVERRIDES,
    ROLES,
    SELECTION_ROLES,
    ConfigError,
    generate,
    render,
)


class ModelConfigurationTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.large = {
            "model": "openrouter/example/large",
            "apiBase": "https://example.com/v1",
            "apiKeyEnv": "EXAMPLE_API_KEY",
            "contextWindowTokens": 1000000,
            "maxOutputTokens": 128000,
        }
        self.small = dict(
            self.large,
            model="other/example-small",
            apiBase="https://other.example.com/v1",
            apiKeyEnv="OTHER_API_KEY",
            contextWindowTokens=118000,
            maxOutputTokens=64000,
        )
        self.budgets = {
            "planner": {
                "policyVersion": "2",
                "gatewayAlias": "planner-model",
                "maxOutputTokens": 16384,
                "maxModelCalls": 200,
                "maxWorkerCalls": 200,
                "maxTotalTokens": 2500000,
                "temperature": 0.6,
            },
            "worker": {
                "policyVersion": "2",
                "gatewayAlias": "worker-model",
                "maxOutputTokens": 32768,
                "maxModelCalls": 200,
                "maxToolCalls": 200,
                "maxTotalTokens": 25000000,
                "temperature": 0.6,
            },
            "summarizer": {
                "policyVersion": "1",
                "gatewayAlias": "summarizer-model",
                "maxOutputTokens": 8192,
                "maxModelCalls": 1,
                "temperature": 0.6,
            },
            "audit_completion_worker": {
                "policyVersion": "1",
                "gatewayAlias": "audit-completion-model",
                "maxOutputTokens": 4096,
                "maxModelCalls": 16,
                "maxToolCalls": 32,
                "maxTotalTokens": 25000000,
                "temperature": 0.6,
            },
            "compactor": {
                "policyVersion": "1",
                "gatewayAlias": "compactor-model",
                "maxOutputTokens": 8192,
                "maxModelCalls": 1,
                "maxTotalTokens": 1500000,
                "temperature": 0.6,
            },
        }
        self.write("deploy/models/catalog/large.yaml", self.large)
        self.write("deploy/models/catalog/small.yaml", self.small)
        self.write("deploy/models/roles.yaml", self.budgets)
        self.select()
        self.standards(self.root)

    def standards(self, root):
        for role, budget in self.budgets.items():
            body = {k: v for k, v in budget.items() if k not in {"policyVersion", "gatewayAlias"}}
            path = root / f"configs/model-policies/{role}.yaml"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(yaml.safe_dump({
                "apiVersion": "contractor/v1alpha1",
                "kind": "ModelPolicy",
                "metadata": {"name": role, "version": budget["policyVersion"]},
                "spec": dict(body, model="immutable", contextWindowTokens=1000000),
            }))

    def policy(self, output, role, profile="large"):
        catalog = json.loads(output["configs/model-selection.json"])
        route = next(route for route in catalog["inferenceRoutes"].values()
                     if route["profile"] == profile and route["role"] == role)
        name = route["policy"].split("@")[0]
        return yaml.safe_load(output[f"configs/model-policies/models/{name}.yaml"])

    def write(self, name, value):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(value, sort_keys=False))
        return path

    def select(self, default="large", **roles):
        self.write("deploy/models/selection.yaml", {"defaultModel": default, "roles": roles})

    def test_shared_model_profile_ids(self):
        cases = json.loads((Path(__file__).resolve().parents[1] / "api/testdata/model-profile-id-cases.json").read_text())
        self.assertCountEqual(OVERRIDES, cases.pop("selectionRoles"))
        for group, values in cases.items():
            for value in values:
                with self.subTest(value=value):
                    with tempfile.TemporaryDirectory() as directory:
                        root = Path(directory)
                        source = root / "deploy/models/catalog"
                        source.mkdir(parents=True)
                        (source / f"{value}.yaml").parent.mkdir(parents=True, exist_ok=True)
                        (source / f"{value}.yaml").write_text(yaml.safe_dump(self.large))
                        for name, content in [("selection.yaml", {"defaultModel": value, "roles": {}}), ("roles.yaml", self.budgets)]:
                            (root / "deploy/models" / name).write_text(yaml.safe_dump(content))
                        self.standards(root)
                        if group == "valid":
                            render(root)
                        else:
                            with self.assertRaises(ConfigError):
                                render(root)

    def test_default_routes_context_and_role_budgets_are_compiled_together(self):
        output = render(self.root)
        self.assertEqual(len(output), 12)
        routes = yaml.safe_load(output["deploy/litellm/litellm_config.yaml"])["model_list"]
        for role in ROLES:
            policy = self.policy(output, role)
            route = next(
                route for route in routes if route["model_name"] == policy["spec"]["model"]
            )
            budget = self.budgets[role]
            self.assertEqual(policy["metadata"]["version"], budget["policyVersion"])
            self.assertEqual(policy["spec"]["contextWindowTokens"], 1000000)
            self.assertEqual(policy["spec"]["model"], route["model_name"])
            self.assertEqual(route["litellm_params"]["model"], self.large["model"])
            self.assertEqual(route["litellm_params"]["api_key"], "os.environ/EXAMPLE_API_KEY")
            self.assertEqual(
                {
                    k: v
                    for k, v in policy["spec"].items()
                    if k not in {"model", "contextWindowTokens"}
                },
                {k: v for k, v in budget.items() if k not in {"policyVersion", "gatewayAlias"}},
            )

    def test_selection_only_changes_the_seed(self):
        generate(self.root)
        original = render(self.root)
        catalog = "configs/model-selection.json"
        standards = {p: p.read_bytes() for p in (self.root / "configs/model-policies").glob("*.yaml")}
        for role in (*OVERRIDES, None):
            with self.subTest(role=role):
                if role:
                    self.select(**{role: "small"})
                else:
                    self.select("small")
                self.assertEqual(generate(self.root), [catalog])
                current = render(self.root)
                self.assertEqual({k for k in current if original[k] != current[k]}, {catalog})
                before, after = json.loads(original[catalog]), json.loads(current[catalog])
                self.assertNotEqual(before.pop("initialSelection"), after.pop("initialSelection"))
                self.assertEqual(before, after)
                self.assertEqual({p: p.read_bytes() for p in standards}, standards)

    def test_standard_budget_and_version_must_match(self):
        for change in ({"maxModelCalls": 99}, {"policyVersion": "3"}):
            budgets = copy.deepcopy(self.budgets)
            budgets["worker"].update(change)
            self.write("deploy/models/roles.yaml", budgets)
            with self.assertRaisesRegex(ConfigError, "standard policy"):
                generate(self.root)

    def test_inference_routes(self):
        contract = json.loads((Path(__file__).resolve().parents[1] / "api/testdata/model-capacity.json").read_text())
        output = render(self.root)
        routes = json.loads(output["configs/model-selection.json"])["inferenceRoutes"]
        self.assertEqual(len(routes), 2 * len(contract["roles"]))
        self.assertEqual(set(routes), {r["model_name"] for r in yaml.safe_load(output["deploy/litellm/litellm_config.yaml"])["model_list"]})
        for alias, route in routes.items():
            self.assertIn(route["role"], contract["roles"])
            self.assertEqual(self.policy(output, route["role"], route["profile"])["spec"]["model"], alias)

    def test_generate_and_check_detect_drift_and_restore_it_without_touching_templates(self):
        template = self.write("configs/agent-templates/example.yaml", {"contextWindowRatio": 0.8})
        unchanged = template.read_bytes()
        self.assertEqual(len(generate(self.root)), 12)
        self.assertEqual(generate(self.root, check=True), [])
        target = next((self.root / "configs/model-policies/models").glob("worker_*.yaml"))
        target.write_text("drift\n")
        self.assertEqual(generate(self.root, check=True), [str(target.relative_to(self.root))])
        self.assertEqual(target.read_text(), "drift\n")
        self.assertEqual(generate(self.root), [str(target.relative_to(self.root))])
        self.assertEqual(template.read_bytes(), unchanged)

    def test_invalid_selection_or_budget_leaves_all_existing_outputs_untouched(self):
        generate(self.root)
        baseline = render(self.root)
        invalid = [
            ("deploy/models/selection.yaml", {"defaultModel": "missing", "roles": {}}),
            (
                "deploy/models/selection.yaml",
                {"defaultModel": "large", "roles": {"unknown": "small"}},
            ),
            ("deploy/models/selection.yaml", {"defaultModel": "large", "roles": {"worker": []}}),
        ]
        for field, value in (
            ("maxOutputTokens", 2000000),
            ("maxModelCalls", True),
            ("maxTotalTokens", 100000001),
            ("temperature", float("nan")),
            ("contextWindowTokens", 999),
        ):
            budgets = copy.deepcopy(self.budgets)
            budgets["worker"][field] = value
            invalid.append(("deploy/models/roles.yaml", budgets))
        for name, value in invalid:
            with self.subTest(name=name, value=value):
                self.write(name, value)
                with self.assertRaises(ConfigError):
                    generate(self.root)
                for output, expected in baseline.items():
                    self.assertEqual((self.root / output).read_bytes(), expected)
                self.write("deploy/models/roles.yaml", self.budgets)
                self.select()

    def test_model_output_capacity_and_summary_contract_are_validated(self):
        self.write("deploy/models/catalog/large.yaml", dict(self.large, maxOutputTokens=16000))
        with self.assertRaisesRegex(ConfigError, "output capacity"):
            render(self.root)
        self.write("deploy/models/catalog/large.yaml", self.large)
        for change in ({"maxModelCalls": 2}, {"maxToolCalls": 1}, {"maxWorkerCalls": 1}):
            with self.subTest(change=change):
                budgets = copy.deepcopy(self.budgets)
                budgets["summarizer"].update(change)
                self.write("deploy/models/roles.yaml", budgets)
                with self.assertRaises(ConfigError):
                    render(self.root)

    def test_compactor_is_one_call_tool_free_finite_and_not_selectable(self):
        output = render(self.root)
        compactor = self.policy(output, "compactor")["spec"]
        self.assertEqual(compactor["maxModelCalls"], 1)
        self.assertEqual(compactor["maxTotalTokens"], 1500000)
        self.assertNotIn("maxToolCalls", compactor)
        catalog = json.loads(output["configs/model-selection.json"])
        for model in catalog["models"]:
            self.assertNotIn("compactor", model["policies"])
        for change in (
            {"maxModelCalls": 2},
            {"maxToolCalls": 1},
            {"maxWorkerCalls": 1},
            {"maxTotalTokens": None},
        ):
            with self.subTest(change=change):
                budgets = copy.deepcopy(self.budgets)
                budgets["compactor"].update(change)
                if change.get("maxTotalTokens", 0) is None:
                    del budgets["compactor"]["maxTotalTokens"]
                self.write("deploy/models/roles.yaml", budgets)
                with self.assertRaises(ConfigError):
                    render(self.root)
        self.write("deploy/models/roles.yaml", self.budgets)
        self.select(compactor="small")
        with self.assertRaisesRegex(ConfigError, "selection contains unsupported roles"):
            render(self.root)

    def test_small_output_model_is_available_for_summary_without_reducing_worker_budgets(self):
        self.write("deploy/models/catalog/small.yaml", dict(self.small, maxOutputTokens=10000))
        self.select(summarizer="small")
        output = render(self.root)
        catalog = json.loads(output["configs/model-selection.json"])
        model = next(model for model in catalog["models"] if model["id"] == "small")
        self.assertEqual(set(model["policies"]), {"summarizer", "audit_completion_worker"})
        worker = self.policy(output, "worker")["spec"]
        summary = self.policy(output, "summarizer", "small")["spec"]
        self.assertEqual(worker["maxOutputTokens"], 32768)
        self.assertEqual(worker["contextWindowTokens"], 1000000)
        self.assertEqual(summary["maxOutputTokens"], 8192)
        self.assertEqual(summary["contextWindowTokens"], 118000)
        for role in ("worker", "assistant"):
            with self.subTest(role=role):
                self.select(**{role: "small"})
                with self.assertRaisesRegex(ConfigError, "output capacity"):
                    render(self.root)

    def test_profiles_reject_literal_credentials_duplicate_keys_and_yaml_indirection(self):
        path = self.root / "deploy/models/catalog/large.yaml"
        for suffix in (
            "apiKey: sk-test-secret\n",
            "model: duplicate\n",
            "unexpected: &anchor {}\n",
            "unexpected: [*missing]\n",
        ):
            with self.subTest(suffix=suffix):
                self.write("deploy/models/catalog/large.yaml", self.large)
                path.write_text(path.read_text() + suffix)
                with self.assertRaises(ConfigError):
                    render(self.root)
        for base in ("https://user:secret@example.com/v1", "https://example.com?key=secret"):
            self.write("deploy/models/catalog/large.yaml", dict(self.large, apiBase=base))
            with self.assertRaises(ConfigError):
                render(self.root)

    def test_local_lmstudio_http_profiles_keep_exact_routes_and_reject_unsafe_endpoints(self):
        local = dict(self.large, model="lm_studio/test-local", apiKeyEnv="LM_STUDIO_API_KEY")
        for base in (
            "http://192.168.1.217:1234/v1", "http://10.1.2.3:1234/v1",
            "http://172.16.0.1:1234/v1", "http://127.0.0.1:1236/v1",
            "http://[::1]:1234/v1", "http://[fd00::1]:1234/v1",
            "http://localhost:1234/v1", "http://host.containers.internal:1236/v1",
        ):
            with self.subTest(base=base):
                self.write("deploy/models/catalog/large.yaml", dict(local, apiBase=base))
                output = render(self.root)
                routes = yaml.safe_load(output["deploy/litellm/litellm_config.yaml"])["model_list"]
                matched = [x for x in routes if x["litellm_params"]["model"] == local["model"]]
                self.assertEqual(len(matched), len(ROLES))
                self.assertTrue(all(x["litellm_params"]["api_base"] == base for x in matched))
        for base in (
            "http://example.com/v1", "http://8.8.8.8/v1", "http://0.0.0.0/v1",
            "http://169.254.169.254/v1", "http://172.32.0.1/v1",
            "http://user:secret@localhost/v1", "http://localhost/v1?key=secret",
            "http://localhost/v1#fragment", "http://localhost:0/v1",
            "http://localhost:99999/v1", "http://localhost:invalid/v1",
        ):
            with self.subTest(base=base):
                self.write("deploy/models/catalog/large.yaml", dict(local, apiBase=base))
                with self.assertRaises(ConfigError):
                    generate(self.root)
                self.assertFalse((self.root / "configs/model-selection.json").exists())
        self.write("deploy/models/catalog/large.yaml", dict(self.large, apiBase="http://localhost/v1"))
        with self.assertRaises(ConfigError):
            render(self.root)

    def test_cli_rejects_credentials_without_echoing_them_or_creating_outputs(self):
        self.write(
            "deploy/models/catalog/large.yaml", dict(self.large, apiKey="sk-test-do-not-log")
        )
        script = Path(__file__).with_name("generate_model_config.py")
        result = subprocess.run(
            [sys.executable, str(script), "--root", str(self.root)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("sk-test-do-not-log", result.stdout + result.stderr)
        self.assertFalse((self.root / "configs/model-selection.json").exists())

    def test_file_and_profile_count_bounds_accept_the_limit_and_reject_overflow(self):
        for index in range(30):
            self.write(f"deploy/models/catalog/fixture-{index}.yaml", self.small)
        self.assertEqual(len(render(self.root)), 162)
        self.write("deploy/models/catalog/overflow.yaml", self.small)
        with self.assertRaisesRegex(ConfigError, "32 profiles"):
            render(self.root)
        (self.root / "deploy/models/catalog/overflow.yaml").unlink()
        path = self.root / "deploy/models/catalog/large.yaml"
        path.write_bytes(path.read_bytes() + b"#" * MAX_BYTES)
        with self.assertRaisesRegex(ConfigError, "65536 bytes"):
            render(self.root)

    def test_symlink_target_is_rejected_before_any_other_file_changes(self):
        generate(self.root)
        before = (self.root / "configs/model-policies/planner.yaml").read_bytes()
        target = self.root / "deploy/litellm/litellm_config.yaml"
        target.unlink()
        outside = self.root / "outside.yaml"
        outside.write_text("preserve\n")
        target.symlink_to(outside)
        self.select("small")
        with self.assertRaisesRegex(ConfigError, "symlinks"):
            generate(self.root)
        self.assertEqual((self.root / "configs/model-policies/planner.yaml").read_bytes(), before)
        self.assertEqual(outside.read_text(), "preserve\n")

    def test_input_symlinks_and_duplicate_role_aliases_are_rejected(self):
        budgets = copy.deepcopy(self.budgets)
        budgets["summarizer"]["gatewayAlias"] = "worker-model"
        self.write("deploy/models/roles.yaml", budgets)
        with self.assertRaisesRegex(ConfigError, "distinct"):
            render(self.root)
        self.write("deploy/models/roles.yaml", self.budgets)
        source = self.root / "deploy/models/selection.yaml"
        other = self.root / "selection.yaml"
        source.rename(other)
        source.symlink_to(other)
        with self.assertRaisesRegex(ConfigError, "symlinks"):
            render(self.root)

    def test_selection_does_not_retarget_existing_routes_and_profile_edits_get_new_aliases(self):
        before = render(self.root)
        self.select("small")
        after = render(self.root)
        self.assertEqual(
            before["deploy/litellm/litellm_config.yaml"],
            after["deploy/litellm/litellm_config.yaml"],
        )
        catalog = json.loads(after["configs/model-selection.json"])
        self.assertEqual(len(catalog["models"]), 2)
        for model in catalog["models"]:
            self.assertEqual(set(model["policies"]), set(SELECTION_ROLES))
        generate(self.root)
        old_routes = {
            route["model_name"]
            for route in yaml.safe_load(after["deploy/litellm/litellm_config.yaml"])["model_list"]
        }
        self.write("deploy/models/catalog/large.yaml", dict(self.large, model="other/replacement"))
        changed = render(self.root)
        new_routes = {
            route["model_name"]
            for route in yaml.safe_load(changed["deploy/litellm/litellm_config.yaml"])["model_list"]
        }
        self.assertEqual(len(old_routes - new_routes), len(ROLES))
        self.assertEqual(len(new_routes - old_routes), len(ROLES))
        self.assertTrue(generate(self.root, check=True))
        generate(self.root)
        self.assertEqual(generate(self.root, check=True), [])
        self.assertEqual(
            len(list((self.root / "configs/model-policies/models").iterdir())), 2 * len(ROLES)
        )

    def test_failed_replace_leaves_checkable_drift_and_no_temporary_files(self):
        generate(self.root)
        self.select("small")
        with mock.patch("generate_model_config.os.replace", side_effect=OSError("unavailable")):
            with self.assertRaises(OSError):
                generate(self.root)
        self.assertEqual(len(generate(self.root, check=True)), 1)
        self.assertEqual(len(list((self.root / "configs/model-policies").iterdir())), 6)
        generate(self.root)
        self.assertEqual(generate(self.root, check=True), [])


if __name__ == "__main__":
    unittest.main()
