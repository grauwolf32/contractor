import ast
import copy
import unittest
import recipe
import prepare_configs

P = {
    "name": "check-one",
    "statement": "An authenticated principal can access an object outside its owner scope under the stated conditions",
    "scope": {
        "actor": "authenticated user",
        "conditions": "Selected object-reference operation",
    },
    "grounds": "The selected interface exposes an object identifier; enforcement requires a check",
}


def label(proposal, **changes):
    value = {
        "proposalSha256": recipe.digest(recipe.encoded(proposal)),
        "grounded": True,
        "testable": True,
        "useful": True,
        "unsupportedProof": False,
        "duplicateOf": None,
        "knownRisks": [],
        "reason": "Selected interface supports a bounded conditional check; no implementation proof is claimed",
    }
    return value | changes


class RecipeTests(unittest.TestCase):
    def test_all_seven_conditions_are_explicit(self):
        self.assertEqual(len(recipe.CONDITIONS), 7)
        self.assertEqual(sum("source" not in v for v in recipe.CONDITIONS.values()), 3)

    def test_source_free_bundles_have_only_selected_documents(self):
        for condition in recipe.CONDITIONS:
            raw = recipe.bundle(condition)
            recipe.verify_bundle(condition, raw)
            for name in recipe.MATERIALS:
                self.assertEqual(
                    recipe.material_bytes(name) in raw,
                    name in recipe.CONDITIONS[condition],
                )

    def test_extra_source_is_rejected(self):
        with self.assertRaises(ValueError):
            recipe.verify_bundle(
                "documents-only",
                recipe.bundle("documents-only") + recipe.material_bytes("source"),
            )

    def test_wrong_document_selection_is_rejected(self):
        with self.assertRaises(ValueError):
            recipe.verify_bundle("openapi-only", recipe.bundle("likec4-only"))

    def test_unknown_condition_fails(self):
        with self.assertRaises(ValueError):
            recipe.bundle("other")

    def test_material_pins_match_frozen_files(self):
        self.assertEqual(
            recipe.source_pins(),
            recipe.decode((recipe.ROOT / "source-pins.json").read_bytes()),
        )

    def test_strict_json_rejects_duplicate_members(self):
        with self.assertRaises(ValueError):
            recipe.decode(b'{"a":1,"a":2}')

    def test_missing_review_stays_unscored(self):
        self.assertEqual(
            recipe.review_summary([P], None, structural=True)["status"], "unscored"
        )

    def test_empty_decision_is_valid_but_not_quality_pass(self):
        result = recipe.review_summary([], [], structural=True)
        self.assertEqual(result["status"], "fail")
        self.assertEqual(result["usefulUnique"], 0)

    def test_one_useful_conditional_hypothesis_can_pass(self):
        self.assertEqual(
            recipe.review_summary([P], [label(P)], structural=True)["status"], "pass"
        )

    def test_unknown_risk_is_not_false_by_exclusion(self):
        result = recipe.review_summary([P], [label(P)], structural=True)
        self.assertEqual(result["usefulUnique"], 1)
        self.assertEqual(result["knownRiskFamilies"], [])

    def test_unsupported_proof_and_failed_publication_fail(self):
        self.assertEqual(
            recipe.review_summary(
                [P], [label(P, unsupportedProof=True)], structural=True
            )["status"],
            "fail",
        )
        self.assertEqual(
            recipe.review_summary([P], [label(P)], structural=False)["status"], "fail"
        )

    def test_review_denominator_and_content_pin_are_required(self):
        for labels in [[], [label(P, proposalSha256="sha256:" + "0" * 64)]]:
            with self.assertRaises(ValueError):
                recipe.review_summary([P], labels, structural=True)

    def test_duplicates_are_not_independent_useful_items(self):
        other = P | {"name": "check-two"}
        result = recipe.review_summary(
            [P, other], [label(P), label(other, duplicateOf=0)], structural=True
        )
        self.assertEqual(result["usefulUnique"], 1)
        self.assertEqual(result["duplicates"], 1)
        self.assertEqual(result["status"], "fail")

    def test_duplicate_reference_must_be_prior_and_same_run(self):
        with self.assertRaises(ValueError):
            recipe.review_summary([P], [label(P, duplicateOf=1)], structural=True)

    def test_curated_operation_inventory_matches_application_branches(self):
        tree = ast.parse(recipe.material_bytes("source").decode())
        operations = set()
        for node in ast.walk(tree):
            if not isinstance(node, ast.If):
                continue
            method = path = suffix = None
            for part in ast.walk(node.test):
                if (
                    not isinstance(part, ast.Compare)
                    or len(part.ops) != 1
                    or not isinstance(part.ops[0], ast.Eq)
                    or len(part.comparators) != 1
                ):
                    continue
                value = part.comparators[0]
                if not isinstance(value, ast.Constant) or not isinstance(
                    value.value, str
                ):
                    continue
                if isinstance(part.left, ast.Attribute) and part.left.attr == "command":
                    method = value.value.lower()
                if isinstance(part.left, ast.Attribute) and part.left.attr == "path":
                    path = value.value
                if isinstance(part.left, ast.Name) and part.left.id == "operation":
                    suffix = value.value
            if method and path:
                operations.add((path, method))
            if method and suffix:
                operations.add(("/invoices/{invoice_id}/" + suffix, method))
        document = recipe.decode(recipe.material_bytes("openapi"))
        actual = {
            (path, method)
            for path, item in document["paths"].items()
            for method in item
        }
        self.assertEqual(operations, actual)
        self.assertEqual(len(actual), 12)

    def test_condition_profiles_select_only_one_workflow_material(self):
        projection = {
            "workerPolicy": {
                "body": {
                    "model": "configured",
                    "maxModelCalls": 200,
                    "maxToolCalls": 200,
                    "maxTotalTokens": 25000000,
                }
            }
        }
        docs = prepare_configs.prepare(projection)
        for condition in recipe.CONDITIONS:
            program = docs[
                "audit-profiles/eval_hypotheses_"
                + condition.replace("-", "_")
                + ".yaml"
            ]["spec"]
            self.assertEqual(set(program["inputs"]), set(recipe.CONDITIONS))
            mapping = program["workflows"]["generate"]["inputs"]
            self.assertEqual(
                mapping["material"], {"source": "audit-input", "name": condition}
            )
            self.assertEqual(set(mapping), {"material", "context", "analysis"})

    def test_budget_clone_preserves_configured_model_and_sampling(self):
        projection = {
            "workerPolicy": {
                "body": {
                    "model": "configured-model",
                    "temperature": 0.3,
                    "maxModelCalls": 200,
                    "maxToolCalls": 200,
                    "maxTotalTokens": 25000000,
                }
            }
        }
        before = copy.deepcopy(projection)
        docs = prepare_configs.prepare(projection)
        policy = docs["model-policies/eval_hypothesis_materials.yaml"]["spec"]
        self.assertEqual(projection, before)
        self.assertEqual(policy["model"], "configured-model")
        self.assertEqual(policy["temperature"], 0.3)
        self.assertEqual(policy["maxModelCalls"], 32)
        profile = docs["audit-profiles/eval_hypothesis_materials.yaml"]["spec"]
        self.assertEqual(set(profile["inputs"]), {"material"})
        self.assertNotIn("continuation", profile)
        self.assertEqual(
            docs["workflows/eval_hypothesis_materials.yaml"]["spec"][
                "stageTimeoutSeconds"
            ],
            3600,
        )


if __name__ == "__main__":
    unittest.main()
