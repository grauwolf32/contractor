"""Replay disclosed historical failures offline; no model, API or stand access."""

import ast
import copy
import hashlib
import importlib
import json
import re
import socket
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from contractor_runtime.strict_json import strict_json_loads

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
sys.path.insert(0, str(ROOT.parent / "planner_worker_comparison"))
sys.path.insert(0, str(ROOT.parent / "context_compaction"))

h = importlib.import_module("harness")
fixtures = importlib.import_module("fixtures")
score_complex = importlib.import_module("stress").score_complex


def load(name):
    return json.loads((ROOT / name).read_bytes())


def digest(raw):
    return "sha256:" + hashlib.sha256(raw).hexdigest()


class RecordedRegressions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = load("manifest.json")
        cls.provenance = load("cases/replay-provenance.json")
        cls.fixtures = fixtures.cases()

    def setUp(self):
        blocked = patch.object(socket.socket, "connect", side_effect=AssertionError("offline only"))
        blocked.start()
        self.addCleanup(blocked.stop)

    def test_bounded_hashes_and_attributed_cases(self):
        manifest = self.manifest
        bound = manifest["bound"]
        self.assertEqual(len(manifest["cases"]), 10)
        self.assertLessEqual(len(manifest["cases"]), bound["maximumCases"])
        self.assertEqual(len({c["id"] for c in manifest["cases"]}), len(manifest["cases"]))
        self.assertLessEqual(len(manifest["files"]), bound["maximumFiles"])
        total = 0
        for name, metadata in manifest["files"].items():
            with self.subTest(file=name):
                path = (ROOT / name).resolve()
                self.assertTrue(path.is_relative_to(ROOT))
                raw = path.read_bytes()
                self.assertEqual(digest(raw), metadata["sha256"])
                self.assertEqual(len(raw), metadata["bytes"])
                self.assertLessEqual(len(raw), bound["maximumFileBytes"])
                total += len(raw)
        self.assertLessEqual(total, bound["maximumTotalBytes"])
        for row in manifest["cases"]:
            self.assertIn(row["evidence"], manifest["files"])
            self.assertTrue(row["statusAtCapture"])
            owners = [
                p
                for p in (REPO / "tasks").rglob("*.yml")
                if p.name.startswith(row["ownerTask"].lower() + "-")
            ]
            self.assertEqual(len(owners), 1, row["ownerTask"])
        self.assertFalse(manifest["safety"]["historicOutcomesChanged"])

    def test_existing_behavior_regressions_still_exist(self):
        for row in self.manifest["cases"]:
            for selector in row["regressionSelectors"]:
                with self.subTest(case=row["id"], selector=selector):
                    source = (REPO / selector["path"]).read_text()
                    if selector["kind"] == "pytest":
                        names = {
                            node.name
                            for node in ast.walk(ast.parse(source))
                            if isinstance(node, ast.FunctionDef)
                        }
                        self.assertIn(selector["name"], names)
                    else:
                        self.assertRegex(source, r"func " + re.escape(selector["name"]) + r"\(")

    def test_exact_inputs_and_selected_output_bytes(self):
        for kind in ("api", "architecture", "negativeEvidence"):
            record = self.provenance[kind]
            with self.subTest(case=kind):
                self.assertEqual(
                    digest(fixtures.case_bytes(self.fixtures[record["caseId"]]["case"])),
                    record["inputSHA256"],
                )
                raw = (ROOT / record["output"]).read_bytes()
                self.assertEqual(digest(raw), record["artifact"]["sha256"])
                self.assertEqual(len(raw), record["artifact"]["sizeBytes"])

    def test_valid_openapi_can_omit_requested_operation(self):
        record = self.provenance["api"]
        fixture = self.fixtures[record["caseId"]]
        observed = load(record["output"])
        with h.openapi_validator():
            checks = h.score_api(fixture["case"], observed, fixture["truth"]["expected"])
            self.assertTrue(checks["openapi_valid"])
            self.assertFalse(checks["api_contract"])
            self.assertFalse(checks["dependency_model"])
            # Derived control only: restore the omitted final route/edge from public input.
            corrected = copy.deepcopy(observed)
            route = fixture["case"]["inputs"]["routes"][-1]
            operation = copy.deepcopy(next(reversed(corrected["openapi"]["paths"].values())))
            operation[route["method"]].update(
                {
                    "operationId": route["operationId"],
                    "x-service": route["service"],
                    "x-dependency": route["dependency"],
                }
            )
            corrected["openapi"]["paths"][route["path"]] = operation
            corrected["likec4"] += "\n" + route["service"] + " -> " + route["dependency"]
            self.assertTrue(
                all(h.score_api(fixture["case"], corrected, fixture["truth"]["expected"]).values())
            )
        self.assertEqual(observed, load(record["output"]))

    def test_real_architecture_edge_can_be_outside_requested_scope(self):
        record = self.provenance["architecture"]
        fixture = self.fixtures[record["caseId"]]
        observed = load(record["output"])
        checks = score_complex(fixture, observed)
        self.assertFalse(checks["architecture"])
        self.assertTrue(all(value for name, value in checks.items() if name != "architecture"))
        self.assertIn("caller -> gateway", json.dumps(fixture["case"]["inputs"]))
        corrected = copy.deepcopy(observed)
        expected = {j["flowId"]: j for j in fixture["truth"]["judgments"]}
        for judgment in corrected["judgments"]:
            judgment["architectureEdges"] = expected[judgment["flowId"]]["architectureEdges"]
        self.assertTrue(all(score_complex(fixture, corrected).values()))
        self.assertEqual(observed, load(record["output"]))

    def test_receipt_coverage_is_independent_of_schema(self):
        record = self.provenance["negativeEvidence"]
        checks = score_complex(self.fixtures[record["caseId"]], load(record["output"]))
        self.assertTrue(checks["output_schema"])
        self.assertFalse(checks["negative_memory"])
        for name, value in checks.items():
            self.assertEqual(value, record["historicalChecks"][name], name)

    def test_recorded_tail_fragment_is_still_invalid_json(self):
        record = self.provenance["fragment"]
        raw = (ROOT / record["output"]).read_bytes()
        self.assertEqual(digest(raw), record["outputSHA256"])
        with self.assertRaises((ValueError, RecursionError)):
            strict_json_loads(raw.decode())
        # Syntax control only, not a reconstruction or rescoring of the old output.
        self.assertEqual(strict_json_loads('{"head":0,"tail":1}'), {"head": 0, "tail": 1})

    def test_binary_pass_does_not_hide_source_free_regression(self):
        observed = load("cases/hypothesis-gate-strata.json")
        self.assertEqual(observed["nativeConclusion"], "pass")
        source = observed["byCase"]["dispatch-queue"]
        docs = observed["byCase"]["asset-registry"]
        self.assertEqual([docs[a]["qualityPassed"] for a in ("control", "candidate")], [4, 4])
        self.assertEqual([docs[a]["usefulUnique"] for a in ("control", "candidate")], [14, 12])
        self.assertEqual([source[a]["usefulUnique"] for a in ("control", "candidate")], [10, 14])
        self.assertLess(
            docs["candidate"]["usage"]["totalTokens"]["known"],
            docs["control"]["usage"]["totalTokens"]["known"],
        )

    def test_recovery_observation_is_separated_failure_not_two_consecutive(self):
        observed = load("cases/recovery-observation.json")
        self.assertEqual(observed["successfulMainCallsBetweenLimitFailures"], 6)
        self.assertEqual(observed["outcome"], "worker_output_limit_exceeded")
        self.assertFalse(observed["budgetChanged"])
        # These are attributed historical facts; production tests own current recovery behavior.
        self.assertEqual(observed["recoveryAllowancePerLogicalInvocation"], 1)


if __name__ == "__main__":
    unittest.main()
