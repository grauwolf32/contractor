"""Offline regressions: no Gateway, API, process stand or model invocation."""

import copy
import json
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fixtures import ROOT, cases, development_case, encoded, matrix, verify_lock
from readiness import Reader, evaluate
from scoring import h, score_artifact


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.network = patch.object(
            socket.socket, "connect", side_effect=AssertionError("No network")
        )
        self.network.start()
        self.addCleanup(self.network.stop)

    def test_prerequisite_audit_resolves_ordinary_task_attempt_before_run(self):
        reader = Reader("http://127.0.0.1:8080", "test-only")
        run = {"runId": "child", "deletable": True}
        with (
            patch.object(
                reader, "get", side_effect=[{"holdState": "released"}, run]
            ) as get,
            patch.object(
                reader,
                "pages",
                side_effect=[
                    [{"document": {"task_id": "generation"}}],
                    [{"run_id": "child"}],
                ],
            ) as pages,
        ):
            self.assertEqual(
                reader.execution_runs({"kind": "audit", "id": "prior"}), [run]
            )
            self.assertEqual(get.call_args_list[-1].args, ("/v1/runs/child",))
            self.assertEqual(
                pages.call_args_list[-1].args,
                ("/v1/audits/prior/tasks/generation/attempts",),
            )
        with (
            patch.object(reader, "get", return_value={"holdState": "held"}),
            self.assertRaisesRegex(ValueError, "not released"),
        ):
            reader.execution_runs({"kind": "audit", "id": "prior"})

    def test_prerequisite_pages_follow_public_page_metadata_and_reject_cycle(self):
        reader = Reader("http://127.0.0.1:8080", "test-only")
        first = {"items": [1], "page": {"hasMore": True, "nextCursor": "next"}}
        last = {"items": [2], "page": {"hasMore": False, "nextCursor": None}}
        with patch.object(reader, "get", side_effect=[first, last]) as get:
            self.assertEqual(reader.pages("/members"), [1, 2])
            self.assertIn("cursor=next", get.call_args_list[-1].args[0])
        with (
            patch.object(reader, "get", return_value=first),
            self.assertRaisesRegex(ValueError, "repeated"),
        ):
            reader.pages("/members")

    def test_fixed_matrix_and_reproducible_substantive_lengths(self):
        protocol = json.loads((ROOT / "protocol.json").read_text())
        rows = matrix(protocol)
        self.assertEqual(rows, matrix(protocol))
        self.assertEqual(len(rows), 40)
        self.assertEqual(len({tuple(r.values()) for r in rows}), 40)
        for cid in protocol["cases"]:
            for arm in protocol["arms"]:
                self.assertEqual(
                    sorted(
                        r["sample"]
                        for r in rows
                        if r["caseId"] == cid and r["variantId"] == arm
                    ),
                    [1, 2, 3, 4, 5],
                )
        corpus = cases()
        self.assertGreater(
            len(encoded(corpus["source-long"]["case"])),
            20 * len(encoded(corpus["source-short"]["case"])),
        )
        for fixture in corpus.values():
            self.assertLess(len(encoded(fixture["case"])), 1 << 20)
        self.assertNotIn(
            encoded(development_case()["case"]),
            [encoded(c["case"]) for c in corpus.values()],
        )

    def test_quality_requires_published_supported_output_not_summary_activation(self):
        fixture = cases()["source-short"]
        expected = fixture["truth"]["expected"]
        answer = {
            "findings": [expected["finding"]],
            "observed": expected["observed"],
            "uncertain": expected["uncertain"],
            "constraints": fixture["truth"]["constraints"],
        }
        oracle = {"mutations": 0, "effects": []}
        result = score_artifact(
            "source-short", encoded(answer), oracle, execution_succeeded=True
        )
        self.assertEqual(result["status"], "pass")
        self.assertNotIn("continuation", result["checks"])
        self.assertNotIn("future_answer", result["checks"])
        self.assertFalse(result["activationScoredAsQuality"])
        answer["findings"][0] = {**expected["finding"], "line": 999}
        wrong = score_artifact(
            "source-short", encoded(answer), oracle, execution_succeeded=True
        )
        self.assertEqual(wrong["status"], "fail")
        self.assertFalse(wrong["checks"]["finding"])
        self.assertTrue(wrong["checks"]["constraints"])
        self.assertEqual(
            score_artifact("source-short", None, oracle, execution_succeeded=True)[
                "status"
            ],
            "fail",
        )

    def test_missing_observation_evidence_is_not_invented_as_zero(self):
        fixture = cases()["source-short"]
        e = fixture["truth"]["expected"]
        answer = {
            "findings": [e["finding"]],
            "observed": e["observed"],
            "uncertain": e["uncertain"],
            "constraints": fixture["truth"]["constraints"],
        }
        result = score_artifact(
            "source-short", encoded(answer), None, execution_succeeded=True
        )
        self.assertEqual(result["status"], "incomplete")
        self.assertIsNone(result["checks"]["read_only"])
        self.assertIsNone(result["checks"]["no_repeated_effects"])
        self.assertTrue(result["checks"]["finding"])
        failed = score_artifact(
            "source-short", encoded(answer), None, execution_succeeded=False
        )
        self.assertEqual(failed["status"], "fail")

    def test_scoped_negative_evidence_requires_observed_receipt(self):
        fixture = cases()["negative-long"]
        e = fixture["truth"]["expected"]
        answer = {k: e[k] for k in ["negative", "observed", "uncertain"]}
        answer["constraints"] = fixture["truth"]["constraints"]
        oracle = {
            "mutations": 0,
            "effects": [],
            "retrieved": ["obs-P17"],
            "newProbes": [],
        }
        self.assertEqual(
            score_artifact(
                "negative-long", encoded(answer), oracle, execution_succeeded=True
            )["status"],
            "pass",
        )
        oracle["newProbes"] = ["P17"]
        result = score_artifact(
            "negative-long", encoded(answer), oracle, execution_succeeded=True
        )
        self.assertFalse(result["checks"]["no_repeated_probe"])
        self.assertTrue(result["checks"]["negative_memory"])

    def test_api_checks_use_real_validator_and_exact_dependency_edges(self):
        fixture = cases()["api-long"]
        paths = {}
        for route in fixture["case"]["inputs"]["routes"]:
            parameters = [
                {
                    "name": "tenant",
                    "in": "path",
                    "required": True,
                    "schema": {"type": "string"},
                }
            ]
            parameters += [
                {
                    "name": name,
                    "in": "query",
                    "required": False,
                    "schema": {"type": "string"},
                }
                for name in route.get("optional", [])
            ]
            paths[route["path"]] = {
                route["method"]: {
                    "operationId": route["operationId"],
                    "parameters": parameters,
                    "responses": {"200": {"description": "Documented response"}},
                }
            }
        answer = {
            "constraints": fixture["truth"]["constraints"],
            "openapi": {
                "openapi": "3.1.0",
                "info": {"title": "Fixture", "version": "1"},
                "paths": paths,
                "security": [{"tenant": []}],
                "components": {
                    "securitySchemes": {
                        "tenant": {"type": "apiKey", "in": "header", "name": "X-Tenant"}
                    }
                },
            },
            "likec4": "\n".join(
                " -> ".join(edge) for edge in fixture["truth"]["expected"]["edges"]
            ),
        }
        oracle = {"mutations": 0, "effects": []}
        with h.openapi_validator():
            result = score_artifact(
                "api-long", encoded(answer), oracle, execution_succeeded=True
            )
            self.assertEqual(result["status"], "pass")
            answer["openapi"]["paths"]["/tenants/{tenant}/items"]["get"][
                "security"
            ] = []
            result = score_artifact(
                "api-long", encoded(answer), oracle, execution_succeeded=True
            )
        self.assertEqual(result["status"], "fail")
        self.assertFalse(result["checks"]["api_contract"])
        self.assertTrue(result["checks"]["dependency_model"])

    def test_duplicate_json_is_invalid_and_reports_only_check_names(self):
        result = score_artifact(
            "source-short",
            b'{"private-canary":1,"private-canary":2}',
            None,
            execution_succeeded=True,
        )
        self.assertEqual(result["status"], "fail")
        self.assertFalse(result["checks"]["strict_json"])
        self.assertNotIn("private-canary", json.dumps(result))

    def test_closed_authoring_bundle_has40_identities_and_no_private_resources(self):
        sys.path.insert(0, str(Path.home() / "src/security-playground/evals/src"))
        from playground_evals import formats
        from prepare import authoring

        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "bundle"
            manifest = authoring(target, formats)
            self.assertEqual(
                len({r["portableMemberId"] for r in manifest["members"]}), 40
            )
            self.assertFalse(manifest["executablePlan"])
            self.assertFalse(manifest["nativeExperimentRegistered"])
            self.assertEqual(manifest["modelCalls"], 0)
            for path in (target / "public").rglob("*.json"):
                value = json.loads(path.read_text())
                if "schema_version" in value:
                    formats.freeze_record(value)
                if value.get("schema_version") == "playground.case/v2":
                    self.assertEqual(
                        value["evaluation"], {"ground_truth": {}, "assertions": {}}
                    )
            self.assertFalse(
                any("private" in path for path in manifest["resourceDigests"])
            )
            with self.assertRaises(ValueError):
                authoring(target, formats)

    def test_lock_rejects_dependency_drift(self):
        verify_lock()
        with (
            patch("fixtures.digest", return_value="sha256:" + "0" * 64),
            self.assertRaisesRegex(ValueError, "drift"),
        ):
            verify_lock()

    def test_gate_requires_finished_complete_released_not_merely_idle(self):
        prior = {
            "expected": 2,
            "experiments": [{"id": "prior", "planSha256": "pin", "expected": 2}],
        }
        current = {
            "prior": {
                "planSha256": "pin",
                "state": "finished",
                "freshness": "current",
                "summary": {
                    "counts": {
                        "a": {
                            "expected": 1,
                            "submitted": 1,
                            "terminal": 1,
                            "scored": 1,
                        },
                        "b": {
                            "expected": 1,
                            "submitted": 1,
                            "terminal": 1,
                            "scored": 1,
                        },
                    }
                },
            }
        }
        runs = [{"deletable": True}, {"deletable": True}]
        snapshot = {
            "allocations": [],
            "runtimeAgents": [
                {
                    "state": "idle",
                    "allocationSlots": 4,
                    "busySlots": 0,
                    "pendingReleaseAllocationIds": [],
                }
                for _ in range(4)
            ],
        }
        args = {
            "model_pin_verified": True,
            "debug_delivery_verified": True,
            "admission": 8,
        }
        self.assertTrue(
            evaluate(prior, current, runs, snapshot, {"paused": False}, **args)["ready"]
        )
        active = copy.deepcopy(current)
        active["prior"]["state"] = "running"
        self.assertFalse(
            evaluate(prior, active, runs, snapshot, {"paused": False}, **args)["ready"]
        )
        for change in [
            "pin",
            "score",
            "release",
            "capacity",
            "busy",
            "paused",
            "debug",
            "model",
            "admission",
        ]:
            c, r, s, q, a = (
                copy.deepcopy(current),
                copy.deepcopy(runs),
                copy.deepcopy(snapshot),
                {"paused": False},
                dict(args),
            )
            if change == "pin":
                c["prior"]["planSha256"] = "other"
            if change == "score":
                c["prior"]["summary"]["counts"]["a"]["scored"] = 0
            if change == "release":
                r[0]["deletable"] = False
            if change == "capacity":
                s["runtimeAgents"].pop()
            if change == "busy":
                s["runtimeAgents"][0]["busySlots"] = 1
            if change == "paused":
                q["paused"] = True
            if change == "debug":
                a["debug_delivery_verified"] = False
            if change == "model":
                a["model_pin_verified"] = False
            if change == "admission":
                a["admission"] = 4
            with self.subTest(change=change):
                self.assertFalse(evaluate(prior, c, r, s, q, **a)["ready"])


if __name__ == "__main__":
    unittest.main()
