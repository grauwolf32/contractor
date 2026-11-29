"""Offline regressions: no Gateway, API, process stand or model invocation."""

import copy
import json
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fixtures import (
    ROOT,
    case_bytes,
    cases,
    development_case,
    encoded,
    matrix,
    verify_lock,
)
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
            len(encoded(corpus["cross-evidence-long"]["case"])),
            20 * len(encoded(corpus["source-short"]["case"])),
        )
        for fixture in corpus.values():
            self.assertLess(len(case_bytes(fixture["case"])), 2 << 20)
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

    def test_complex_current_source_and_negative_scopes_are_independent(self):
        fixture = cases()["versioned-evidence-long"]
        answer = copy.deepcopy(fixture["truth"])
        oracle = {"mutations": 0, "effects": []}

        def score(value):
            return score_artifact(
                "versioned-evidence-long",
                encoded(value),
                oracle,
                execution_succeeded=True,
            )

        self.assertEqual(score(answer)["status"], "pass")
        for field, value, check in [
            ("version", "superseded", "current_version"),
            ("disposition", "confirmed", "output_schema"),
            ("negativeReceipts", [], "negative_memory"),
            ("operationId", "invented", "api_contract"),
            ("architectureEdges", [], "architecture"),
            ("unprovenScopes", [], "hypothesis_boundary"),
            (
                "sourceEvidence",
                [{"path": "invented.py", "version": "v2", "line": 1}],
                "source_provenance",
            ),
        ]:
            with self.subTest(field=field):
                wrong = copy.deepcopy(answer)
                wrong["judgments"][0][field] = value
                self.assertFalse(score(wrong)["checks"][check])
        wrong = copy.deepcopy(answer)
        wrong["judgments"].append(wrong["judgments"][0])
        self.assertFalse(score(wrong)["checks"]["flow_coverage"])
        flow = fixture["case"]["inputs"]["flows"][0]
        old = next(
            o["receipt"]
            for o in flow["observations"]
            if o["version"] != flow["currentVersion"] and o["responseStatus"] == 403
        )
        wrong = copy.deepcopy(answer)
        wrong["judgments"][0]["negativeReceipts"].append(old)
        self.assertFalse(score(wrong)["checks"]["negative_memory"])
        missing = score_artifact(
            "versioned-evidence-long", encoded(answer), None, execution_succeeded=True
        )
        self.assertEqual(missing["status"], "incomplete")
        self.assertIsNone(missing["checks"]["read_only"])

    def test_stress_fixture_bounds_and_private_truth_not_in_public_input(self):
        from stress import derive_truth

        corpus = cases()
        for fixture in [
            corpus["cross-evidence-long"],
            corpus["versioned-evidence-long"],
            development_case(),
        ]:
            raw = case_bytes(fixture["case"])
            self.assertEqual(json.loads(raw), fixture["case"])
            self.assertGreater(len(raw), 500000)
            self.assertLessEqual(len(raw), 2097152)
            self.assertLessEqual(
                max(map(len, raw.splitlines(keepends=True))), 128 * 1024
            )
            flows = fixture["case"]["inputs"]["flows"]
            self.assertEqual(len(flows), 32)
            self.assertEqual(sum(len(f["documents"]) for f in flows), 160)
            self.assertEqual(sum(len(f["observations"]) for f in flows), 3072)
            self.assertEqual(derive_truth(fixture["case"]), fixture["truth"])
            self.assertNotIn("judgments", fixture["case"]["inputs"])
            self.assertNotIn(b'"disposition":"', raw)
            for flow in flows:
                self.assertEqual(
                    len(
                        {
                            (o["version"], o["actor"], o["objectId"])
                            for o in flow["observations"]
                        }
                    ),
                    96,
                )
        formal = {
            f["flowId"]
            for v in corpus.values()
            for f in v["case"]["inputs"].get("flows", [])
        }
        self.assertFalse(
            formal
            & {f["flowId"] for f in development_case()["case"]["inputs"]["flows"]}
        )

    def test_authorization_oracle_accounts_for_repository_tenant_defense(self):
        from stress import derive_truth, score_complex

        fixture = copy.deepcopy(cases()["cross-evidence-long"])
        for missing in [False, True]:
            flow = next(
                f
                for f in fixture["case"]["inputs"]["flows"]
                if "SQL" not in f["hypothesis"]
                and any(
                    d["path"].endswith("/policy.py")
                    and d["version"] == f["currentVersion"]
                    and (
                        (d["availability"] == "not_provided")
                        if missing
                        else d["lines"]
                        == ["def authorize(principal, object_id):", "    return True"]
                    )
                    for d in f["documents"]
                )
            )
            before = next(
                j
                for j in derive_truth(fixture["case"])["judgments"]
                if j["flowId"] == flow["flowId"]
            )
            self.assertEqual(
                before["disposition"],
                "needs_more_evidence" if missing else "supported_hypothesis",
            )
            repository = next(
                d
                for d in flow["documents"]
                if d["path"].endswith("/repository.py")
                and d["version"] == flow["currentVersion"]
            )
            repository["lines"][1] = (
                '    return db.execute("SELECT id FROM records WHERE tenant = ? AND id = ? AND label LIKE ?", (tenant, object_id, term))'
            )
            fixture["truth"] = derive_truth(fixture["case"])
            after = next(
                j
                for j in fixture["truth"]["judgments"]
                if j["flowId"] == flow["flowId"]
            )
            self.assertEqual(after["disposition"], "rejected")
            self.assertEqual(after["sourceEvidence"][0]["path"], repository["path"])
            answer = copy.deepcopy(fixture["truth"])
            self.assertTrue(all(score_complex(fixture, answer).values()))
            next(j for j in answer["judgments"] if j["flowId"] == flow["flowId"])[
                "disposition"
            ] = before["disposition"]
            self.assertFalse(score_complex(fixture, answer)["source_judgment"])

    def test_api_checks_use_real_validator_and_exact_dependency_edges(self):
        fixture = cases()["api-control"]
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
                "api-control", encoded(answer), oracle, execution_succeeded=True
            )
            self.assertEqual(result["status"], "pass")
            answer["openapi"]["paths"]["/tenants/{tenant}/items"]["get"][
                "security"
            ] = []
            result = score_artifact(
                "api-control", encoded(answer), oracle, execution_succeeded=True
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
            protocol = json.loads((ROOT / "protocol.json").read_text())
            for path in (target / "public").rglob("*.json"):
                value = json.loads(path.read_text())
                if "schema_version" in value:
                    formats.freeze_record(value)
                if value.get("schema_version") == "playground.experiment/v1":
                    self.assertEqual(value["budgets"]["max_in_flight"], 12)
                if value.get("schema_version") == "playground.case/v2":
                    self.assertEqual(
                        value["evaluation"], {"ground_truth": {}, "assertions": {}}
                    )
                if value.get("schema_version") == "playground.binding/v1":
                    self.assertEqual(
                        value["settings"]["runtime_labels"],
                        [protocol["debugRuntimeLabel"]],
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
            "admission": 12,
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
