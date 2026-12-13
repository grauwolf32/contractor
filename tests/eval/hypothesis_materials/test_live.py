"""Actual contract decoding and isolation/accounting, without live side effects."""

import copy
import json
import unittest
from unittest.mock import patch
from jsonschema.exceptions import ValidationError

import live
import recipe as r
from contractor_runtime.toolsets.audit_results.proposals import assemble_proposals


def fixture():
    raw = b"Selected interface document only"
    ref = {"namespace": "inputs", "name": "material", "revision": "rev-1"}
    run = {
        "runId": "run-1",
        "inputs": {
            "material": ref,
            "context": {**ref, "name": "context"},
            "analysis": {**ref, "name": "analysis"},
        },
    }
    cases = r.decode(
        (r.ROOT.parents[2] / "api/testdata/audit-common/proposals.json").read_bytes()
    )["cases"]
    proposal_context = r.decode(cases[0]["context"])
    material = {
        "scope_kind": "run",
        "scope_id": "run-1",
        "ref": ref,
        "digest": r.digest(raw),
        "media_type": "text/plain",
        "size_bytes": len(raw),
    }
    proposal_context["materials"] = {"opaque-material": material}
    proposal_context["input_sources"] = {
        "opaque-material": dict(material, scope_kind="audit", scope_id="audit-1")
    }
    context = {
        "schema": "contractor.audit.context.v1",
        "audit_id": "audit-1",
        "run_id": "run-1",
        "workflow_ref": "audit-contract-check@1",
        "workflow_digest": "sha256:" + "a" * 64,
        "items": [
            {
                "task_id": "task-1",
                "item_key": "item-00",
                "objective": "Inspect selected material",
                "evidence": [material],
            }
        ],
    }
    return run, {
        "material": raw,
        "analysis": r.encoded(proposal_context),
        "context": r.encoded(context),
    }


class InputBoundaryTests(unittest.TestCase):
    def test_real_context_decoder_accepts_one_selected_input(self):
        run, contents = fixture()
        checks = live.selected_input_checks(run, contents, contents["material"])
        self.assertTrue(checks["verified"])
        self.assertEqual(checks["materialCount"], 1)

    def test_unselected_source_slot_rejected(self):
        run, contents = fixture()
        run["inputs"]["source"] = run["inputs"]["material"]
        with self.assertRaisesRegex(ValueError, "unexpected readable"):
            live.selected_input_checks(run, contents, contents["material"])

    def test_source_in_material_rejected(self):
        run, contents = fixture()
        expected = contents["material"]
        contents["material"] += b"\ndef source_canary(): pass\n"
        with self.assertRaisesRegex(ValueError, "selected material drift"):
            live.selected_input_checks(run, contents, expected)

    def test_other_handle_in_proposal_context_rejected(self):
        run, contents = fixture()
        context = r.decode(contents["analysis"])
        for field in ["materials", "input_sources"]:
            context[field]["unselected-source"] = copy.deepcopy(
                context[field]["opaque-material"]
            )
        contents["analysis"] = r.encoded(context)
        with self.assertRaisesRegex(ValueError, "unexpected material authority"):
            live.selected_input_checks(run, contents, contents["material"])

    def test_context_evidence_digest_drift_rejected(self):
        run, contents = fixture()
        context = r.decode(contents["context"])
        context["items"][0]["evidence"][0]["digest"] = "sha256:" + "b" * 64
        contents["context"] = r.encoded(context)
        with self.assertRaisesRegex(ValueError, "material handle"):
            live.selected_input_checks(run, contents, contents["material"])

    def test_development_failure_shapes_rejected_by_real_assembler(self):
        _, contents = fixture()
        seed = {
            "candidate": {
                "statement": "An actor can access another object under selected conditions",
                "scope": {"actor": "authenticated user"},
                "grounds": "Selected object reference",
            }
        }
        self.assertIn(
            b'"candidate"',
            assemble_proposals(json.dumps(seed), "[]", contents["analysis"]),
        )
        seed["candidate"]["scope"] = "incorrect string scope"
        with self.assertRaises(ValidationError):
            assemble_proposals(json.dumps(seed), "[]", contents["analysis"])
        with self.assertRaises(ValidationError):
            assemble_proposals("{}", "{}", contents["analysis"])


class PublicationTests(unittest.TestCase):
    def test_registry_must_match_the_successful_run(self):
        seed = {
            "statement": "Actor crosses boundary",
            "scope": {},
            "grounds": "Selected input",
        }
        accepted = [{"document": dict(seed, origin={"run_id": "run-1"})}]
        self.assertTrue(
            live.publication_matches({"candidate": seed}, accepted, "run-1")
        )
        self.assertFalse(
            live.publication_matches({"candidate": seed}, accepted, "run-other")
        )
        self.assertFalse(live.publication_matches({"candidate": seed}, [], "run-1"))

    def test_failed_publication_keeps_partial_known_usage(self):
        member = {
            "experimentId": "experiment-1",
            "memberId": "member-1",
            "planSha256": "sha256:" + "a" * 64,
        }
        usage = {"totalTokens": {"value": 123, "completeness": "partial"}}
        row = {"execution": {"state": "failed"}, "usage": usage}

        class Client:
            def request(self, *_args):
                return {"setup": {"source": {"system": "test"}}}

        with patch.object(
            live.h, "keyed_post", return_value={"recordSha256": "receipt"}
        ) as post:
            published = live.publish_result(
                Client(), member, row, {"structural": False, "evidence": []}
            )
        body = post.call_args.args[2]
        self.assertEqual(body["usage"], usage)
        self.assertEqual(body["collection"]["status"], "unavailable")
        self.assertEqual(body["outputs"], {})
        self.assertEqual(published["input"]["usage"]["totalTokens"]["value"], 123)


if __name__ == "__main__":
    unittest.main()
