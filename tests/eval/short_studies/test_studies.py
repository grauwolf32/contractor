import ast
import copy
import io
import sys
import tempfile
import types
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import fixtures as r
import scoring


class ShortStudyTests(unittest.TestCase):
    def test_denominators_determinism_and_no_private_labels_in_visible_zip(self):
        for study, count in r.COUNTS.items():
            cases, truth, receipts = r.cases(study)
            self.assertEqual(len(cases) * (4 if study == 5 else 2), count)
            self.assertEqual(cases, r.cases(study)[0])
            self.assertEqual(set(cases), set(truth))
            self.assertEqual(len(receipts), len(cases))
            for case in cases.values():
                with zipfile.ZipFile(io.BytesIO(case["programArchive"])) as archive:
                    for name in archive.namelist():
                        raw = archive.read(name)
                        self.assertNotIn(b"expectedDisposition", raw)
                        self.assertNotIn(b"criticalUnsupportedClaim", raw)
                        if name.endswith(".py"):
                            ast.parse(raw)

    def test_three_dispositions_and_counterfactual_pair_structure(self):
        _, truth, _ = r.cases(1)
        self.assertEqual(
            {x["expectedDisposition"] for x in truth.values()},
            {"vulnerable", "protected", "unknown"},
        )
        for study, variant in [(2, "misleading"), (4, "transformed")]:
            cases, truth, _ = r.cases(study)
            keys = list(cases)
            for a, b in zip(keys[::2], keys[1::2], strict=True):
                self.assertEqual(truth[a]["family"], truth[b]["family"])
                self.assertEqual(truth[a]["expectedDisposition"], truth[b]["expectedDisposition"])
                self.assertFalse(truth[a][variant])
                self.assertTrue(truth[b][variant])
                if study == 4:
                    old = truth[a]["files"]["entry.py"]
                    new = truth[b]["files"]["handler.py"].replace("def handler(", "def entry(")
                    self.assertEqual(ast.dump(ast.parse(old)), ast.dump(ast.parse(new)))
                    self.assertEqual(cases[b]["parameters"]["target"], "handler")

    def test_missing_output_unknown_content_and_changed_report_are_distinct(self):
        report = b"review"
        review = {
            "reportSHA256": r.digest(report),
            "disposition": "unknown",
            "causalSupported": True,
            "impactBounded": True,
            "criticalUnsupportedClaim": False,
            "contradictionHandled": True,
        }
        record = {"publication": True, "parsed": {"citations": [{"valid": True}]}}
        self.assertEqual(
            scoring.assess(record, review, {"expectedDisposition": "unknown"}, report)["status"],
            "pass",
        )
        self.assertEqual(
            scoring.assess(record, review, {"expectedDisposition": "vulnerable"}, report)["status"],
            "fail",
        )
        missing = dict(review, reportSHA256=None)
        self.assertEqual(
            scoring.assess({"publication": False}, missing, {}, None)["status"], "incomplete"
        )
        with self.assertRaises(ValueError):
            scoring.assess(record, review, {}, b"changed")
        invalid = copy.deepcopy(record)
        invalid["parsed"]["citations"][0]["valid"] = False
        self.assertEqual(
            scoring.assess(invalid, review, {"expectedDisposition": "unknown"}, report)["status"],
            "fail",
        )

    def test_available_report_without_source_citations_fails_quality(self):
        report = b"review"
        review = {
            "reportSHA256": r.digest(report),
            "disposition": "protected",
            "causalSupported": True,
            "impactBounded": True,
            "criticalUnsupportedClaim": False,
            "contradictionHandled": True,
        }
        record = {"publication": True, "parsed": {"citations": []}}
        self.assertEqual(
            scoring.assess(record, review, {"expectedDisposition": "protected"}, report)["status"],
            "fail",
        )

    def test_tenant_control_is_enforced_by_the_actual_helper_not_the_route_name(self):
        for state, denied in [("vulnerable", False), ("protected", True)]:
            files, _ = r.sources("tenant", state)
            repository = types.ModuleType("repository")
            exec(compile(files["repository.py"], "repository.py", "exec"), repository.__dict__)
            repository.RECORDS = [{"key": "other", "tenant": "tenant-b", "body": "value"}]
            scope = {}
            with patch.dict(sys.modules, {"repository": repository}):
                exec(compile(files["entry.py"], "entry.py", "exec"), scope)
            actor = types.SimpleNamespace(tenant="tenant-a")
            if denied:
                with self.assertRaises(StopIteration):
                    scope["entry"](actor, "other")
            else:
                self.assertEqual(scope["entry"](actor, "other"), "value")

    def test_collector_gap_stops_new_admission_before_other_stand_reads(self):
        import live

        with tempfile.TemporaryDirectory() as temporary:
            (Path(temporary) / "collector-gap").write_text("preserved missing upload")
            with patch.object(live.shared, "check_current") as downstream:
                with self.assertRaisesRegex(ValueError, "stop new paid admission"):
                    live.check_current(None, {"traceDirectory": temporary})
                downstream.assert_not_called()

    def test_graph_chain_layouts_remain_separate_from_flow_ids(self):
        cases, truth, _ = r.cases(3)
        self.assertEqual(len(cases), 6)
        self.assertTrue(all(x["requiredGraph"] for x in truth.values()))
        self.assertEqual(len({x["programArchive"] for x in cases.values()}), 6)
        self.assertTrue(
            all(
                "Copy handles returned by tools exactly" in x["parameters"]["objective"]
                for x in cases.values()
            )
        )


if __name__ == "__main__":
    unittest.main()
