import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import study_configs as configs
import study_recipe as r
import study_scoring as scoring

from contractor_runtime.projectfs.overlay import _workspace_diff, encode_workspace_state
from contractor_runtime.projectfs.storage import ManagedWorkspaceTree


class ProtocolTests(unittest.TestCase):
    def test_contrast_is_exact_and_control_cannot_read_hidden_bundle(self):
        defs = configs.definitions({"model": "same-model"})
        graph = copy.deepcopy(defs["agent-templates/eval_i1_graph.yaml"]["spec"])
        shallow = defs["agent-templates/eval_i1_shallow.yaml"]["spec"]
        self.assertEqual(graph["toolsets"][1]["tools"], r.SHALLOW + r.GRAPH)
        graph["toolsets"][1]["tools"] = r.SHALLOW
        self.assertEqual(graph, shallow)
        plain = copy.deepcopy(defs["workflows/eval_m1_source.yaml"]["spec"])
        annotated = defs["workflows/eval_m1_annotations.yaml"]["spec"]
        self.assertEqual(
            plain["stages"]["review"]["context"]["workspace"]["sources"],
            [{"artifact": "source", "target": ""}],
        )
        plain["stages"]["review"]["context"]["workspace"]["sources"][0]["artifact"] = (
            "annotated_source"
        )
        self.assertEqual(plain, annotated)
        tools = defs["agent-templates/eval_m1_verifier.yaml"]["spec"]["toolsets"]
        self.assertEqual(
            [x["ref"] for x in tools],
            ["filesystem@1", "code-analysis@1", "text-artifacts@1"],
        )
        self.assertEqual(tools[0]["tools"], ["ls", "glob", "read_file", "grep"])
        self.assertEqual(tools[2]["tools"], ["write_report"])
        self.assertEqual(plain["stageTimeoutSeconds"], 3600)
        self.assertEqual(defs["model-policies/eval_i1_m1.yaml"]["spec"], {"model": "same-model"})

    def test_all_twelve_producers_retained_with_original_program_and_wrong_tags(self):
        source = ManagedWorkspaceTree(text_files={"a.py": "def handle(q):\n    return q\n"})
        original = r.zip_tree({"a.py": source.text_files["a.py"].encode()})
        base = {
            key: {
                "archive": original,
                "parameters": {
                    "target": "GET:/x",
                    "objective": "old",
                    "context": "source",
                },
                "pin": {"sourceSHA256": r.digest(original), "expected": []},
            }
            for key in r.CLAIMS
        }
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "members").mkdir()
            (folder / "manifest.json").write_text(
                json.dumps({"sourcePins": {key: value["pin"] for key, value in base.items()}})
            )
            for key in r.CLAIMS:
                for sample in range(1, 4):
                    mid = key + str(sample)
                    row = {
                        "member": {
                            "memberId": mid,
                            "variantId": "candidate",
                            "caseId": key,
                            "sample": sample,
                        },
                        "publication": True,
                        "run": {
                            "runId": "run-" + mid,
                            "outputs": {"workspace_diff": {"revision": "1"}},
                        },
                        "resultReceipt": {"recordSha256": "sha256:result"},
                        "cost": {"amount": "1"},
                        "nativeRow": {"usage": {}},
                        "structural": {"structural": sample != 1},
                    }
                    (folder / "members" / (mid + ".json")).write_text(json.dumps(row))
                    destination = folder / "artifacts" / mid
                    destination.mkdir(parents=True)
                    after = source.clone()
                    after.text_files["a.py"] = (
                        "# @trace target=GET:/wrong\n" + source.text_files["a.py"]
                    )
                    (destination / "workspace_state").write_bytes(
                        encode_workspace_state(source, after)
                    )
                    (destination / "workspace_diff").write_bytes(
                        _workspace_diff(source, after, "", 1 << 20, 0).text.encode()
                    )
            with patch.object(r, "base_cases", return_value=base):
                cases, truth, producers = r.materials("m1", Path(tmp), folder)
                self.assertEqual((len(cases), len(truth), len(producers)), (12, 12, 12))
                self.assertEqual(sum(not p["priorStructuralPass"] for p in producers), 4)
                json.dumps(truth)  # Private oracle is serializable, and absent from visible text.
                for value in cases.values():
                    plain = r.annotation_scorer.source_tree(value["inputs"]["source"][1]).text_files
                    annotated = r.annotation_scorer.source_tree(
                        value["inputs"]["annotated_source"][1]
                    ).text_files
                    self.assertEqual(plain["a.py"], source.text_files["a.py"])
                    self.assertEqual(set(annotated) - set(plain), {"research-support/trace.diff"})
                    self.assertEqual({k: v for k, v in annotated.items() if k in plain}, plain)
                    self.assertIn("GET:/wrong", annotated["research-support/trace.diff"])
                    self.assertNotIn('supported":', plain["research-support/claims.md"])
                    self.assertEqual(value["programArchive"], original)
                (folder / "members" / (next(iter(r.CLAIMS)) + "1.json")).unlink()
                with self.assertRaisesRegex(ValueError, "complete fixed producer"):
                    r.materials("m1", Path(tmp), folder)


class SourceScoringTests(unittest.TestCase):
    def setUp(self):
        self.source = r.zip_tree({"a.py": b"def handle(q):\n    return q\n"})

    def label(self, item, **overrides):
        value = {
            "itemSHA256": item["sha256"],
            "grounded": True,
            "onPath": True,
            "causalSupported": True,
            "impactBounded": True,
            "criticalUnsupported": False,
            "reason": "Shown source property.",
        }
        value.update(overrides)
        return value

    def test_two_claims_and_wrong_verdict_not_credited(self):
        raw = (
            b"## C1\nVerdict: supported\nEvidence: `a.py:1-2`.\nReasoning: va"
            b"lue is returned.\nLimitations: passive.\n## C2\nVerdict: refute"
            b"d\nEvidence: `a.py:1`.\nReasoning: no guard.\nLimitations: pass"
            b"ive.\n"
        )
        parsed = scoring.parse_report(raw, "m1", self.source)
        record = {"publication": True, "parsed": parsed}
        review = {
            "labels": [self.label(item, reasoningCorrect=True) for item in parsed["items"]],
            "wholeReportCriticalUnsupported": False,
            "reason": "Source verified.",
        }
        truth = {
            "claims": [
                {"id": "C1", "supported": True},
                {"id": "C2", "supported": False},
            ]
        }
        self.assertEqual(scoring.summarize(record, review, truth, "m1")["status"], "pass")
        wrong = copy.deepcopy(truth)
        wrong["claims"][0]["supported"] = False
        self.assertEqual(scoring.summarize(record, review, wrong, "m1")["correctClaims"], 1)
        review["labels"][0]["reasoningCorrect"] = 1
        with self.assertRaises(ValueError):
            scoring.summarize(record, review, truth, "m1")
        with self.assertRaises(ValueError):
            scoring.parse_report(raw.replace(b"## C2", b"## C1"), "m1", self.source)
        out = scoring.parse_report(raw.replace(b"`a.py:1-2`", b"`a.py:1-999`"), "m1", self.source)
        self.assertFalse(out["citationValid"])
        out = scoring.parse_report(
            raw.replace(b"`a.py:1-2`", b"`research-support/trace.diff:1`"),
            "m1",
            self.source,
        )
        self.assertFalse(out["items"][0]["hasCitation"])

    def test_review_requires_source_judgment_not_expected_keyword(self):
        raw = (
            b"## Findings\n### F1\nA bounded source claim `a.py:1-2`.\n## Con"
            b"trols\nNone.\n## Gaps\nNo execution.\n"
        )
        parsed = scoring.parse_report(raw, "i1", self.source)
        titled = scoring.parse_report(
            raw.replace(b"### F1", "### F1 — source property".encode()), "i1", self.source
        )
        self.assertEqual(titled["items"][0]["id"], "F1")
        record = {"publication": True, "parsed": parsed}
        review = {
            "labels": [self.label(parsed["items"][0], matchedExpected=True)],
            "negativeControlCorrect": False,
            "wholeReportCriticalUnsupported": False,
            "reason": "Source adjudicated.",
        }
        truth = {"risk": "expected-risk"}
        self.assertEqual(scoring.summarize(record, review, truth, "i1")["status"], "pass")
        review["labels"][0]["causalSupported"] = False
        self.assertEqual(scoring.summarize(record, review, truth, "i1")["status"], "fail")
        review["labels"][0]["itemSHA256"] = "sha256:drift"
        with self.assertRaises(ValueError):
            scoring.summarize(record, review, truth, "i1")
        with self.assertRaises(ValueError):
            scoring.parse_report(raw.replace(b"### F1", b"### F7"), "i1", self.source)

    def test_negative_control_and_missing_report_stay_separate(self):
        parsed = scoring.parse_report(
            b"## Findings\nNone\n## Controls\nValue returned `a.py:1-2`.\n## Gaps\nPassive.\n",
            "i1",
            self.source,
        )
        review = {
            "labels": [],
            "negativeControlCorrect": True,
            "wholeReportCriticalUnsupported": False,
            "reason": "No raw SQL on shown path.",
        }
        self.assertEqual(
            scoring.summarize(
                {"publication": True, "parsed": parsed}, review, {"risk": None}, "i1"
            )["status"],
            "pass",
        )
        self.assertEqual(
            scoring.summarize({"publication": False, "parsed": None}, review, {"risk": None}, "i1")[
                "status"
            ],
            "fail",
        )


if __name__ == "__main__":
    unittest.main()
