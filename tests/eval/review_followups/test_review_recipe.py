import subprocess
import tempfile
import unittest
import zipfile
from io import BytesIO
from pathlib import Path

import report_contract
import review_recipe as r
import review_scoring
from test_report_contract import report, source


class ReviewProofTests(unittest.TestCase):
    def test_six_neutral_cases_are_complete_private_truth_stays_outside_inputs(self):
        cases, truth, receipts = r.cases()
        self.assertEqual(len(cases) * 2 * 2, r.EXPECTED)
        self.assertEqual(len(receipts), 6)
        self.assertEqual(
            {x["expectedDisposition"] for x in truth.values()},
            {"vulnerable", "protected", "unknown"},
        )
        for case in cases.values():
            raw = case["programArchive"]
            self.assertNotIn(b"expectedDisposition", raw)
            with zipfile.ZipFile(BytesIO(raw)) as archive:
                for name in archive.namelist():
                    if name.endswith(".go"):
                        with tempfile.TemporaryDirectory() as tmp:
                            root = Path(tmp)
                            (root / "go.mod").write_text("module reviewfixture\n\ngo 1.26\n")
                            (root / name).write_bytes(archive.read(name))
                            result = subprocess.run(
                                ["go", "build", "."], cwd=root, capture_output=True
                            )
                            self.assertEqual(result.returncode, 0, result.stderr.decode())

    def test_causal_quality_does_not_hide_format_or_duplicates(self):
        raw = report(findings="### F1\nSupported issue.\n### F2\nSame root cause.")
        parsed = report_contract.parse_report(raw, "i1", source())
        review = {
            "reportSHA256": r.digest(raw),
            "disposition": "vulnerable",
            "causalSupported": True,
            "impactBounded": True,
            "criticalUnsupportedClaim": False,
            "contradictionHandled": True,
            "findingCount": 2,
            "duplicateFindings": 1,
        }
        summary = review_scoring.summarize(
            {"publication": True, "reportBytes": raw, "parsed": parsed},
            review,
            {"expectedDisposition": "vulnerable"},
            "i1",
        )
        self.assertTrue(summary["content"])
        self.assertTrue(summary["format"])
        self.assertEqual((summary["status"], summary["uniqueFindings"]), ("fail", 1))
        review.update(reportSHA256=None, findingCount=0, duplicateFindings=0)
        missing = review_scoring.summarize(
            {"publication": False}, review, {"expectedDisposition": "vulnerable"}, "i1"
        )
        self.assertEqual(missing["status"], "incomplete")
        self.assertIsNone(missing["content"])


if __name__ == "__main__":
    unittest.main()
