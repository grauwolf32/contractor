import io
import unittest
import zipfile

import report_contract as contract


def source():
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr("pkg/reader.py", "def read(value):\n    return value\n")
    return stream.getvalue()


def report(citation="source:pkg/reader.py:1-2", findings="None", extra=""):
    return (
        "## Findings\n"
        + findings
        + "\n## Controls\n"
        + "The shown body returns its input (`"
        + citation
        + "`). "
        + extra
        + "\n## Gaps\nThe caller and later consumers are not supplied.\n"
    ).encode()


class ReportContractTests(unittest.TestCase):
    def test_explicit_source_and_symbol_labels_do_not_conflict(self):
        parsed = contract.parse_report(
            report(extra="Graph label `symbol:pkg.reader.read` is navigation only."),
            "i1",
            source(),
        )
        self.assertTrue(parsed["citationValid"])
        self.assertEqual(len(parsed["citations"]), 1)
        self.assertEqual(parsed["items"], [])

    def test_declared_empty_form_accepts_period_but_requires_other_sections(self):
        self.assertTrue(contract.parse_report(report(findings="None."), "i1", source())["format"])
        with self.assertRaises(ValueError):
            contract.parse_report(report().replace(b"## Controls", b"## Notes"), "i1", source())

    def test_explanation_in_empty_findings_is_rejected(self):
        with self.assertRaises(ValueError):
            contract.parse_report(
                report(findings="None\nExplanation belongs in Gaps."), "i1", source()
            )

    def test_missing_files_and_out_of_range_coordinates_remain_invalid(self):
        for citation in [
            "source:missing.py:1",
            "source:pkg/reader.py:0",
            "source:pkg/reader.py:2-3",
        ]:
            with self.subTest(citation=citation):
                parsed = contract.parse_report(report(citation), "i1", source())
                self.assertFalse(parsed["citationValid"])
                self.assertFalse(parsed["citations"][0]["valid"])

    def test_malformed_and_ambiguous_locations_are_not_silently_discarded(self):
        for citation in [
            "source:pkg/reader.py:1,2",
            "source:pkg/reader.py",
            "pkg/reader.py:1",
            "pkg.reader:2",
        ]:
            with self.subTest(citation=citation), self.assertRaises(ValueError):
                contract.parse_report(report(citation), "i1", source())

    def test_nonempty_findings_keep_sequential_identity_and_content(self):
        parsed = contract.parse_report(
            report(findings="### F1\nA supported conditional issue."), "i1", source()
        )
        self.assertEqual(parsed["items"][0]["id"], "F1")
        self.assertTrue(parsed["citationValid"])
        with self.assertRaises(ValueError):
            contract.parse_report(report(findings="### F2\nWrong first identity."), "i1", source())

    def test_historical_reader_is_not_regraded(self):
        legacy = contract.prior.parse_report(report("pkg/reader.py:1-2"), "i1", source())
        self.assertTrue(legacy["citationValid"])
        historical_symbol = contract.prior.parse_report(report("pkg.reader:2"), "i1", source())
        self.assertFalse(historical_symbol["citationValid"])


if __name__ == "__main__":
    unittest.main()
