import io
import json
import unittest
import zipfile

from fixtures import CASES, checklist, document, source_archive


class ChecklistFixtures(unittest.TestCase):
    def test_exact_sources_exclude_policy_and_private_expectations(self):
        for case in CASES:
            raw = source_archive(case)
            self.assertEqual(raw, source_archive(case))
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                self.assertEqual(set(archive.namelist()), {case + ".py", "README.md"})
                self.assertNotIn(document(case), raw)
            self.assertLess(len(raw), 65536)

    def test_fixed_denominator_and_passive_scope(self):
        for case in CASES:
            value = json.loads(checklist(case))
            self.assertEqual(len(value["items"]), 6)
            self.assertEqual(len({x["key"] for x in value["items"]}), 6)
            for item in value["items"]:
                self.assertEqual(item["allowed_methods"], ["static"])
                self.assertNotIn("expected", item)
            self.assertEqual(json.loads(document(case))["openapi"], "3.0.3")
