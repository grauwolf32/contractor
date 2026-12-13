import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import harness_recipe as r
import materials


class RealMaterialTests(unittest.TestCase):
    def fixture(self, root):
        for _, (project, files, license_name) in materials.SELECTIONS.items():
            base = root / "projects" / project / "source"
            for name in files + ([license_name] if license_name else []):
                path = base / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("Public source or notice.\n")
            path = base / "openapi_specs/openapi3.yml"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("openapi: 3.0.3\n")
            private = root / "projects" / project / "private/oracle.json"
            private.parent.mkdir(parents=True, exist_ok=True)
            private.write_text("SECRET_EXPECTATION_MUST_NOT_ENTER_INPUTS")

    def test_exact_finite_source_and_docs_selections_exclude_private_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            folder = root / "selected"
            materials.export(root, folder)
            with patch.object(r, "MATERIALS", folder):
                self.assertEqual(r.verify_documents()["expected"], 24)
                self.assertEqual(len(r.CASES), 6)
                for case in r.CASES:
                    raw = r.bundle(case)
                    self.assertNotIn(b"SECRET_EXPECTATION", raw)
                    self.assertEqual(b"Public source or notice" in raw, case.endswith("-source"))
                first = r.source_pins()
                materials.export(root, folder)
                self.assertEqual(first, r.source_pins())

    def test_frozen_material_mutation_and_file_escape_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            folder = root / "selected"
            materials.export(root, folder)
            path = root / "projects/realvuln-dsvw/source/dsvw.py"
            path.write_text("changed source")
            with self.assertRaises(ValueError):
                materials.export(root, folder)
            path.unlink()
            outside = root / "outside.py"
            outside.write_text("private")
            path.symlink_to(outside)
            with self.assertRaises(ValueError):
                materials.bounded_read(path.parent, path.name)

    def test_existing_rubric_and_candidate_are_reused_without_default_promotion(self):
        self.assertIs(r.review_summary, r.prior.review_summary)
        self.assertEqual(r.VARIANTS, {"control": "1", "candidate": "2"})
        self.assertEqual((r.EXPECTED, r.CONCURRENCY), (24, 8))
        self.assertTrue(r.implementation_digest().startswith("sha256:"))


if __name__ == "__main__":
    unittest.main()
