import io
from pathlib import Path
import tempfile
import unittest
import zipfile

from fixtures import source_snapshot


class SourceBoundaryTests(unittest.TestCase):
    def test_exact_reproducible_code_without_oracle_or_spoiler(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            root = project / "source"
            root.mkdir()
            (root / "service.py").write_bytes(b"def read(value):\n    return value\n")
            (root / "README.md").write_text("PRIVATE expected flaws")
            (root / "test_service.py").write_text("PRIVATE test assertions")
            (root / "ground-truth").mkdir()
            (root / "ground-truth/expected.json").write_text("PRIVATE oracle")
            (project / "secrets.yaml").write_text("PRIVATE sibling")
            before, inventory = source_snapshot(root)
            after, again = source_snapshot(root)
            self.assertEqual(before, after)
            self.assertEqual(inventory, again)
            with zipfile.ZipFile(io.BytesIO(before)) as archive:
                self.assertEqual(archive.namelist(), ["service.py"])
                self.assertEqual(archive.read("service.py"), (root / "service.py").read_bytes())
            self.assertNotIn(b"PRIVATE", before)
            (root / "service.py").write_text("changed implementation\n")
            self.assertNotEqual(source_snapshot(root)[1]["sha256"], inventory["sha256"])

    def test_symlink_cannot_escape_source_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "code.py").symlink_to("/etc/hosts")
            with self.assertRaisesRegex(ValueError, "symlink"):
                source_snapshot(root)

    def test_dependency_lock_filter_does_not_remove_implementation_guards(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("clock.py", "unlock.ts", "expected_response.py", "seed.ts"):
                (root / name).write_text("# implementation\n")
            (root / "package-lock.json").write_text("{}")
            raw, _ = source_snapshot(root)
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                self.assertEqual(set(archive.namelist()), {"clock.py", "unlock.ts", "expected_response.py", "seed.ts"})

    def test_bounds_apply_to_the_actual_selected_work(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "large.py").write_bytes(b"x" * ((2 << 20) + 1))
            with self.assertRaisesRegex(ValueError, "bounds"):
                source_snapshot(root)

    def test_empty_snapshot_is_not_a_valid_project(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "No reviewable"):
                source_snapshot(directory)
