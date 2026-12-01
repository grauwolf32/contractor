import io
import unittest
import zipfile
from pathlib import Path

from contractor_runtime.agent_skills.package import validate_package


class SelectedSkillPackageTests(unittest.TestCase):
    def test_selected_package_validates_through_runtime_owner_without_extra_capabilities(self):
        root = Path(__file__).resolve().parents[3] / "configs/skills/source-review-evidence"
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(root.rglob("*")):
                if path.is_file():
                    info = zipfile.ZipInfo(path.relative_to(root).as_posix())
                    info.external_attr = 0o100644 << 16
                    info.compress_type = zipfile.ZIP_DEFLATED
                    archive.writestr(info, path.read_bytes())
        package = validate_package(output.getvalue(), expected_name="source-review-evidence")
        self.assertEqual(package.manifest.name, "source-review-evidence")
        self.assertEqual([member.path for member in package.members], ["SKILL.md"])
        self.assertEqual(package.resources, ())
        self.assertLess(package.expanded_bytes, 8192)


if __name__ == "__main__":
    unittest.main()
