import tempfile
import unittest
from pathlib import Path

from check_agent_instructions import check


class ReaderGuidance(unittest.TestCase):
    def test_rejects_removed_selectors_in_new_guidance_and_consumers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("agent-templates", "workflows", "skills/example", "instructions"):
                (root / name).mkdir(parents=True)
            (root / "instructions/old.md").write_text("Use readCursor")
            (root / "instructions/new.md").write_text("Use read_input(name=source)")
            (root / "skills/example/SKILL.md").write_text("read_artifact( cursor = value)")
            (root / "agent-templates/old.yaml").write_text(
                "metadata: {name: old, version: 1}\nspec: {instructions: {ref: instructions/old.md}}"
            )
            (root / "workflows/a.yaml").write_text(
                "metadata: {name: task, version: 1}\nspec:\n  stages:\n    read:\n"
                "      agents: {role: {template: old@1}}"
            )
            history = {"templates": {}, "historical": ["old@1"], "workflows": {}}
            self.assertEqual(check(root, history), ["skills/example/SKILL.md", "task@1/read uses old@1"])
            (root / "skills/example/SKILL.md").write_text("list_artifacts(cursor=nextCursor)")
            self.assertEqual(check(root, history), ["task@1/read uses old@1"])
