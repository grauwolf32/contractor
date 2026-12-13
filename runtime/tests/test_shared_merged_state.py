"""The Server's merged artifact must decode as canonical Runtime workspace state."""

import json
from pathlib import Path

from contractor_runtime.projectfs.config import WorkspaceLimits
from contractor_runtime.projectfs.overlay import decode_workspace_state
from contractor_runtime.projectfs.storage import ManagedWorkspaceTree


def test_shared_merged_state() -> None:
    path = Path(__file__).parents[2] / "api" / "testdata" / "workspace-merged-state.json"
    fixture = json.loads(path.read_text(encoding="utf-8"))
    source = ManagedWorkspaceTree(directories={"src"}, text_files=fixture["base"])
    limits = WorkspaceLimits(100, 10000, 10000, 4096)
    left, right, merged = (
        decode_workspace_state(fixture[name].encode(), source, limits)
        for name in ("left", "right", "merged")
    )
    assert merged.directories == right.directories
    assert merged.text_files == {
        **right.text_files,
        "src/document": left.text_files["src/document"],
    }
