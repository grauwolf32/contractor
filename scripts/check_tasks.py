"""Contractor task check and backlog entry point used by make lint and tasks-backlog."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "tasks"
sys.path.insert(0, str(ROOT / ".agents/skills/manage-project-tasks/scripts"))

from coordination import writing
from task_rules import VERSIONED, Invalid, load, validate as validate_tracker
from task_views import backlog, previous, publish
from versioned_tasks import Policy, Record, render_backlog, validate, validate_templates

# Keep the pure record checks available to existing callers and unit tests.
__all__ = ["Policy", "Record", "render_backlog", "validate", "validate_templates"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-backlog", action="store_true")
    args = parser.parse_args()
    try:
        with writing(TASKS):
            if load(TASKS / "index.yml").get("tracker_format") != VERSIONED:
                raise Invalid("index.yml: expected versioned-tasks-v1")
            old = previous(TASKS)
            items = validate_tracker(TASKS)
            if args.write_backlog:
                publish(TASKS, items, old)
                print("wrote tasks/BACKLOG.md")
            elif old != backlog(TASKS, items):
                raise Invalid("BACKLOG.md: stale, run make tasks-backlog")
    except (ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(f"{len(items)} task records are consistent")
    return 0


if __name__ == "__main__":
    sys.exit(main())
