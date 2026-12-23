"""Check shipped agent guidance, including indirect consumers of pinned versions."""

import argparse
import json
import re
from pathlib import Path

import yaml

REMOVED = re.compile(
    r"\breadCursor\b|task/returned cursor|\bread_(?:artifact|input)\s*\([^)]*?\b(?:cursor|revision)\s*=",
    re.I,
)


def manifests(root, kind):
    for path in sorted((root / kind).glob("*.yaml")):
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        meta = document["metadata"]
        yield f"{meta['name']}@{meta['version']}", document["spec"]


def check(root, history):
    historical = set(history["templates"]) | set(history["historical"])
    errors = []
    exempt_paths = set()
    templates = dict(manifests(root, "agent-templates"))
    for name, spec in templates.items():
        ref = spec.get("instructions", {}).get("ref")
        if not ref:
            continue
        if name in historical:
            exempt_paths.add(root / ref)
        elif REMOVED.search((root / ref).read_text(encoding="utf-8")):
            errors.append(name)
    for folder in ("instructions", "skills"):
        for path in (root / folder).rglob("*.md"):
            if path not in exempt_paths and REMOVED.search(path.read_text(encoding="utf-8")):
                errors.append(str(path.relative_to(root)))
    workflows = dict(manifests(root, "workflows"))
    for name, spec in workflows.items():
        if name in history["workflows"]:
            continue
        for key, stage in spec["stages"].items():
            ref = stage.get("instructions", {}).get("ref")
            if ref and root / ref in exempt_paths:
                errors.append(f"{name}/{key}")
            for role in stage.get("agents", {}).values():
                if role["template"] in historical:
                    errors.append(f"{name}/{key} uses {role['template']}")
        for action in spec.get("actions", {}).values():
            if action.get("agent") in historical or action.get("workflow") in history["workflows"]:
                errors.append(f"{name} action")
    for group, records in (("templates", templates), ("workflows", workflows)):
        for old, new in history[group].items():
            if old in records and new not in records:
                errors.append(f"{old} missing successor {new}")
    return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    pinned = json.loads(Path(__file__).with_name("agent_instruction_successors.json").read_text())
    violations = check(parser.parse_args().root, pinned)
    if violations:
        raise SystemExit("Obsolete artifact-reader guidance in " + ", ".join(violations))
    print("Agent instructions, Skill references and Workflow successors checked.")
