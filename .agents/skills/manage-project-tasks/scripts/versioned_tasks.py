"""Native validation and generated backlog for versioned-tasks-v1."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MARKER = "# Backlog\n\nGenerated from the task files by `make tasks-backlog`; do not edit by hand."
DONE = "done"
FINISHED = frozenset({"completed", "archived"})
KINDS = frozenset({"feature", "defect", "chore"})
TASK_ID = re.compile(r"(?:MVP|V[0-9]+)-[0-9]{3}[A-Z]?")
COMMIT = re.compile(r"^[0-9a-f]{40}$")
REQUIRED = (
    "schema_version",
    "id",
    "title",
    "milestone",
    "epic",
    "kind",
    "priority",
    "status",
    "depends_on",
    "goal",
    "context",
    "scope",
    "acceptance_criteria",
    "tests",
)


@dataclass(frozen=True)
class Record:
    path: str  # relative to tasks/, e.g. "done/v1-001-cancellation-abort.yml"
    data: Any


@dataclass(frozen=True)
class Policy:
    statuses: frozenset[str]
    priorities: frozenset[str]
    exit_tasks: Mapping[str, str]  # milestone id -> exit task id
    epics: frozenset[str] = frozenset()
    epic_titles: Mapping[str, str] = field(default_factory=dict)  # in tasks/epics.yml order


def validate(records: Iterable[Record], policy: Policy) -> list[str]:
    errors: list[str] = []
    by_id: dict[str, Record] = {}
    records = list(records)
    for record in records:
        data = record.data
        if not isinstance(data, dict):
            errors.append(f"{record.path}: task file is not a mapping")
            continue
        missing = [key for key in REQUIRED if key not in data]
        if missing:
            errors.append(f"{record.path}: missing {', '.join(missing)}")
        task_id = data.get("id")
        if not isinstance(task_id, str) or not TASK_ID.fullmatch(task_id):
            errors.append(f"{record.path}: invalid id {task_id!r}")
            continue
        name = record.path.rsplit("/", 1)[-1]
        if not name.startswith(task_id.lower() + "-"):
            errors.append(f"{record.path}: file name does not start with {task_id.lower()}-")
        if task_id in by_id:
            errors.append(f"{record.path}: duplicate id {task_id} (also {by_id[task_id].path})")
            continue
        by_id[task_id] = record

        status = data.get("status")
        if not isinstance(status, str) or status not in policy.statuses:
            errors.append(f"{record.path}: status {status!r} is not declared")
        if "epic" in data and (not isinstance(data["epic"], str) or data["epic"] not in policy.epics):
            errors.append(f"{record.path}: epic {data['epic']!r} is not declared in tasks/epics.yml")
        if "kind" in data and (not isinstance(data["kind"], str) or data["kind"] not in KINDS):
            errors.append(f"{record.path}: kind {data['kind']!r} is not one of {', '.join(sorted(KINDS))}")
        priority = data.get("priority")
        if not isinstance(priority, str) or priority not in policy.priorities:
            errors.append(f"{record.path}: priority {priority!r} is not declared")
        finished = isinstance(status, str) and status in FINISHED
        in_done = record.path.startswith(DONE + "/")
        if finished and not in_done:
            errors.append(f"{record.path}: {status} task belongs in tasks/{DONE}/")
        if in_done and not finished:
            errors.append(f"{record.path}: {status} task belongs in tasks/, not tasks/{DONE}/")
        if status == "completed" and not (isinstance(data.get("implementation_commit"), str)
                                          and COMMIT.fullmatch(data["implementation_commit"])):
            errors.append(f"{record.path}: completed task needs a full implementation_commit")

    for record in records:
        data = record.data
        if not isinstance(data, dict):
            continue
        dependencies = data.get("depends_on")
        if not isinstance(dependencies, list):
            errors.append(f"{record.path}: depends_on must be a list")
            continue
        for dependency in dependencies:
            if not isinstance(dependency, str) or dependency not in by_id:
                errors.append(f"{record.path}: depends_on unknown task {dependency}")
        introducer = data.get("introduced_by")
        if introducer is not None and (not isinstance(introducer, str) or introducer not in by_id or introducer == data.get("id")):
            errors.append(f"{record.path}: introduced_by {introducer!r} must name another existing task")

    for milestone, exit_task in sorted(policy.exit_tasks.items()):
        if exit_task not in by_id:
            errors.append(f"tasks/index.yml: milestone {milestone} exit_task {exit_task} has no task file")
    return errors


def _order(task_id: str) -> tuple[int, int, str]:
    prefix, number = task_id.split("-")
    version = 0 if prefix == "MVP" else int(prefix[1:])
    return version, int(number[:3]), number[3:]


def _cell(value: Any) -> str:
    return " ".join(str(value).split()).replace("|", "\\|")


def _link(record: Record) -> str:
    return f"[{record.data['id']}]({record.path})"


def render_backlog(records: Iterable[Record], policy: Policy) -> str:
    """Render tasks/BACKLOG.md from the task records."""
    tasks = sorted(
        (r for r in records if isinstance(r.data, dict)), key=lambda r: _order(r.data["id"])
    )
    by_id = {r.data["id"]: r.data for r in tasks}
    by_status: dict[str, list[Record]] = {}
    for record in tasks:
        by_status.setdefault(record.data["status"], []).append(record)
    count = {status: len(items) for status, items in by_status.items()}
    open_total = sum(count.get(s, 0) for s in ("in_progress", "pending", "partial", "deferred"))
    lines = [
        MARKER,
        "`make lint` fails when this file is stale. New tasks start from",
        "[templates/](templates/); the task policy is in [index.yml](index.yml) and",
        "the epics are in [epics.yml](epics.yml).",
        "",
        f"{open_total} open tasks: {count.get('in_progress', 0)} in progress, "
        f"{count.get('pending', 0)} pending, {count.get('partial', 0)} partial, "
        f"{count.get('deferred', 0)} deferred. "
        f"{count.get('completed', 0) + count.get('archived', 0)} finished: "
        f"{count.get('completed', 0)} completed, {count.get('archived', 0)} archived.",
        "",
        "## In progress",
        "",
        "| Task | Epic | Kind | Priority | Title |",
        "| --- | --- | --- | --- | --- |",
    ]
    for r in by_status.get("in_progress", []):
        d = r.data
        lines.append(
            f"| {_link(r)} | {d['epic']} | {d['kind']} | {d['priority']} | {_cell(d['title'])} |"
        )
    lines += ["", "## Pending"]
    pending = by_status.get("pending", [])
    for epic, title in policy.epic_titles.items():
        rows = [r for r in pending if r.data["epic"] == epic]
        if not rows:
            continue
        lines += [
            "",
            f"### {title} (`{epic}`)",
            "",
            "| Task | Kind | Priority | Waiting for | Title |",
            "| --- | --- | --- | --- | --- |",
        ]
        for r in rows:
            d = r.data
            waiting = [
                dep
                for dep in d.get("depends_on") or []
                if by_id.get(dep, {}).get("status") != "completed"
            ]
            lines.append(
                f"| {_link(r)} | {d['kind']} | {d['priority']} | "
                f"{', '.join(waiting) or '—'} | {_cell(d['title'])} |"
            )
    if by_status.get("partial"):
        lines += [
            "",
            "## Partial (non-blocking)",
            "",
            "Accepted partial delivery; remaining gaps are recorded in each task.",
            "",
            "| Task | Epic | Kind | Priority | Title |",
            "| --- | --- | --- | --- | --- |",
        ]
        for r in by_status["partial"]:
            d = r.data
            lines.append(
                f"| {_link(r)} | {d['epic']} | {d['kind']} | {d['priority']} | {_cell(d['title'])} |"
            )
    lines += [
        "",
        "## Deferred",
        "",
        "| Task | Epic | Since | Reactivate when |",
        "| --- | --- | --- | --- |",
    ]
    for r in by_status.get("deferred", []):
        deferral = r.data.get("deferral") or {}
        lines.append(
            f"| {_link(r)} | {r.data['epic']} | {_cell(deferral.get('date', '—'))} | "
            f"{_cell(deferral.get('reactivate_when', '—'))} |"
        )
    caused: dict[str, int] = {}
    for d in by_id.values():
        introducer = by_id.get(d.get("introduced_by") or "")
        if introducer:
            caused[introducer["epic"]] = caused.get(introducer["epic"], 0) + 1
    lines += [
        "",
        "## Epics",
        "",
        "All tasks of each epic by kind, and how many later tasks name one of its",
        "tasks in `introduced_by`.",
        "",
        "| Epic | Open | Feature | Defect | Chore | Later fixes caused |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for epic, title in policy.epic_titles.items():
        mine = [d for d in by_id.values() if d["epic"] == epic]
        kinds = {kind: sum(1 for d in mine if d["kind"] == kind) for kind in KINDS}
        opened = sum(1 for d in mine if d["status"] not in FINISHED)
        lines.append(
            f"| {title} (`{epic}`) | {opened} | {kinds['feature']} | {kinds['defect']} | "
            f"{kinds['chore']} | {caused.get(epic, 0)} |"
        )
    return "\n".join(lines) + "\n"


def validate_templates(templates: Mapping[str, Any]) -> list[str]:
    """Check that each tasks/templates/<kind>.yml still carries the schema."""
    errors: list[str] = []
    if set(templates) != KINDS:
        errors.append(f"templates/: expected one template per kind ({', '.join(sorted(KINDS))})")
    for kind, data in sorted(templates.items()):
        path = f"templates/{kind}.yml"
        if not isinstance(data, dict):
            errors.append(f"{path}: template is not a mapping")
            continue
        missing = [key for key in REQUIRED if key not in data]
        if missing:
            errors.append(f"{path}: missing {', '.join(missing)}")
        if data.get("kind") != kind:
            errors.append(f"{path}: kind must be {kind}")
        if data.get("status") != "pending":
            errors.append(f"{path}: status must be pending")
    return errors


def records(root: Path, tasks: Mapping) -> list[Record]:
    return [Record(path.relative_to(root).as_posix(), data) for path, data in tasks.values()]


def read_policy(root: Path, index: dict) -> Policy:
    """Load data files only. The editor never imports a connected project's code."""
    from task_rules import Invalid, STATUSES, PRIORITIES, load, nonempty

    execution = index.get("execution_policy")
    if not isinstance(execution, dict) or execution.get("require_implementation_commit") is not True:
        raise Invalid("index.yml: versioned tasks require implementation commits")
    statuses = execution.get("task_statuses")
    priorities = execution.get("priorities")
    if not isinstance(statuses, dict) or set(statuses) != STATUSES | {"partial"}:
        raise Invalid("index.yml: declare versioned task statuses including partial")
    if not isinstance(priorities, dict) or set(priorities) != PRIORITIES:
        raise Invalid("index.yml: declare priorities P0 through P3")
    titles = {}
    epics = load(root / "epics.yml").get("epics")
    if not isinstance(epics, list):
        raise Invalid("epics.yml: expected a list of epics")
    for epic in epics:
        if not isinstance(epic, dict) or not all(nonempty(epic.get(k)) for k in ("id", "title")):
            raise Invalid("epics.yml: each epic needs id and title")
        key = epic["id"]
        if key in titles:
            raise Invalid(f"epics.yml: duplicate epic {key}")
        titles[key] = epic["title"]
        specs = epic.get("specs") or []
        if not isinstance(specs, list):
            raise Invalid(f"epics.yml: expected a list of specs for {key}")
        for spec in specs:
            if (not nonempty(spec) or not (root.parent / spec).resolve().is_relative_to(root.parent)
                    or not (root.parent / spec).is_file()):
                raise Invalid(f"epics.yml: epic {key} names missing spec {spec}")
    milestones = index.get("milestones")
    if not isinstance(milestones, list):
        raise Invalid("index.yml: milestones must be a list")
    exits = {}
    seen = set()
    for item in milestones:
        if not isinstance(item, dict) or not nonempty(item.get("id")):
            raise Invalid("index.yml: each milestone needs an id")
        if item["id"] in seen:
            raise Invalid(f"index.yml: duplicate milestone {item['id']}")
        seen.add(item["id"])
        if "exit_task" in item:
            if not nonempty(item["exit_task"]):
                raise Invalid("index.yml: invalid milestone exit_task")
            exits[item["id"]] = item["exit_task"]
    return Policy(frozenset(statuses), frozenset(priorities), exits, frozenset(titles), titles)


def check_templates(root: Path) -> list[str]:
    from task_rules import Invalid, load

    folder = root / "templates"
    if folder.is_symlink():
        raise Invalid("templates/ must not be a symlink")
    templates = {}
    for path in folder.glob("*.yml"):
        if path.stem not in KINDS:
            raise Invalid(f"templates/: unknown kind {path.stem}")
        templates[path.stem] = load(path)
    return validate_templates(templates)


def filename(task: dict) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", task["title"].lower())[:64].strip("-") or "task"
    return f"{task['id'].lower()}-{slug}.yml"
