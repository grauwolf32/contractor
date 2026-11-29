import unittest

from check_tasks import Policy, Record, render_backlog, validate, validate_templates

POLICY = Policy(
    statuses=frozenset({"pending", "in_progress", "partial", "deferred", "completed", "archived"}),
    priorities=frozenset({"P0", "P1", "P2", "P3"}),
    exit_tasks={},
    epics=frozenset({"core"}),
)
COMMIT = "0" * 40


def task(task_id, status="pending", **fields):
    data = {
        "schema_version": "1.0",
        "id": task_id,
        "title": "t",
        "milestone": "m",
        "epic": "core",
        "kind": "feature",
        "priority": "P1",
        "status": status,
        "depends_on": [],
        "goal": "g",
        "context": {},
        "scope": {},
        "acceptance_criteria": [],
        "tests": [],
    }
    if status == "completed":
        data["implementation_commit"] = COMMIT
    data.update(fields)
    return data


class ValidateTasksTest(unittest.TestCase):
    def test_open_and_finished_tasks_in_their_folders_pass(self):
        records = [
            Record("v1-001-open.yml", task("V1-001")),
            Record("done/v1-002-done.yml", task("V1-002", "completed", depends_on=["V1-001"])),
            Record("done/v1-003-archived.yml", task("V1-003", "archived")),
            Record("v1-004-deferred.yml", task("V1-004", "deferred")),
            Record("v1-005-partial.yml", task("V1-005", "partial")),
        ]
        self.assertEqual(validate(records, POLICY), [])

    def test_finished_task_outside_done_fails(self):
        errors = validate([Record("v1-001-x.yml", task("V1-001", "completed"))], POLICY)
        self.assertEqual(errors, ["v1-001-x.yml: completed task belongs in tasks/done/"])

    def test_open_task_inside_done_fails(self):
        for status in ("in_progress", "partial"):
            with self.subTest(status=status):
                errors = validate([Record("done/v1-001-x.yml", task("V1-001", status))], POLICY)
                self.assertEqual(errors, [f"done/v1-001-x.yml: {status} task belongs in tasks/, not tasks/done/"])

    def test_undeclared_status_and_priority_fail(self):
        errors = validate([Record("v1-001-x.yml", task("V1-001", "complete", priority="P9"))], POLICY)
        self.assertIn("v1-001-x.yml: status 'complete' is not declared", errors)
        self.assertIn("v1-001-x.yml: priority 'P9' is not declared", errors)

    def test_completed_task_needs_full_commit(self):
        record = Record("done/v1-001-x.yml", task("V1-001", "completed", implementation_commit="abc123"))
        self.assertEqual(
            validate([record], POLICY),
            ["done/v1-001-x.yml: completed task needs a full implementation_commit"],
        )

    def test_file_name_duplicate_and_dependency_checks(self):
        records = [
            Record("v1-002-wrong-name.yml", task("V1-001")),
            Record("v1-001-dup.yml", task("V1-001")),
            Record("v1-003-x.yml", task("V1-003", depends_on=["V9-999"])),
        ]
        errors = validate(records, POLICY)
        self.assertIn("v1-002-wrong-name.yml: file name does not start with v1-001-", errors)
        self.assertIn("v1-001-dup.yml: duplicate id V1-001 (also v1-002-wrong-name.yml)", errors)
        self.assertIn("v1-003-x.yml: depends_on unknown task V9-999", errors)

    def test_missing_fields_and_milestone_exit_task(self):
        data = task("V1-001")
        del data["tests"]
        policy = Policy(POLICY.statuses, POLICY.priorities, {"m": "V1-404"}, POLICY.epics)
        errors = validate([Record("v1-001-x.yml", data)], policy)
        self.assertIn("v1-001-x.yml: missing tests", errors)
        self.assertIn("tasks/index.yml: milestone m exit_task V1-404 has no task file", errors)

    def test_epic_kind_and_introduced_by_checks(self):
        records = [
            Record("v1-001-x.yml", task("V1-001", epic="nowhere", kind="bug")),
            Record("v1-002-x.yml", task("V1-002", kind="defect", introduced_by="V1-001")),
            Record("v1-003-x.yml", task("V1-003", kind="defect", introduced_by="V1-003")),
            Record("v1-004-x.yml", task("V1-004", kind="defect", introduced_by="V9-999")),
        ]
        errors = validate(records, POLICY)
        self.assertIn("v1-001-x.yml: epic 'nowhere' is not declared in tasks/epics.yml", errors)
        self.assertIn("v1-001-x.yml: kind 'bug' is not one of chore, defect, feature", errors)
        self.assertIn("v1-003-x.yml: introduced_by 'V1-003' must name another existing task", errors)
        self.assertIn("v1-004-x.yml: introduced_by 'V9-999' must name another existing task", errors)
        self.assertEqual(len(errors), 4)


class RenderBacklogTest(unittest.TestCase):
    def test_backlog_groups_open_tasks_and_counts_epics(self):
        policy = Policy(
            POLICY.statuses,
            POLICY.priorities,
            {},
            frozenset({"core", "ui"}),
            {"core": "Core", "ui": "Web UI"},
        )
        records = [
            Record("done/v1-001-a.yml", task("V1-001", "completed")),
            Record("v2-001-b.yml", task("V2-001", depends_on=["V1-001", "V10-001", "V4-001"], title="Pipe | title")),
            Record("v10-001-c.yml", task("V10-001", "in_progress", epic="ui", kind="defect", introduced_by="V1-001")),
            Record(
                "v3-001-d.yml",
                task("V3-001", "deferred", deferral={"date": "2026-10-01", "reactivate_when": "User\n approval"}),
            ),
            Record("v4-001-partial.yml", task("V4-001", "partial", title="Working demo with gaps")),
        ]
        text = render_backlog(records, policy)
        self.assertIn("4 open tasks: 1 in progress, 1 pending, 1 partial, 1 deferred. 1 finished: 1 completed, 0 archived.", text)
        self.assertIn("| [V10-001](v10-001-c.yml) | ui | defect | P1 | t |", text)
        self.assertIn("### Core (`core`)", text)
        self.assertNotIn("### Web UI", text)
        self.assertIn("| [V2-001](v2-001-b.yml) | feature | P1 | V10-001, V4-001 | Pipe \\| title |", text)
        self.assertIn("## Partial (non-blocking)", text)
        self.assertIn("| [V4-001](v4-001-partial.yml) | core | feature | P1 | Working demo with gaps |", text)
        self.assertIn("| [V3-001](v3-001-d.yml) | core | 2026-10-01 | User approval |", text)
        self.assertIn("| Core (`core`) | 3 | 4 | 0 | 0 | 1 |", text)
        self.assertIn("| Web UI (`ui`) | 1 | 0 | 1 | 0 | 0 |", text)


class ValidateTemplatesTest(unittest.TestCase):
    def test_one_complete_template_per_kind_passes(self):
        templates = {kind: task("VNN-NNN", kind=kind) for kind in ("feature", "defect", "chore")}
        self.assertEqual(validate_templates(templates), [])

    def test_missing_kind_field_and_wrong_kind_fail(self):
        broken = task("VNN-NNN", kind="feature")
        del broken["tests"]
        templates = {"feature": broken, "defect": task("VNN-NNN", kind="chore")}
        errors = validate_templates(templates)
        self.assertIn("templates/: expected one template per kind (chore, defect, feature)", errors)
        self.assertIn("templates/feature.yml: missing tests", errors)
        self.assertIn("templates/defect.yml: kind must be defect", errors)


if __name__ == "__main__":
    unittest.main()
