import unittest

from select_ci_stages import (
    BROWSER_A,
    BROWSER_B,
    CAPABILITY_E2E,
    INTEGRATION,
    LINT,
    PROCESS_A,
    PROCESS_B,
    PROCESS_C,
    UI,
    UI_STACK_OPERATIONS,
    UNIT,
    RELEASE_STAGE_TIMEOUTS,
    matrix_for_event,
    stages_for_paths,
)


class SelectCIStagesTest(unittest.TestCase):
    def test_ui_stack_spec_runs_only_its_browser_shard(self):
        self.assertEqual(stages_for_paths(["ui/e2e/stack.spec.ts"]), [LINT, UI, UI_STACK_OPERATIONS])

    def test_ui_source_runs_both_browser_shards(self):
        self.assertEqual(stages_for_paths(["ui/src/routes/workflows/run-form.tsx"]), [LINT, UI, BROWSER_A, BROWSER_B])

    def test_full_browser_shard_deduplicates_focused_operations(self):
        self.assertEqual(
            stages_for_paths(["ui/e2e/stack.spec.ts", "ui/src/routes/workflows/run-form.tsx"]),
            [LINT, UI, BROWSER_A, BROWSER_B],
        )

    def test_runtime_and_server_run_unit_and_integration(self):
        self.assertEqual(
            stages_for_paths(["runtime/contractor/worker.py", "internal/httpapi/runs.go"]),
            [LINT, UNIT, INTEGRATION, CAPABILITY_E2E],
        )

    def test_e2e_tests_select_process_shards(self):
        self.assertEqual(stages_for_paths(["tests/e2e/stack_test.go"]), [LINT, UNIT, PROCESS_A, PROCESS_B, PROCESS_C])

    def test_shared_server_build_selects_every_consumer(self):
        self.assertEqual(
            stages_for_paths(["tests/internal/serverbuildtest/server.go"]),
            [LINT, UNIT, BROWSER_A, BROWSER_B, PROCESS_A, PROCESS_B, PROCESS_C],
        )

    def test_gate_and_docs_only_stay_fast(self):
        self.assertEqual(stages_for_paths([".github/workflows/ci.yml", "make/release.mk", "docs/testing/README.md"]), [LINT])

    def test_tracker_metadata_keeps_the_focused_config_checks(self):
        for path in ["tasks/BACKLOG.md", "tasks/index.yml", "tasks/epics.yml", "tasks/templates/chore.yml"]:
            with self.subTest(path=path):
                jobs = matrix_for_event("pull_request", [path])["include"]
                self.assertEqual([(job["stage"], job["extra_targets"]) for job in jobs], [(LINT, "test-config-packages")])

    def test_records_and_moves_preserve_sql_ownership_without_expanding_ui_prs(self):
        for record in ["tasks/v590-001-check.yml", "tasks/done/v1-002a-old.yml", "tasks/done/mvp-001-first.yml"]:
            with self.subTest(record=record):
                self.assertEqual(stages_for_paths([record]), [LINT])
                jobs = matrix_for_event("pull_request", [record, "tasks/BACKLOG.md", "ui/src/app/theme.css"])["include"]
                self.assertEqual([job["stage"] for job in jobs], [LINT, UI, BROWSER_A, BROWSER_B])
                self.assertEqual(
                    [job["extra_targets"] for job in jobs],
                    ["test-config-packages test-task-ownership", "", "", ""],
                )

    def test_tracker_does_not_change_product_or_unknown_path_checks(self):
        records = ["tasks/v123-002-fix.yml", "tasks/done/v123-002-fix.yml", "tasks/BACKLOG.md"]
        for path in ["internal/app/server.go", "runtime/tests/test_app.py", "tests/e2e/stack_test.go", "api/openapi/a.yaml"]:
            with self.subTest(path=path):
                jobs = matrix_for_event("pull_request", [path, *records])["include"]
                self.assertEqual([job["stage"] for job in jobs], stages_for_paths([path]))
                self.assertTrue(all(not job["extra_targets"] for job in jobs))
        for path in ["tasks/evidence/v1-002-case.yml", "tasks/tool.py", "tasks/done/new.go", "tasks/new.yml"]:
            with self.subTest(path=path):
                self.assertEqual(stages_for_paths([path, *records]), [LINT, UNIT, UI, INTEGRATION])

    def test_unknown_tree_gets_broad_checks(self):
        self.assertEqual(stages_for_paths(["newtree/feature.go"]), [LINT, UNIT, UI, INTEGRATION])

    def test_manual_and_tag_runs_select_every_release_stage(self):
        for event in ("workflow_dispatch", "push"):
            for paths in ([], ["tasks/v1-002-task.yml"]):
                jobs = matrix_for_event(event, paths)["include"]
                self.assertTrue(all(not job["extra_targets"] for job in jobs))
                self.assertEqual([job["stage"] for job in jobs], list(RELEASE_STAGE_TIMEOUTS))


if __name__ == "__main__":
    unittest.main()
