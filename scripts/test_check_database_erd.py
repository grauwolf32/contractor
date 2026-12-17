"""Negative tests for the ERD freshness check; run by make lint."""

import json
import unittest

import check_database_erd as check


def page(version: str, tables: list[str]) -> str:
    """An ERD page as build_erd.py writes it, with "</" escaped in the data."""
    data = json.dumps({"schemaVersion": version, "tables": [{"name": name} for name in tables]})
    data = data.replace("</", "<\\/")
    return '<html><script type="application/json" id="data">' + data + "</script></html>"


BASELINE = """
-- CREATE TABLE commented_out (id int);
/* CREATE TABLE block_comment (id int); /* nested */ still a comment */
CREATE TABLE audits (audit_id text PRIMARY KEY, note text DEFAULT 'CREATE TABLE literal (id int)');
CREATE TABLE IF NOT EXISTS public.runs (run_id text);
CREATE UNLOGGED TABLE scratch_cache (id int);
CREATE TEMP TABLE session_only (id int);
CREATE TABLE "Quoted""Name" (id int);
CREATE FUNCTION make_table() RETURNS void LANGUAGE plpgsql AS $body$
BEGIN
    CREATE TABLE routine_table (id int);
END;
$body$;
DO $$
BEGIN
    CREATE TABLE do_block_table (id int);
END;
$$;
CREATE TABLE other_schema.hidden (id int);
"""
LATER = """
DROP TABLE IF EXISTS scratch_cache, "Quoted""Name" CASCADE;
ALTER TABLE ONLY runs RENAME TO workflow_runs;
ALTER TABLE workflow_runs RENAME COLUMN run_id TO id;
"""
MIGRATIONS = [("000001_baseline.sql", BASELINE), ("000002_later.sql", LATER)]
TABLES = ["audits", "do_block_table", "workflow_runs"]


class GeneratedPageTest(unittest.TestCase):
    def test_template_and_catalog_links_in_both_layouts(self) -> None:
        builder = check.load_builder()
        html = builder.OUTPUT.read_text()
        match = check.DATA.search(html)
        self.assertIsNotNone(match)
        self.assertEqual(html, (builder.HERE / "template.html").read_text().replace("__DATA__", match[1]))
        data = json.loads(match[1])
        tables = {t["name"]: t for t in data["tables"]}
        for mode in ("keys", "all"):
            view = data["layouts"][mode]
            self.assertEqual(tables.keys(), view["nodes"].keys())
            self.assertEqual(len(view["routes"]), len(data["fks"]))
            self.assertTrue(all(len(route) >= 2 for route in view["routes"]))

        links = {fk["name"]: fk for fk in data["fks"]}
        project = links["workflow_runs_project_owner_fkey"]
        self.assertFalse(project["targetPK"])
        self.assertIn(set(project["tc"]), [set(key) for key in tables["projects"]["uniq"]])
        self.assertFalse(project["maxOne"])
        claim = links["audit_controller_claims_audit_id_fkey"]
        self.assertTrue(claim["targetPK"] and claim["maxOne"])
        task = links["audit_tasks_last_execution_fk"]
        self.assertTrue(task["deferrable"] and task["deferred"])
        indexes = {idx["name"]: idx for idx in tables["workflow_runs"]["uniqueIndexes"]}
        self.assertIn("request_idempotency_key IS NOT NULL", indexes["workflow_runs_owner_idempotency_key"]["predicate"])


class CatalogParityTest(unittest.TestCase):
    def setUp(self) -> None:
        self.builder = check.load_builder()
        self.schema = {
            "tables": [
                {"name": "parent", "cols": [{"n": "id", "t": "text", "nn": True, "gen": False}],
                 "pk": ["id"], "uniq": None, "uniqueIndexes": None, "triggers": None},
                {"name": "child", "cols": [{"n": "parent_id", "t": "text", "nn": True, "gen": False}],
                 "pk": None, "uniq": None, "uniqueIndexes": None, "triggers": None},
            ],
            "fks": [{"name": "child_parent_fkey", "from": "child", "to": "parent", "fc": ["parent_id"],
                     "tc": ["id"], "del": "r", "deferrable": False, "deferred": False,
                     "targetPK": True, "maxOne": False}],
        }
        self.data = {
            "tables": [
                {"name": "parent", "cols": [{"n": "id", "t": "text", "nn": True, "gen": False,
                                              "pk": True, "fk": False}],
                 "pk": ["id"], "uniq": [], "uniqueIndexes": [], "triggers": []},
                {"name": "child", "cols": [{"n": "parent_id", "t": "text", "nn": True, "gen": False,
                                             "pk": False, "fk": True}],
                 "pk": [], "uniq": [], "uniqueIndexes": [], "triggers": []},
            ],
            "fks": [dict(self.schema["fks"][0])],
        }

    def problems(self) -> list[str]:
        html = '<script type="application/json" id="data">' + json.dumps(self.data) + "</script>"
        return self.builder.schema_problems(html, self.schema)

    def test_matching_schema_is_independent_of_layout_and_usage(self) -> None:
        self.data["tables"][0]["usage"] = ["internal/example"]
        self.data["layouts"] = {"all": {}}
        self.assertEqual(self.problems(), [])

    def test_removed_relationships_and_nullable_column_drift_are_detected(self) -> None:
        self.data["fks"].clear()
        self.data["tables"][1]["cols"][0]["nn"] = False
        self.assertEqual(self.problems(), ["child: columns differ", "foreign-key relationships differ"])

    def test_foreign_key_delete_action_drift_is_detected(self) -> None:
        self.data["fks"][0]["del"] = "c"
        self.assertEqual(self.problems(), ["foreign-key relationships differ"])


class MigratedTablesTest(unittest.TestCase):
    def test_statements_apply_in_order_and_skip_what_is_not_executed(self) -> None:
        self.assertEqual(check.migrated_tables(MIGRATIONS), set(TABLES))

    def test_created_quoted_names_keep_their_case(self) -> None:
        self.assertEqual(check.migrated_tables(MIGRATIONS[:1]) - set(TABLES), {"runs", "scratch_cache", 'Quoted"Name'})

    def test_renaming_an_unknown_table_is_rejected(self) -> None:
        with self.assertRaisesRegex(SystemExit, "renames table missing"):
            check.migrated_tables([("000001_x.sql", "ALTER TABLE missing RENAME TO present;")])


class ErdProblemsTest(unittest.TestCase):
    def test_fresh_page_passes(self) -> None:
        self.assertEqual(check.erd_problems(page("000002", TABLES), MIGRATIONS), [])

    def test_older_schema_version_is_reported(self) -> None:
        self.assertEqual(
            check.erd_problems(page("000001", TABLES), MIGRATIONS),
            ["the page shows schemaVersion 000001, the newest migration is 000002"],
        )

    def test_missing_and_extra_tables_are_reported(self) -> None:
        problems = check.erd_problems(page("000002", ["audits", "runs", "workflow_runs"]), MIGRATIONS)
        self.assertEqual(
            problems,
            [
                "the page draws tables the migrations no longer create: runs",
                "the page lacks tables the migrations create: do_block_table",
            ],
        )

    def test_a_new_migration_makes_the_page_stale(self) -> None:
        added = [*MIGRATIONS, ("000003_reports.sql", "CREATE TABLE audit_report_pages (audit_id text);")]
        self.assertEqual(
            check.erd_problems(page("000002", TABLES), added),
            [
                "the page shows schemaVersion 000002, the newest migration is 000003",
                "the page lacks tables the migrations create: audit_report_pages",
            ],
        )

    def test_page_without_schema_data_is_rejected(self) -> None:
        self.assertEqual(
            check.erd_problems("<html></html>", MIGRATIONS),
            ["the page has no schema data; regenerate it with make docs-erd"],
        )
        self.assertRegex(
            check.erd_problems('<script type="application/json" id="data">{"tables": []}</script>', MIGRATIONS)[0],
            "unreadable",
        )

    def test_misnamed_or_missing_migrations_are_rejected(self) -> None:
        self.assertEqual(
            check.erd_problems(page("000001", []), [("1_baseline.sql", "")]),
            ["migration 1_baseline.sql is not named NNNNNN_name.sql"],
        )
        self.assertEqual(check.erd_problems(page("000001", []), []), ["there are no migrations"])


if __name__ == "__main__":
    unittest.main()
