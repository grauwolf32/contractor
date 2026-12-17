#!/usr/bin/env python3
"""Regenerate docs/spec/database-erd.html from the current migrations.

Creates a scratch database on the PostgreSQL server named by ERD_DATABASE_URL
(or CONTRACTOR_TEST_DATABASE_URL), migrates it with `contractor-server
migrate`, reads the catalog, lays the diagram out with ELK and fills
template.html. The scratch database is dropped afterwards. The packages that
use each table come from the table ownership scan of internal/persistence
(TestERDUsageMatchesTheSQLScan, which make lint also runs to compare them with
the page). Needs psql, Go and Node.js; run `npm ci --prefix scripts/erd` first
(`make docs-erd` does both).
"""

import argparse
import json
import os
import re
import secrets
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUTPUT = ROOT / "docs" / "spec" / "database-erd.html"
MIGRATIONS = ROOT / "internal" / "persistence" / "migrations"
# The migration runner's own bookkeeping table is not part of the model.
EXCLUDED_TABLES = ("contractor_schema_migrations",)
# The Go test that writes the usage lists to the file USAGE_OUTPUT names.
USAGE_TEST = "TestERDUsageMatchesTheSQLScan"
USAGE_OUTPUT = "CONTRACTOR_ERD_USAGE_OUT"
PAGE_DATA = re.compile(r'<script type="application/json" id="data">(.*?)</script>', re.S)
SHORT_TYPES = {
    "timestamp with time zone": "timestamptz", "boolean": "bool", "integer": "int",
    "double precision": "float8", "character varying": "varchar",
}

TABLES_SQL = """
SELECT json_agg(t ORDER BY t.name) FROM (
  SELECT c.relname AS name,
    (SELECT json_agg(json_build_object(
              'n', a.attname, 't', format_type(a.atttypid, a.atttypmod),
              'nn', a.attnotnull, 'gen', a.attgenerated <> '') ORDER BY a.attnum)
       FROM pg_attribute a
      WHERE a.attrelid = c.oid AND a.attnum > 0 AND NOT a.attisdropped) AS cols,
    (SELECT json_agg(a.attname ORDER BY array_position(k.conkey, a.attnum))
       FROM pg_constraint k
       JOIN pg_attribute a ON a.attrelid = k.conrelid AND a.attnum = ANY(k.conkey)
      WHERE k.conrelid = c.oid AND k.contype = 'p') AS pk,
    (SELECT json_agg(u.cols) FROM (
        SELECT (SELECT json_agg(a.attname ORDER BY array_position(k.conkey, a.attnum))
                  FROM pg_attribute a
                 WHERE a.attrelid = k.conrelid AND a.attnum = ANY(k.conkey)) AS cols
          FROM pg_constraint k
         WHERE k.conrelid = c.oid AND k.contype = 'u' ORDER BY k.conname) u) AS uniq,
    (SELECT json_agg(json_build_object(
              'name', ix.relname,
              'keys', (SELECT json_agg(pg_get_indexdef(i.indexrelid, n, true) ORDER BY n)
                         FROM generate_series(1, i.indnkeyatts) n),
              'predicate', pg_get_expr(i.indpred, i.indrelid, true)) ORDER BY ix.relname)
       FROM pg_index i JOIN pg_class ix ON ix.oid = i.indexrelid
      WHERE i.indrelid = c.oid AND i.indisunique AND i.indisvalid
        AND NOT EXISTS (SELECT FROM pg_constraint k
                         WHERE k.conindid = i.indexrelid AND k.contype IN ('p', 'u'))) AS "uniqueIndexes",
    (SELECT json_agg(tg.tgname ORDER BY tg.tgname) FROM pg_trigger tg
      WHERE tg.tgrelid = c.oid AND NOT tg.tgisinternal) AS triggers
  FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
  WHERE n.nspname = 'public' AND c.relkind = 'r' AND c.relname <> ALL(%s)
) t
"""

FOREIGN_KEYS_SQL = """
SELECT json_agg(f ORDER BY f."from", f.name) FROM (
  SELECT k.conrelid::regclass::text AS "from", k.confrelid::regclass::text AS "to",
    k.conname AS name,
    (SELECT json_agg(a.attname ORDER BY array_position(k.conkey, a.attnum))
       FROM pg_attribute a
      WHERE a.attrelid = k.conrelid AND a.attnum = ANY(k.conkey)) AS fc,
    (SELECT json_agg(a.attname ORDER BY array_position(k.confkey, a.attnum))
       FROM pg_attribute a
      WHERE a.attrelid = k.confrelid AND a.attnum = ANY(k.confkey)) AS tc,
    k.confdeltype AS del, k.condeferrable AS deferrable, k.condeferred AS deferred,
    (SELECT i.indisprimary FROM pg_index i WHERE i.indexrelid = k.conindid) AS "targetPK",
    -- An unconditional unique key contained in the FK limits each parent
    -- to one referencing row. Ignore INCLUDE columns and conditional keys.
    EXISTS (SELECT FROM pg_index i
             WHERE i.indrelid = k.conrelid AND i.indisvalid AND i.indisunique
               AND i.indpred IS NULL AND i.indexprs IS NULL
               AND (i.indkey::smallint[])[0:i.indnkeyatts - 1] <@ k.conkey) AS "maxOne"
  FROM pg_constraint k JOIN pg_namespace n ON n.oid = k.connamespace
  WHERE k.contype = 'f' AND n.nspname = 'public'
    AND k.conrelid::regclass::text <> ALL(%s) AND k.confrelid::regclass::text <> ALL(%s)
) f
"""


def server_url() -> str:
    url = os.environ.get("ERD_DATABASE_URL") or os.environ.get("CONTRACTOR_TEST_DATABASE_URL")
    if not url:
        sys.exit("set ERD_DATABASE_URL or CONTRACTOR_TEST_DATABASE_URL to a PostgreSQL server")
    return url


def with_database(url: str, database: str) -> str:
    parts = urlsplit(url)
    return urlunsplit(parts._replace(path="/" + database))


def psql(url: str, sql: str) -> str:
    return subprocess.run(
        ["psql", url, "-X", "-v", "ON_ERROR_STOP=1", "-Atc", sql],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def sql_text_array(values: tuple[str, ...]) -> str:
    return "ARRAY[" + ", ".join("'" + v.replace("'", "''") + "'" for v in values) + "]::text[]"


def read_schema(url: str) -> dict:
    excluded = sql_text_array(EXCLUDED_TABLES)
    tables = json.loads(psql(url, TABLES_SQL % excluded))
    for table in tables:
        for column in table["cols"]:
            name = column["t"]
            column["t"] = SHORT_TYPES.get(name, name.replace("timestamp with time zone", "timestamptz"))
    return {"tables": tables, "fks": json.loads(psql(url, FOREIGN_KEYS_SQL % (excluded, excluded)))}


def schema_problems(page: str, schema: dict) -> list[str]:
    """Compare schema fields only, not descriptions, code usage or layout."""
    data = PAGE_DATA.search(page)
    if data is None:
        return ["the ERD page has no schema data"]
    try:
        recorded = json.loads(data[1])
        tables = {table["name"]: table for table in recorded["tables"]}
        if len(tables) != len(recorded["tables"]):
            return ["the ERD page draws a table more than once"]
        problems = []
        if tables.keys() != {table["name"] for table in schema["tables"]}:
            problems.append("table inventory differs")
        for table in schema["tables"]:
            actual = tables.get(table["name"])
            if actual is None:
                continue
            foreign_columns = {col for fk in schema["fks"] if fk["from"] == table["name"] for col in fk["fc"]}
            expected_cols = [
                {**col, "pk": col["n"] in (table["pk"] or []), "fk": col["n"] in foreign_columns}
                for col in table["cols"]
            ]
            if actual["cols"] != expected_cols:
                problems.append(f"{table['name']}: columns differ")
            for key in ("pk", "uniq", "uniqueIndexes", "triggers"):
                if actual[key] != (table[key] or []):
                    problems.append(f"{table['name']}: {key} differs")
        def edges(items: list[dict]) -> list[dict]:
            return sorted(items, key=lambda fk: (fk["from"], fk["name"]))

        if edges(recorded["fks"]) != edges(schema["fks"]):
            problems.append("foreign-key relationships differ")
    except (ValueError, KeyError, TypeError) as error:
        return [f"the ERD schema data is unreadable: {error}"]
    return problems


def table_usage(path: Path) -> None:
    """Writes to path, as JSON, the directories of the packages whose SQL the
    table ownership scan sees reading or writing each table."""
    subprocess.run(
        ["go", "test", "-count=1", "-run", f"^{USAGE_TEST}$", "./internal/persistence"],
        cwd=ROOT,
        check=True,
        env={**os.environ, USAGE_OUTPUT: str(path)},
    )
    if not path.is_file():
        sys.exit(f"{USAGE_TEST} wrote no usage lists to {path}")


def latest_migration() -> str:
    versions = sorted(p.name.split("_", 1)[0] for p in MIGRATIONS.glob("[0-9]*_*.sql"))
    return versions[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare catalog fields without rewriting the page")
    args = parser.parse_args()
    server = server_url()
    scratch = "contractor_erd_" + secrets.token_hex(4)
    psql(server, f"CREATE DATABASE {scratch}")
    try:
        scratch_url = with_database(server, scratch)
        subprocess.run(
            ["go", "run", "./cmd/contractor-server", "migrate"],
            cwd=ROOT,
            check=True,
            env={**os.environ, "CONTRACTOR_DATABASE_URL": scratch_url},
        )
        schema = read_schema(scratch_url)
    finally:
        psql(server, f"DROP DATABASE IF EXISTS {scratch}")

    if args.check:
        problems = schema_problems(OUTPUT.read_text(), schema)
        if problems:
            sys.exit("ERD schema is stale; run make docs-erd:\n  " + "\n  ".join(problems))
        print("Database ERD matches the migrated PostgreSQL catalog")
        return

    with tempfile.TemporaryDirectory() as work:
        work_dir = Path(work)
        schema_path = work_dir / "schema.json"
        usage_path = work_dir / "usage.json"
        data_path = work_dir / "data.json"
        schema_path.write_text(json.dumps(schema))
        table_usage(usage_path)
        subprocess.run(
            [
                "node",
                str(HERE / "layout.cjs"),
                str(schema_path),
                str(HERE / "meta.json"),
                str(usage_path),
                str(data_path),
                latest_migration(),
            ],
            check=True,
        )
        data = data_path.read_text().replace("</", "<\\/")

    page = (HERE / "template.html").read_text().replace("__DATA__", data)
    OUTPUT.write_text(page)
    tables, keys = len(schema["tables"]), len(schema["fks"])
    print(f"wrote {OUTPUT.relative_to(ROOT)}: {tables} tables, {keys} foreign keys")


if __name__ == "__main__":
    main()
