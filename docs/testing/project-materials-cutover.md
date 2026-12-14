# Project materials cutover and recovery

The offline upgrade applies `000003`, `000004` and `000005` in a single transaction
from schema `000002`. Keep all writers stopped throughout the backup, conversion
and verification. There is no intermediate Server startup.

## Reproduce on a disposable PostgreSQL cluster

Use a local test database in `CONTRACTOR_TEST_DATABASE_URL`. The first selection
needs schema creation privileges. The explicit recovery selection also needs a
role allowed to create and drop isolated databases, plus `psql`, `pg_dump` and
`pg_restore`. Run from the repository root.

```sh
make require-database
go test -count=1 -tags=integration -v \
  -run '^Test(PostgresReportPageMigration|PostgresAuditDocumentMigration|PostgresFindingHistoryMigration|PostgresProjectMaterialsCutover)' \
  ./internal/persistence/postgres
python3 scripts/check_postgres_client_version.py
go test -count=1 -tags=integration,backuprestore -timeout=3m -v \
  -run '^TestPostgresProjectMaterialsRestore$' ./internal/persistence/postgres
```

Check that both `postgresql` and `filesystem` subtests of each combined scenario
executed. An empty selection or skip provides no evidence.

## Observed results

On 2026-12-14 the [combined upgrade](../../internal/persistence/postgres/project_materials_cutover_test.go)
and [recovery](../../internal/persistence/postgres/project_materials_restore_test.go)
ran against product revision `87274d8b81b775661d3686edf3e1234e674028f4`. PostgreSQL
and the client tools were 17.11. All five targeted migration tests and the
separate recovery test passed without skips. The counts below are per backend.

| Direct Project scope | Bindings | Revisions | Logical bytes | Distinct payload digests |
| --- | ---: | ---: | ---: | ---: |
| Before migration | 8 | 9 | 649 | 6 |
| After forced rejection in 000005 | 8 | 9 | 649 | 6 |
| After all three migrations | 4 | 5 | 163 | 3 |
| Fresh restore of the pre-upgrade backup | 8 | 9 | 649 | 6 |
| Upgraded restore | 4 | 5 | 163 | 3 |

The query counts every Project binding and revision directly, including hidden
names. Logical bytes sum stored payload lengths once per retained revision.
Shared digests still count once per revision in this column. The difference
does not measure reclaimed disk space or request volume.

The fixture has one Project, a successful Run with two previous automatic
publications, one owner edit, an independent upload, an Audit with an in-progress
page, a completed Audit with a report pair, and a Finding source with one
operation reference. Both publications and the upload share the private page's
bytes. The upload even uses its filename. The Run snapshot, exact source and
target revisions, publication outcomes, lineage, owner edit and current versions
survived. The original Finding history ID and Audit evidence link still identify
the same Project evidence. The report pair preserved its exact descriptors under
Audit ownership. The page preserved its bytes and checkpoint.

A hold on the final report rejected the last migration. Both earlier conversions
rolled back together with their ledger updates. After resolving the synthetic
hold the test applied the three files once. Repeating the migrator applied zero
files. The recovery test dumped just its isolated schema before the upgrade and
copied its filesystem root while idle. After upgrading the source it restored
the archive into a new test database. A database-only restore with external
objects correctly blocked migration. Restoring the matching directory at a
separate path enabled the same exact reads and upgrade. No live data, model,
deployment or full test suite was involved.

## Offline checklist for an authorized rollout

1. Stop admission, drain allocations, confirm release and stop every writer.
   Record the binary revision, ledger versions and checksums, retained
   publication and evidence pins, report checkpoints and backend counts.
   Configure protected PostgreSQL connection settings. Keep credentials out of
   command arguments and logs.
2. Follow the [offline backup procedure](../operations/artifact-blob-storage.md#offline-backup-and-restore).
   Save the entire database and, whenever any registered blob uses the filesystem,
   its complete dedicated root as one quiescent backup set. Preserve managed
   configuration, PKI and encryption keys separately. Verify a restore to an
   empty isolated database and a separate blob directory before cutover.
   The following commands assume protected libpq settings, an existing private
   backup directory and a fresh replacement database.

   ```sh
   pg_dump --format=custom --no-owner --file "$BACKUP_DIR/before.dump"
   pg_restore --exit-on-error --no-owner --dbname "$REPLACEMENT_DB" "$BACKUP_DIR/before.dump"
   ```

3. Inspect the restored ledger, exact historical bytes and backend inventory
   before running the new migrator. Point `CONTRACTOR_DATABASE_URL` at that
   replacement. Set `CONTRACTOR_ARTIFACT_BLOB_PATH` to the verified matching
   filesystem root if applicable. Use the same offline procedure for each
   separately authorized target.

   ```sh
   contractor-server migrate
   ```

4. Verify the resulting ledger and zero pending migrations on replay. Compare
   original and current publication pins and lineage, user uploads, evidence,
   page bytes and cursor, history identity and selected result, private report
   and export links. Record the applied versions and backup verification in the
   release manifest. Check readiness and authentication with the matching
   Server before resuming admission.
5. On rejection keep writers stopped. Identify the affected owner and exact
   dependency. Resolve it through the owner or track a blocking prerequisite
   before rollout. After an ambiguous response inspect the ledger and exact
   data first. Recovery after a committed cutover uses the verified backup,
   matching blob root and prior binary in a clean replacement environment.
   Never edit the ledger or attempt an in-place downgrade.

## Ownership and stop conditions

| Data | Decision |
| --- | --- |
| Earlier automatic outputs and newer owner edits | Preserve every revision and publication result. Opt-in governs new writes. Never infer earlier intent from a slot, filename, media type or digest. |
| 000003 report pages | Require proven Audit ownership, a complete bounded generation and matching checkpoint totals. Stop on missing bytes, holds, external references, invalid pages or gaps. |
| 000004 Finding source history | Require the original scoped identity and receipt. Preserve retained material references. Stop on a held revision, unresolved link, bad identity or immutable baseline embedding a retired acknowledgement. |
| 000005 private Audit documents | Require exact reciprocal report links or complete, verified export groups. Stop on ambiguous ownership, missing parts, mismatched versions, digests or references. Preserve independent evidence and user copies. |

Do not clear live holds, delete by namespace or digest, rewrite immutable pins,
purge old publications, or start a compatibility reader to bypass a rejection.
The fixture deliberately releases only its own injected hold. These checks cover
synthetic storage and recovery. Each installation still needs a verified backup
and a rehearsal against its own restored state.
