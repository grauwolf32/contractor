package evalstore

import (
	"testing"

	pg "github.com/grauwolf32/contractor/internal/persistence/postgres"
)

// Bulk experiment writes bump each affected collection once per statement.
// Per-row upserts rewrote the same two rows 2N times in one transaction.
func TestPostgresBulkExperimentWritesBumpCollectionsOncePerStatement(t *testing.T) {
	pool := testPool(t)
	scope := setupProject(t, pool, "bulk-owner", "bulk-project")
	ctx := t.Context()
	tx, err := pool.Begin(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer tx.Rollback(ctx)
	// The test counts collection writes, not time: its 20,000-row statements
	// run without the test pool's statement timeout.
	if _, err := tx.Exec(ctx, `SET LOCAL statement_timeout = 0`); err != nil {
		t.Fatal(err)
	}
	writes := func() (inserted, updated int64) {
		t.Helper()
		if err := tx.QueryRow(ctx, `
SELECT n_tup_ins, n_tup_upd
FROM pg_stat_xact_user_tables
WHERE relid = 'eval_collections'::regclass
`).Scan(&inserted, &updated); err != nil {
			t.Fatal(err)
		}
		return inserted, updated
	}
	revisions := func() (owner, project int64) {
		t.Helper()
		if err := tx.QueryRow(ctx, `
SELECT max(revision) FILTER (WHERE project_id = ''), max(revision) FILTER (WHERE project_id = $2)
FROM eval_collections
WHERE owner_id = $1
`, scope.OwnerID, scope.ProjectID).Scan(&owner, &project); err != nil {
			t.Fatal(err)
		}
		return owner, project
	}
	const experiments = 20000
	_, err = tx.Exec(ctx, `
INSERT INTO eval_experiments
  (experiment_id,owner_id,project_id,portable_id,control_mode,name,state,max_in_flight,wall_ms)
SELECT 'bulk-'||n, $1, $2, 'bulk-'||n, 'external', 'bulk fixture', 'finished', 1, 1000
FROM generate_series(1,$3::int) AS n`, scope.OwnerID, scope.ProjectID, experiments)
	if err != nil {
		t.Fatal(err)
	}
	if inserted, updated := writes(); inserted != 2 || updated != 0 {
		t.Fatalf("inserting %d experiments wrote collections %d+%d times, want 2 inserts", experiments, inserted, updated)
	}
	if owner, project := revisions(); owner != 1 || project != 1 {
		t.Fatalf("collection revisions after insert = %d/%d", owner, project)
	}
	if _, err = tx.Exec(ctx, `UPDATE eval_experiments
SET name = 'renamed', revision = revision + 1, updated_at = clock_timestamp()
WHERE project_id = $1`, scope.ProjectID); err != nil {
		t.Fatal(err)
	}
	if inserted, updated := writes(); inserted != 2 || updated != 2 {
		t.Fatalf("updating %d experiments wrote collections %d+%d times, want 2 updates", experiments, inserted, updated)
	}
	if owner, project := revisions(); owner != 2 || project != 2 {
		t.Fatalf("collection revisions after update = %d/%d", owner, project)
	}
	// Neither usage-only updates nor no-op assignments invalidate a list.
	if _, err = tx.Exec(ctx, `UPDATE eval_experiments
SET observed_tokens = observed_tokens + 1, name = name,
    revision = revision + 1, updated_at = clock_timestamp()
WHERE project_id = $1`, scope.ProjectID); err != nil {
		t.Fatal(err)
	}
	if inserted, updated := writes(); inserted != 2 || updated != 2 {
		t.Fatalf("usage or no-op summary update invalidated collections: %d+%d writes", inserted, updated)
	}
	if _, err = tx.Exec(ctx, `SELECT set_config('contractor.eval_purge','on',true)`); err != nil {
		t.Fatal(err)
	}
	if _, err = tx.Exec(ctx, `DELETE FROM eval_experiments WHERE project_id = $1`, scope.ProjectID); err != nil {
		t.Fatal(err)
	}
	if inserted, updated := writes(); inserted != 2 || updated != 4 {
		t.Fatalf("deleting %d experiments wrote collections %d+%d times, want 2 more updates", experiments, inserted, updated)
	}
	// Deleting moves both cursors: a list read before it must reload.
	if owner, project := revisions(); owner != 3 || project != 3 {
		t.Fatalf("collection revisions after delete = %d/%d", owner, project)
	}
}

// A multi-scope statement touches each collection once. Production Project
// purge narrows that to one pair and charges the pair only if it deletes rows.
func TestPostgresDatasetCollectionChargesPerNonemptyBatch(t *testing.T) {
	pool := testPool(t)
	ctx := t.Context()
	setupProject(t, pool, "owner", "one")
	setupProject(t, pool, "owner", "two")
	setupProject(t, pool, "other", "three")
	tx, err := pool.Begin(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer tx.Rollback(ctx)
	if _, err = tx.Exec(ctx, `
SET LOCAL contractor.eval_purge='on';
INSERT INTO eval_dataset_revisions(owner_id,project_id,dataset_id,revision,document,metadata)
SELECT owner_id,project_id,'d','v'||lpad(n::text,4,'0'),'{}','{}'
FROM projects CROSS JOIN generate_series(1,1000)n;`); err != nil {
		t.Fatal(err)
	}
	check := func(revisions, updates int64) {
		t.Helper()
		var count, total, writes int64
		if err := tx.QueryRow(ctx, `SELECT count(*),sum(revision),
    pg_stat_get_xact_tuples_updated('eval_collections'::regclass) FROM eval_collections`).Scan(&count, &total, &writes); err != nil {
			t.Fatal(err)
		}
		if count != 5 || total != revisions || writes != updates {
			t.Fatalf("collections=%d sum=%d writes=%d, want 5/%d/%d", count, total, writes, revisions, updates)
		}
	}
	check(5, 0)
	var rowBytes, triggerBytes int64
	if err := tx.QueryRow(ctx, `SELECT `+purgeRowBytes["eval_dataset_revisions"]+`,
 (SELECT sum(pg_column_size(owner_id)+pg_column_size(project_id)+pg_column_size(revision))
  FROM eval_collections WHERE owner_id='owner' AND project_id IN ('','one'))
 FROM eval_dataset_revisions WHERE project_id='one' LIMIT 1`).Scan(&rowBytes, &triggerBytes); err != nil {
		t.Fatal(err)
	}
	del := purgeDelete("eval_dataset_revisions", "owner_id=$5 AND project_id=$6", "owner", "one")
	step := func(b pg.CleanupBudget, wantRows, wantBytes int64, wantDone bool) {
		t.Helper()
		done, err := pg.DeleteWithinBudget(ctx, tx, &b, del)
		if err != nil || b.Rows != wantRows || b.Bytes != wantBytes || done != wantDone {
			t.Fatalf("pass %+v, done=%t, err=%v, want %d/%d/%t", b, done, err, wantRows, wantBytes, wantDone)
		}
	}
	// A partly spent pass cannot pay just the deleted row without its trigger.
	step(pg.CleanupBudget{Rows: 1, RowLimit: 10, ByteLimit: rowBytes + triggerBytes - 1}, 1, 0, false)
	check(5, 0)
	step(newPurgeBudget(), 1000, 998*rowBytes+triggerBytes, false)
	check(7, 2)
	step(pg.CleanupBudget{Rows: 1, RowLimit: 10, ByteLimit: rowBytes + triggerBytes}, 4, rowBytes+triggerBytes, false)
	check(9, 4)
	step(newPurgeBudget(), 3, rowBytes+triggerBytes, true)
	step(newPurgeBudget(), 0, 0, true)
	check(11, 6)
	if _, err = tx.Exec(ctx, `DELETE FROM eval_dataset_revisions`); err != nil {
		t.Fatal(err)
	}
	check(15, 10)
}
