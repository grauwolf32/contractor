package postgres

import (
	"testing"
	"time"
)

// Run claims and request receipts are optional, but never partial.
const insertClaimRunSQL = `
INSERT INTO workflow_runs(run_id, owner_id, workflow_name, workflow_version, workflow_schema_version,
 workflow_snapshot, runtime_labels, runtime_config_snapshot, scheduler_lane_class, state, state_reason_code,
 request_idempotency_key,request_digest)
VALUES ($1,'owner','fixture','1','v1','{}','{}',$2::jsonb,'model','pending','queued',$3,$4)`

func TestPostgresRejectsPartialClaimsAndRequestKeys(t *testing.T) {
	f := newKeyedFixture(t)
	exec := func(sql string, args ...any) error {
		t.Helper()
		tag, err := f.pool.Exec(f.ctx, sql, args...)
		if err == nil && tag.RowsAffected() != 1 {
			t.Fatalf("expected one affected row, got %s", tag)
		}
		return err
	}
	insert := func(id string, key, digest any) error {
		return exec(insertClaimRunSQL, id, builtInRunRuntimeSnapshot, key, digest)
	}
	assertSQLState(t, insert("missing-key", nil, keyedDigest("d")), SQLStateCheckViolation)
	assertSQLState(t, insert("missing-digest", "create", nil), SQLStateCheckViolation)
	for _, err := range []error{
		insert("unkeyed", nil, nil), insert("keyed", "create", keyedDigest("d")),
		exec(`INSERT INTO audit_controller_claims(audit_id) VALUES('keyed-audit')`),
		exec(`INSERT INTO eval_controller_claims(experiment_id) VALUES('keyed-experiment')`),
		exec(`UPDATE projects SET lifecycle_state='deleting',deletion_phase='cancelling',deletion_requested_at=now(),
 revision=revision+1,updated_at=clock_timestamp() WHERE project_id='keyed-project'`),
	} {
		if err != nil {
			t.Fatal(err)
		}
	}
	now := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	later := now.Add(time.Minute)
	for _, sql := range []string{
		"UPDATE audit_controller_claims SET holder_id=$1,claimed_at=$2,expires_at=$3",
		"UPDATE eval_controller_claims SET holder_id=$1,claimed_at=$2,expires_at=$3",
		"UPDATE workflow_runs SET scheduler_claim_id=$1,scheduler_claimed_at=$2,scheduler_claim_expires_at=$3 WHERE run_id='keyed'",
		"UPDATE projects SET deletion_claim_id=$1,deletion_claimed_at=$2,deletion_claim_expires_at=$3 WHERE project_id='keyed-project'",
	} {
		for _, args := range [][]any{{"h", now, nil}, {"h", nil, later}, {"h", nil, nil}, {nil, now, later}, {nil, now, nil}, {nil, nil, later}, {"h", now, now}, {"h", later, now}} {
			assertSQLState(t, exec(sql, args...), SQLStateCheckViolation)
		}
		if err := exec(sql, "h", now, later); err != nil {
			t.Fatal(err)
		}
		if err := exec(sql, nil, nil, nil); err != nil {
			t.Fatal(err)
		}
	}
}

func TestPostgresIncompleteRunBlocksUpgradeAtomically(t *testing.T) {
	ctx := t.Context()
	pool, _ := isolatedPools(t, ctx, storageReviewDatabaseURL(t))
	versions, err := loadMigrations()
	if err != nil {
		t.Fatal(err)
	}
	if len(versions) < 8 || versions[7].version != 8 {
		t.Fatal("missing bounded cleanup migration")
	}
	if _, err = applyMigrations(ctx, pool, MigrationBudgets{}, versions[:7]); err != nil {
		t.Fatal(err)
	}
	if _, err = pool.Exec(ctx, insertClaimRunSQL, "run", builtInRunRuntimeSnapshot, "key", nil); err != nil {
		t.Fatal(err)
	}
	_, err = applyMigrations(ctx, pool, MigrationBudgets{}, versions[:8])
	assertSQLState(t, err, SQLStateCheckViolation)
	var ok bool
	err = pool.QueryRow(ctx, `SELECT
 (SELECT max(version) FROM contractor_schema_migrations)=7
 AND NOT EXISTS(SELECT 1 FROM pg_constraint WHERE conrelid='projects'::regclass AND conname='projects_deletion_claim_shape')
 AND EXISTS(SELECT 1 FROM workflow_runs WHERE run_id='run' AND request_idempotency_key='key' AND request_digest IS NULL)`).Scan(&ok)
	if err != nil || !ok {
		t.Fatalf("upgrade changed data or schema: %v, %v", ok, err)
	}
}

// A foreign-key probe runs once per eviction. Counting the referencing table
// catches an owner-wide prefix scan even if the DELETE itself is indexed.
func TestPostgresHistoryEvictionSeeksExactPublicationTarget(t *testing.T) {
	f := newKeyedFixture(t)
	ctx, pool := f.ctx, f.pool
	_, err := pool.Exec(ctx, `
INSERT INTO workflow_runs(run_id, owner_id, project_id, workflow_name, workflow_version,
 workflow_schema_version, workflow_snapshot, runtime_labels, runtime_config_snapshot,
 scheduler_lane_class, state, state_reason_code, started_at, finished_at)
SELECT 'r-'||i,'owner','keyed-project','fixture','1','v1','{}','{}',$1::jsonb,
 'model','succeeded','done',now(),now() FROM generate_series(1,128)i`, builtInRunRuntimeSnapshot)
	if err != nil {
		t.Fatal(err)
	}
	_, err = pool.Exec(ctx, `
INSERT INTO artifact_blobs(sha256,size_bytes,payload) VALUES(sha256('abc'::bytea),3,'abc'::bytea);
INSERT INTO artifact_versions(version_id,blob_sha256,media_type) VALUES('v',sha256('abc'::bytea),'text/plain');
INSERT INTO artifact_scopes(scope_kind,scope_id) SELECT 'run',run_id FROM workflow_runs;
INSERT INTO artifact_scopes(scope_kind,scope_id) VALUES('project','keyed-project');
INSERT INTO artifact_binding_revisions(scope_kind,scope_id,namespace,name,revision,version_id)
 SELECT scope_kind,scope_id,'outputs','file-'||i,'rev','v' FROM artifact_scopes CROSS JOIN generate_series(1,16)i;
INSERT INTO artifact_binding_revisions(scope_kind,scope_id,namespace,name,revision,version_id)
 SELECT 'project','keyed-project','inputs','book','rev-'||i,'v' FROM generate_series(1,33)i;
INSERT INTO artifact_bindings(scope_kind,scope_id,namespace,name,current_revision,frozen,retained_revisions,retained_bytes)
 SELECT scope_kind,scope_id,namespace,name,revision,scope_kind='run',1,3 FROM artifact_binding_revisions WHERE namespace='outputs';
INSERT INTO artifact_bindings(scope_kind,scope_id,namespace,name,current_revision,retained_revisions,retained_bytes)
 VALUES ('project','keyed-project','inputs','book','rev-33',33,99);
INSERT INTO workflow_run_output_publications(run_id,project_id,output_name,status,source_namespace,source_name,
 source_revision,target_namespace,target_name,target_revision)
 SELECT run_id,project_id,'file-'||i,CASE WHEN run_id='r-1' THEN 'published' ELSE 'already_present' END,
 'outputs','file-'||i,'rev','outputs','file-'||i,CASE WHEN run_id='r-1' THEN 'rev' END
 FROM workflow_runs CROSS JOIN generate_series(1,16)i;
ANALYZE workflow_run_output_publications;
ANALYZE artifact_binding_revisions`)
	if err != nil {
		t.Fatal(err)
	}
	tx, err := pool.Begin(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer tx.Rollback(ctx)
	if _, err = tx.Exec(ctx, `SET LOCAL contractor.artifact_retention='evict'`); err != nil {
		t.Fatal(err)
	}
	tag, err := tx.Exec(ctx, `DELETE FROM artifact_binding_revisions
 WHERE scope_kind='project' AND scope_id='keyed-project' AND namespace='inputs' AND name='book'
 AND revision<>'rev-33' AND hold_count=0`)
	if err != nil || tag.RowsAffected() != 32 {
		t.Fatalf("eviction: %s, %v", tag, err)
	}
	var reads, probes int64
	err = tx.QueryRow(ctx, `SELECT seq_tup_read+idx_tup_fetch,idx_scan FROM pg_stat_xact_user_tables
 WHERE relid='workflow_run_output_publications'::regclass`).Scan(&reads, &probes)
	if err != nil || reads > 64 || probes < 32 {
		t.Fatalf("eviction read %d receipts in %d probes: %v", reads, probes, err)
	}
}
