package postgres_test

import (
	"bytes"
	"crypto/sha256"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/grauwolf32/contractor/internal/artifacts/blob/backends/filesystem"
	artifactpostgres "github.com/grauwolf32/contractor/internal/artifacts/postgres"
	"github.com/grauwolf32/contractor/internal/auditdomain"
	"github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/grauwolf32/contractor/internal/persistence/postgrestest"
)

// An abandoned inline generation and an active filesystem checkpoint. A
// separately retained version shares one blob with the abandoned generation.
func TestPostgresReportPageMigration(t *testing.T) {
	ctx := t.Context()
	pool := postgrestest.NewPool(t, ctx, "", postgrestest.Options{})
	postgres.ApplyMigrationsBefore(t, pool, "audit_report_pages")
	exec := func(statement string, args ...any) {
		t.Helper()
		if _, err := pool.Exec(ctx, statement, args...); err != nil {
			t.Fatal(err)
		}
	}
	path, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	fs, err := filesystem.Open(ctx, path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = fs.Close() })
	first := []byte(`{"kind":"tasks","entries":[]}`)
	current := []byte("{\"kind\":\"tasks\", \"entries\":[]}\n")
	object, err := fs.Store(ctx, current)
	if err != nil {
		t.Fatal(err)
	}
	cursor := fmt.Sprintf(`{"auditRevision":2,"projectRevision":8,"phase":"executions","afterTask":0,"afterId":"","pages":1,"bytes":%d,"findings":0,"rebuilds":1,"totalPages":2,"totalBytes":%d}`, len(current), len(first)+len(current))
	exec(`INSERT INTO projects(project_id,owner_id,kind,name,request_idempotency_key,request_digest)
	      VALUES ('project','owner','project','pages','create','sha256:'||repeat('1',64))`)
	exec(`INSERT INTO audits(audit_id,owner_id,project_id,profile_name,profile_version,profile_digest,profile_snapshot,
	      input_selection,baseline_snapshot,state,revision,dispatch_state,hold_state,started_at,
	      max_rounds,batch_size,max_items_per_round,max_items_total,max_submitted_runs,max_item_run_attempts,max_evidence_bytes,report_progress)
	      VALUES ('audit','owner','project','profile','1','sha256:'||repeat('1',64),'{}','{}','{}',
	      'finalizing',2,'closed','released',now(),1,1,1,1,1,1,1000,$1)`, cursor)
	exec(`INSERT INTO artifact_scopes(scope_kind,scope_id) VALUES ('project','project')`)
	exec(`INSERT INTO artifact_blobs(sha256,payload,size_bytes,backend,object_key)
	      VALUES (sha256($1::bytea),$1,octet_length($1::bytea),'postgresql',NULL),($2,NULL,$3,'filesystem',$4)`, first, object.Digest, object.Size, object.Key)
	for i, data := range [][]byte{first, current, first} {
		namespace := auditdomain.ArtifactNamespace("audit")
		name := fmt.Sprintf("report-a2-p%d-page-000000.json", 7+i)
		if i == 2 {
			namespace = "inputs"
		}
		version := fmt.Sprintf("version-%d", i)
		digest := sha256.Sum256(data)
		exec(`INSERT INTO artifact_versions(version_id,blob_sha256,media_type) VALUES($1,$2,'application/json')`, version, digest[:])
		exec(`INSERT INTO artifact_binding_revisions(scope_kind,scope_id,namespace,name,revision,version_id)
		      VALUES ('project','project',$1,$2,'r1',$3)`, namespace, name, version)
		exec(`INSERT INTO artifact_bindings(scope_kind,scope_id,namespace,name,current_revision,frozen,retained_revisions,retained_bytes)
		      VALUES ('project','project',$1,$2,'r1',true,1,$3)`, namespace, name, len(data))
	}

	migrate := func(root string) error {
		_, err := postgres.ApplyMigrations(ctx, pool, postgres.MigrationBudgets{}, fixtureAllocation, artifactpostgres.StageMigrationBlobs(root))
		return err
	}
	blocked := func(root, reason string) {
		t.Helper()
		if err := migrate(root); err == nil {
			t.Fatalf("migration accepted %s", reason)
		}
		var unchanged bool
		if err := pool.QueryRow(ctx, `SELECT to_regclass('audit_report_pages') IS NULL
		      AND NOT EXISTS (SELECT FROM contractor_schema_migrations WHERE name LIKE '%_audit_report_pages.sql')
		      AND (SELECT count(*) FROM artifact_bindings)=3
		      AND (SELECT count(*) FROM artifact_binding_revisions)=3
		      AND (SELECT count(*) FROM artifact_blobs)=2`).Scan(&unchanged); err != nil || !unchanged {
			t.Fatalf("failed %s migration changed source data or ledger: %v", reason, err)
		}
	}
	blocked("", "missing filesystem")
	file := filepath.Join(path, object.Key)
	if err := os.WriteFile(file, bytes.Repeat([]byte("X"), len(current)), 0600); err != nil {
		t.Fatal(err)
	}
	blocked(path, "digest mismatch")
	if err := os.WriteFile(file, current, 0600); err != nil {
		t.Fatal(err)
	}
	exec(`UPDATE artifact_binding_revisions SET hold_count=1 WHERE version_id='version-0'`)
	blocked(path, "held page")
	exec(`UPDATE artifact_binding_revisions SET hold_count=0 WHERE version_id='version-0'`)
	exec(`UPDATE audits SET report_progress=jsonb_set(report_progress,'{totalBytes}','1')`)
	blocked(path, "inconsistent cumulative charge")
	exec(`UPDATE audits SET report_progress=$1`, cursor)
	if err := migrate(path); err != nil {
		t.Fatal(err)
	}
	if err := migrate(""); err != nil {
		t.Fatalf("replayed migration needed filesystem: %v", err)
	}
	var exact bool
	if err := pool.QueryRow(ctx, `SELECT (SELECT report_progress=$1::jsonb FROM audits WHERE audit_id='audit')
	 AND (SELECT array_agg(payload ORDER BY project_revision) = ARRAY[$2::bytea,$3::bytea]
	            AND bool_and(audit_revision=2 AND ordinal=0 AND size_bytes=octet_length(payload) AND sha256=sha256(payload))
	            AND array_agg(project_revision ORDER BY project_revision)=ARRAY[7,8]::bigint[] FROM audit_report_pages WHERE audit_id='audit')
	 AND (SELECT count(*)=1 AND bool_and(namespace='inputs') FROM artifact_bindings)
	 AND (SELECT count(*)=1 AND bool_and(namespace='inputs') FROM artifact_binding_revisions)
	 AND (SELECT count(*)=1 AND bool_and(version_id='version-2') FROM artifact_versions)
	 AND (SELECT count(*)=1 AND bool_and(payload=$2) FROM artifact_blobs)`, cursor, first, current).Scan(&exact); err != nil || !exact {
		t.Fatalf("migration changed cursor, page bytes or unrelated user material: %v", err)
	}
	if data, err := fs.Read(ctx, object); err != nil || !bytes.Equal(data, current) {
		t.Fatalf("migration modified a filesystem object: %v", err)
	}
}
