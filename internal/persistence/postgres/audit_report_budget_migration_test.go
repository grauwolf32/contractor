package postgres

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/auditdomain"
)

func TestPostgresReportBudgetMigrationCountsAbandonedPagesWithoutPayloadDuplication(t *testing.T) {
	ctx := t.Context()
	pool, _ := isolatedPools(t, ctx, storageReviewDatabaseURL(t))
	available, err := loadMigrations()
	if err != nil {
		t.Fatal(err)
	}
	if len(available) < 6 || available[5].version != 6 {
		t.Fatal("missing report budget migration")
	}
	if _, err := applyMigrations(ctx, pool, MigrationBudgets{}, available[:5]); err != nil {
		t.Fatal(err)
	}
	tx, err := pool.Begin(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer tx.Rollback(ctx)
	if _, err := tx.Exec(ctx, `INSERT INTO projects(project_id,owner_id,kind,name,request_idempotency_key,request_digest) VALUES('report-budget-project','owner','project','Report migration','report-budget','sha256:'||repeat('a',64));
INSERT INTO artifact_scopes(scope_kind,scope_id) VALUES('project','report-budget-project');
INSERT INTO artifact_blobs(sha256,payload,size_bytes) VALUES(sha256('{}'::bytea),'{}'::bytea,2);
INSERT INTO artifact_versions(version_id,blob_sha256,media_type) VALUES('report-budget-version',sha256('{}'::bytea),'application/json')`); err != nil {
		t.Fatal(err)
	}
	progress := `{"auditRevision":1,"projectRevision":2,"phase":"findings","afterTask":1,"afterId":"","pages":1,"bytes":2,"findings":0}`
	for _, id := range []string{"report-budget-audit", "report-budget-large", "report-budget-null"} {
		var cursor any = progress
		if id == "report-budget-large" {
			cursor = strings.ReplaceAll(strings.ReplaceAll(progress, `"pages":1`, `"pages":2`), `"bytes":2`, `"bytes":4`)
		}
		if id == "report-budget-null" {
			cursor = nil
		}
		if _, err := tx.Exec(ctx, `INSERT INTO audits(audit_id,owner_id,project_id,profile_name,profile_version,profile_digest,profile_snapshot,input_selection,baseline_snapshot,state,max_rounds,batch_size,max_items_per_round,max_items_total,max_submitted_runs,max_item_run_attempts,max_evidence_bytes,started_at,report_progress)
VALUES($1,'owner','report-budget-project','profile','1','sha256:'||repeat('a',64),'{}','{}','{}','finalizing',1,1,10,10,10,1,1024,clock_timestamp(),$2::jsonb)`, id, cursor); err != nil {
			t.Fatal(err)
		}
		if cursor == nil {
			continue
		}
		count := 3
		if id == "report-budget-large" {
			count = 4098
		}
		namespace := auditdomain.ArtifactNamespace(id)
		if _, err := tx.Exec(ctx, `INSERT INTO artifact_bindings(scope_kind,scope_id,namespace,name,current_revision,frozen,retained_revisions,retained_bytes)
SELECT 'project','report-budget-project',$1,CASE WHEN $2=3 THEN (ARRAY['report-a1-p1-page-000000.json','report-a1-p1-page-000001.json','report-a1-p2-page-000000.json'])[n] ELSE 'report-a1-p'||CASE WHEN n<=4096 THEN '1' ELSE '2' END||'-page-'||lpad((CASE WHEN n<=4096 THEN n-1 ELSE n-4097 END)::text,6,'0')||'.json' END,'report-budget-r1',true,1,2 FROM generate_series(1,$2) n`, namespace, count); err != nil {
			t.Fatal(err)
		}
		if _, err := tx.Exec(ctx, `INSERT INTO artifact_binding_revisions(scope_kind,scope_id,namespace,name,revision,version_id)
SELECT scope_kind,scope_id,namespace,name,current_revision,'report-budget-version' FROM artifact_bindings WHERE namespace=$1`, namespace); err != nil {
			t.Fatal(err)
		}
	}
	if err := tx.Commit(ctx); err != nil {
		t.Fatal(err)
	}
	if _, err := applyMigrations(ctx, pool, MigrationBudgets{}, available); err != nil {
		t.Fatal(err)
	}
	for _, id := range []string{"report-budget-audit", "report-budget-large"} {
		var raw []byte
		if err := pool.QueryRow(ctx, `SELECT report_progress FROM audits WHERE audit_id=$1`, id).Scan(&raw); err != nil {
			t.Fatal(err)
		}
		var migrated map[string]int
		// Only the new counters are projected; the original cursor is checked below.
		var fields map[string]json.RawMessage
		if err := json.Unmarshal(raw, &fields); err != nil {
			t.Fatal(err)
		}
		migrated = map[string]int{}
		for _, key := range []string{"totalPages", "totalBytes", "rebuilds"} {
			var n int
			if err := json.Unmarshal(fields[key], &n); err != nil {
				t.Fatal(err)
			}
			migrated[key] = n
		}
		pages, rebuilds := 3, 1
		if id == "report-budget-large" {
			pages, rebuilds = 4097, 1
		}
		if migrated["totalPages"] != pages || migrated["totalBytes"] != pages*2 || migrated["rebuilds"] != rebuilds {
			t.Fatalf("lost logical charge: %s", raw)
		}
		for _, key := range []string{"totalPages", "totalBytes", "rebuilds"} {
			delete(fields, key)
		}
		var original map[string]json.RawMessage
		originalProgress := progress
		if id == "report-budget-large" {
			originalProgress = strings.ReplaceAll(strings.ReplaceAll(progress, `"pages":1`, `"pages":2`), `"bytes":2`, `"bytes":4`)
		}
		if err := json.Unmarshal([]byte(originalProgress), &original); err != nil {
			t.Fatal(err)
		}
		for key, value := range original {
			if string(fields[key]) != string(value) {
				t.Fatalf("migration changed %s", key)
			}
		}
	}
	var untouched bool
	if err := pool.QueryRow(ctx, `SELECT report_progress IS NULL FROM audits WHERE audit_id='report-budget-null'`).Scan(&untouched); err != nil || !untouched {
		t.Fatalf("migration created progress: %v", err)
	}
}
