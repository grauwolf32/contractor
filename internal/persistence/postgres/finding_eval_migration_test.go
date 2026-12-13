package postgres

import "testing"

func TestFindingEvalMigrationRetainsSourceAfterRunDeletion(t *testing.T) {
	f := newHTTPMigrationFixture(t, 1, true)
	versions, err := loadMigrations()
	if err != nil {
		t.Fatal(err)
	}
	if _, err = applyMigrations(f.ctx, f.pool, MigrationBudgets{}, versions[:8]); err != nil {
		t.Fatal(err)
	}
	_, err = f.pool.Exec(f.ctx, `INSERT INTO workflow_runs(run_id, owner_id, project_id, workflow_name, workflow_version,
 workflow_schema_version, workflow_snapshot, runtime_labels, runtime_config_snapshot,
 scheduler_lane_class, state, state_reason_code, started_at, finished_at,metadata_labels)
VALUES ('run','owner','project_http_migration','fixture','1','v1','{}','{}',$1::jsonb,
 'model','succeeded','done',now(),now(),'{"purpose":"eval","eval.id":"experiment","eval.leg":"base","eval.case":"case","eval.sample":"2"}')`, builtInRunRuntimeSnapshot)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = applyMigrations(f.ctx, f.pool, MigrationBudgets{}, versions[:9]); err != nil {
		t.Fatal(err)
	}
	if _, err = f.pool.Exec(f.ctx, `DELETE FROM workflow_runs WHERE run_id='run'`); err != nil {
		t.Fatal(err)
	}
	var ok bool
	err = f.pool.QueryRow(f.ctx, `SELECT s.eval_owner_id='owner' AND s.eval_context='{"managed":false,"evalId":"experiment","variant":"base","caseId":"case","sample":"2"}'::jsonb AND f.revision=7
 FROM project_finding_sources s JOIN project_findings f USING(project_id,finding_id) WHERE s.receipt_id='receipt_0'`).Scan(&ok)
	if err != nil || !ok {
		t.Fatalf("retained attribution = %t, %v", ok, err)
	}
	if _, err = f.pool.Exec(f.ctx, `UPDATE project_finding_sources SET eval_context=NULL,eval_owner_id=NULL WHERE receipt_id='receipt_0'`); err == nil {
		t.Fatal("source lost immutability after upgrade")
	}
}
