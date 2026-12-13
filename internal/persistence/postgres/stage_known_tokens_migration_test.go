package postgres

import (
	"math"
	"testing"
)

func TestStageKnownTokensMigrationIncludesExistingSummaries(t *testing.T) {
	f := newHTTPMigrationFixture(t, 1, true)
	versions, err := loadMigrations()
	if err != nil {
		t.Fatal(err)
	}
	if _, err = applyMigrations(f.ctx, f.pool, MigrationBudgets{}, versions[:9]); err != nil {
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
	if _, err = f.pool.Exec(f.ctx, `INSERT INTO stage_executions (
stage_execution_id, run_id, stage_name, attempt, stage_spec_schema_version, stage_spec_snapshot,
stage_context_schema_version, stage_context_snapshot, state, state_reason_code)
VALUES ('stage','run','test',1,'v1','{}','v1','{}','preparing','created')`); err != nil {
		t.Fatal(err)
	}
	if _, err = f.pool.Exec(f.ctx, `INSERT INTO stage_metrics(stage_execution_id,metrics_schema_version,metrics,summary)
VALUES ('stage','v1','{"planner":{"metrics":{"summarizer":{"totalTokens":7}}},
"workers":{"first":{"metrics":{"summarizer":{"totalTokens":13}}},"second":{"metrics":{"summarizer":{"totalTokens":5}}}}}',
'{"totalTokens":120}')`); err != nil {
		t.Fatal(err)
	}
	if _, err = applyMigrations(f.ctx, f.pool, MigrationBudgets{}, versions[:10]); err != nil {
		t.Fatal(err)
	}
	var total int64
	if err = f.pool.QueryRow(f.ctx, `SELECT known_tokens FROM stage_metrics WHERE stage_execution_id='stage'`).Scan(&total); err != nil || total != 145 {
		t.Fatalf("backfilled %d, %v", total, err)
	}
	if err = f.pool.QueryRow(f.ctx, `UPDATE stage_metrics SET summary='{"totalTokens":9223372036854775807}' WHERE stage_execution_id='stage' RETURNING known_tokens`).Scan(&total); err != nil || total != math.MaxInt64 {
		t.Fatalf("saturated %d, %v", total, err)
	}
}
