package postgres

import (
	"math"
	"testing"
)

func TestPostgresStageKnownTokensIncludeSummariesAndSaturate(t *testing.T) {
	f := newKeyedFixture(t)
	if _, err := f.pool.Exec(f.ctx, insertClaimRunSQL, "run", builtInRunRuntimeSnapshot, nil, nil); err != nil {
		t.Fatal(err)
	}
	if _, err := f.pool.Exec(f.ctx, `INSERT INTO stage_executions (
stage_execution_id, run_id, stage_name, attempt, stage_spec_schema_version, stage_spec_snapshot,
stage_context_schema_version, stage_context_snapshot, state, state_reason_code)
VALUES ('stage','run','test',1,'v1','{}','v1','{}','preparing','created')`); err != nil {
		t.Fatal(err)
	}
	if _, err := f.pool.Exec(f.ctx, `INSERT INTO stage_metrics(stage_execution_id,metrics_schema_version,metrics,summary)
VALUES ('stage','v1','{"planner":{"metrics":{"summarizer":{"totalTokens":7}}},
"workers":{"first":{"metrics":{"summarizer":{"totalTokens":13}}},"second":{"metrics":{"summarizer":{"totalTokens":5}}}}}',
'{"totalTokens":120}')`); err != nil {
		t.Fatal(err)
	}
	var total int64
	if err := f.pool.QueryRow(f.ctx, `SELECT known_tokens FROM stage_metrics WHERE stage_execution_id='stage'`).Scan(&total); err != nil || total != 145 {
		t.Fatalf("generated %d, %v", total, err)
	}
	if err := f.pool.QueryRow(f.ctx, `UPDATE stage_metrics SET summary='{"totalTokens":9223372036854775807}' WHERE stage_execution_id='stage' RETURNING known_tokens`).Scan(&total); err != nil || total != math.MaxInt64 {
		t.Fatalf("saturated %d, %v", total, err)
	}
}
