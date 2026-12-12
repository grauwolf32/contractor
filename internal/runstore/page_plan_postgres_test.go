package runstore

import (
	"encoding/json"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/persistence/explaintest"
	"github.com/grauwolf32/contractor/internal/runtimeconfig/runtimeconfigtest"
)

func TestPostgresRunAndQueuePagesSeekInBothPlans(t *testing.T) {
	ctx := t.Context()
	pool := isolatedRunStorePool(t, ctx)
	snapshot, err := json.Marshal(runtimeconfigtest.BuiltInRunSnapshot())
	if err != nil {
		t.Fatal(err)
	}
	if _, err = pool.Exec(ctx, `INSERT INTO projects(project_id,owner_id,kind,name,request_idempotency_key,request_digest)
SELECT 'p-'||i,'owner','project','Fixture','key-'||i,'sha256:'||repeat('a',64) FROM generate_series(0,99)i`); err != nil {
		t.Fatal(err)
	}
	loadWithoutLifecycleEvents(t, ctx, pool, "workflow_runs", "workflow_runs_capture_lifecycle_event", `
INSERT INTO workflow_runs(run_id,owner_id,project_id,workflow_name,workflow_version,workflow_schema_version,
 workflow_snapshot,runtime_labels,runtime_config_snapshot,state,state_reason_code,scheduler_lane_class,created_at)
SELECT 'run-'||i,'owner','p-'||(i%100),'fixture','1','contractor/v1alpha1','{}','{}',$1::jsonb,
 'pending','queued','model',timestamptz '2026-09-01 00:00:00+00' + i*interval '1 second'
FROM generate_series(1,10000)i`, snapshot)
	start := time.Date(2026, 9, 1, 0, 0, 0, 0, time.UTC)
	before, after := start.Add(1000*time.Second), start.Add(9000*time.Second)
	for _, mode := range explaintest.Modes {
		for _, tc := range []struct {
			query string
			args  []any
			want  int64
		}{
			{listProjectRunsSQL, []any{"owner", nil, before, "run-1000", 51, "{}", "{}", "p-0", nil}, 9},
			{listRunQueueSQL, []any{"owner", nil, nil, after, "run-9000", 51}, 51},
		} {
			plan, err := explaintest.ExplainPrepared(ctx, pool, mode, tc.query, tc.args...)
			if err != nil {
				t.Fatal(err)
			}
			if n := plan.Reads.Of("workflow_runs"); n < tc.want || n > tc.want+8 {
				t.Fatalf("%s read %d runs for %d rows: %s", mode, n, tc.want, plan.Plan)
			}
		}
	}
	store := NewPostgresStore(pool, nil)
	id := "p-0"
	rows, err := store.ListRuns(ctx, ListRunsParams{OwnerID: "owner", ProjectID: &id, BeforeCreatedAt: &before, BeforeRunID: "run-1000", Limit: 51})
	if err != nil || len(rows) != 9 || rows[0].RunID != "run-900" || rows[8].RunID != "run-100" {
		t.Fatalf("runs: %d, %v", len(rows), err)
	}
	queue, err := store.ListRunQueue(ctx, ListRunQueueParams{OwnerID: "owner", AfterCreatedAt: &after, AfterRunID: "run-9000", Limit: 51})
	if err != nil || len(queue) != 51 || queue[0].RunID != "run-9001" || queue[50].RunID != "run-9051" {
		t.Fatalf("queue: %d, %v", len(queue), err)
	}
}
