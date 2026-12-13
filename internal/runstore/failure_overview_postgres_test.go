package runstore

import (
	"encoding/json"
	"testing"
	"time"

	"github.com/jackc/pgx/v5/pgxpool"

	"github.com/grauwolf32/contractor/internal/contracts/reporting"
	"github.com/grauwolf32/contractor/internal/runtimeconfig/runtimeconfigtest"
)

func seedRunAnalytics(t *testing.T, pool *pgxpool.Pool) (*PostgresStore, time.Time, []byte) {
	t.Helper()
	ctx := t.Context()
	snapshot, err := json.Marshal(runtimeconfigtest.BuiltInRunSnapshot())
	if err != nil {
		t.Fatal(err)
	}
	at := time.Date(2026, 12, 13, 13, 30, 0, 0, time.UTC)
	total := func(source, amount string, calls int64) []byte {
		cost := reporting.NewLLMCostTotals(false)
		c := reporting.CostContribution{Complete: true, ReportID: "report", ReceivedAt: at, ModelCalls: calls, Cost: &reporting.LLMCost{Currency: "USD", Calls: calls, Groups: []reporting.LLMCostGroup{{Source: source, Calls: 1, Model: "model", Phase: "main", Amount: amount}}}}
		if e := cost.ReplaceCostContribution(nil, &c, "planner", false, at); e != nil {
			t.Fatal(e)
		}
		data, e := json.Marshal(cost)
		if e != nil {
			t.Fatal(e)
		}
		return data
	}
	if _, err = pool.Exec(ctx, `INSERT INTO projects(project_id,owner_id,kind,name,request_idempotency_key,request_digest)
 VALUES ('shop','owner','project','Shop','key','sha256:'||repeat('a',64))`); err != nil {
		t.Fatal(err)
	}
	loadWithoutLifecycleEvents(t, ctx, pool, "workflow_runs", "workflow_runs_capture_lifecycle_event", `
 INSERT INTO workflow_runs(run_id,owner_id,project_id,workflow_name,workflow_version,workflow_schema_version,workflow_snapshot,runtime_labels,runtime_config_snapshot,state,state_reason_code,scheduler_lane_class,created_at,finished_at,llm_cost,metadata_labels,cancellation_schema_version,run_cancellation)
 SELECT 'run-'||i,CASE WHEN i=10 THEN 'other' ELSE 'owner' END,
 CASE WHEN i<=5 THEN 'shop' END,'example','1','contractor/v1alpha1','{}','{}',$1::jsonb,
 CASE WHEN i IN (4,7) THEN 'succeeded' WHEN i=5 THEN 'cancelled' ELSE 'failed' END,
 CASE WHEN i=3 THEN 'workflow_succeeded' ELSE 'worker_deadline_exceeded' END,'model',
 $2::timestamptz-interval '60 days',
 CASE WHEN i IN (6,7) THEN $2::timestamptz-interval '7 days' WHEN i=8 THEN $2::timestamptz-interval '34 days' WHEN i=9 THEN $2::timestamptz+interval '1 second' ELSE $2 END,
 CASE WHEN i=3 THEN NULL WHEN i=2 THEN $4::jsonb ELSE $3::jsonb END,
 CASE WHEN i=11 THEN '{"purpose":"eval"}'::jsonb ELSE '{}'::jsonb END,
 CASE WHEN i=5 THEN 'v1' END,CASE WHEN i=5 THEN '{"code":"user_cancelled","requestedAt":"2026-12-13T10:00:00Z"}'::jsonb END
 FROM generate_series(1,11)i`, snapshot, at, total("provider", "0.1", 1), total("gateway", "0.200000000000000001", 2))
	return NewPostgresStore(pool, nil), at, snapshot
}
func TestPostgresRunFailures(t *testing.T) {
	ctx := t.Context()
	pool := isolatedRunStorePool(t, ctx)
	store, at, snapshot := seedRunAnalytics(t, pool)
	q := FailureQuery{OwnerID: "owner", AsOf: at, Days: 7, Limit: 2}
	read := func() FailureOverview {
		v, e := store.RunFailures(ctx, q)
		if e != nil {
			t.Fatal(e)
		}
		return v
	}
	v := read()
	if v.Failed != 3 || v.Succeeded != 1 || v.Cancelled != 1 || v.PreviousFailed != 1 || v.PreviousSucceeded != 1 || v.AffectedProjects != 1 || v.ProjectCount != 1 || len(v.Items) != 2 || len(v.Daily) != 7 || v.Daily[6].Failed != 3 || len(v.Causes) != 2 || v.Causes[0].Failed != 2 || v.Causes[1].Key != "unknown" {
		t.Fatalf("overview: %+v", v)
	}
	if top := v.Causes[0].TopProject; top == nil || top.Name != "Shop" || top.Failed != 2 {
		t.Fatalf("concentration: %+v", top)
	}
	if v.Spend.Amount == nil || *v.Spend.Amount != "0.300000000000000001" || v.Spend.Basis != "mixed" || v.Spend.Partial != 1 || v.Spend.Unavailable != 1 || v.Items[0].Amount != nil || v.Items[1].Coverage != "partial" {
		t.Fatalf("costs: %+v", v)
	}
	q.Before = &v.Items[1].FinishedAt
	q.BeforeID = v.Items[1].RunID
	if next := read(); len(next.Items) != 1 || next.Items[0].RunID != "run-1" || next.Failed != 3 {
		t.Fatalf("next: %+v", next)
	}
	q.Before = nil
	q.BeforeID = ""
	q.Cause = "unknown"
	if group := read(); len(group.Items) != 1 || group.Items[0].RunID != "run-3" || group.Failed != 3 {
		t.Fatalf("group: %+v", group)
	}
	q.Cause = ""
	q.Scope = "eval"
	if eval := read(); eval.Failed != 1 || eval.Items[0].RunID != "run-11" {
		t.Fatalf("eval: %+v", eval)
	}
	q.Scope, q.Days = "all", 7
	if v := read(); v.Failed != 4 || v.ByScope["project"] != 3 || v.ByScope["eval"] != 1 {
		t.Fatalf("combined cohort: %+v", v)
	}
	q.Scope = "project"
	q.ProjectID = "absent"
	if empty := read(); empty.Failed != 0 || empty.Spend.Amount == nil || *empty.Spend.Amount != "0" || len(empty.Items) != 0 || len(empty.Daily) != 7 {
		t.Fatalf("empty: %+v", empty)
	}
	q.ProjectID = ""
	q.Days = 30
	if month := read(); len(month.Daily) != 30 || month.Failed != 4 || month.PreviousFailed != 1 {
		t.Fatalf("month: %+v", month)
	}

	seedManyTerminalRuns(t, pool, snapshot, at)
	q.OwnerID = "many"
	q.Cause = "~other"
	v = read()
	if v.Failed != 1000 || len(v.Causes) != 7 || v.Causes[6].Key != "~other" || v.Causes[6].Failed != 400 ||
		v.Causes[6].Spend.Amount != nil || v.Spend.Amount == nil || *v.Spend.Amount != "0" || v.Spend.Unavailable != 999 ||
		len(v.Items) != 2 || v.Items[0].Code != "reason_9" {
		t.Fatalf("grouped failures: %+v", v)
	}
}

func seedManyTerminalRuns(t *testing.T, pool *pgxpool.Pool, snapshot []byte, at time.Time) {
	t.Helper()
	ctx := t.Context()
	// Ten equally frequent causes force a deterministic tail group. A run
	// with no scheduled work and an empty ledger is a known zero.
	loadWithoutLifecycleEvents(t, ctx, pool, "workflow_runs", "workflow_runs_capture_lifecycle_event", `
 INSERT INTO workflow_runs(run_id,owner_id,workflow_name,workflow_version,workflow_schema_version,workflow_snapshot,runtime_labels,runtime_config_snapshot,state,state_reason_code,scheduler_lane_class,created_at,finished_at,llm_cost)
 SELECT 'many-'||i,'many','example','1','contractor/v1alpha1','{}','{}',$1::jsonb,
 'failed','reason_'||(i%10),'model',$2::timestamptz-interval '1 minute',$2,
 CASE WHEN i=10 THEN '{}'::jsonb END
 FROM generate_series(1,1000)i`, snapshot, at)
}
