package evalstore

import (
	"encoding/json"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/contracts/reporting"
)

func TestSharedExperimentCostFromParentExecutions(t *testing.T) {
	f := newRecoveryFixture(t)
	ctx := t.Context()
	store := NewPostgresStore(f.pool, artifactpgtest.NewStorage())
	get := func() ExperimentCost {
		t.Helper()
		v, err := store.ExperimentCost(ctx, f.scope.OwnerID, f.experiment.ID)
		if err != nil {
			t.Fatal(err)
		}
		return v
	}
	if _, err := store.ExperimentCost(ctx, "different-owner", f.experiment.ID); !code(err, "eval_not_found") {
		t.Fatalf("foreign owner got %v", err)
	}
	v := get()
	if v.Total.Amount != nil || v.Total.Coverage != "unavailable" || !v.Total.Pending || v.Total.Executions != 1 || len(v.Variants) != 2 {
		t.Fatalf("unresolved intent: %+v", v)
	}
	for _, arm := range v.Variants {
		if arm.Executions == 0 && (arm.Amount == nil || *arm.Amount != "0" || arm.Coverage != "complete") {
			t.Fatalf("unstarted arm: %+v", arm)
		}
	}
	const run = "cost-run"
	f.run(t, run, "succeeded")
	mustTx(t, f.pool, func(s *Store) error { return f.recover(s).BindExecution(ctx, run) })
	v = get()
	if v.Total.Amount == nil || *v.Total.Amount != "0" || v.Total.Pending {
		t.Fatalf("empty terminal parent: %+v", v.Total)
	}
	now := time.Now().UTC()
	total := reporting.NewLLMCostTotals(false)
	// Price one call from a report with two model calls; keep the exact provider fraction.
	report := reporting.CostContribution{ReportID: "usage", ReceivedAt: now, Complete: true, ModelCalls: 2,
		Cost: &reporting.LLMCost{Currency: "USD", Calls: 2, Groups: []reporting.LLMCostGroup{{Model: "model", Phase: "main", Source: "provider", Calls: 1, Amount: "0.000000000000000003"}}}}
	if err := total.ReplaceCostContribution(nil, &report, "worker", false, now); err != nil {
		t.Fatal(err)
	}
	encoded, err := json.Marshal(total)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = f.pool.Exec(ctx, `UPDATE workflow_runs SET llm_cost=$2::jsonb WHERE run_id=$1`, run, encoded); err != nil {
		t.Fatal(err)
	}
	native := reporting.BuildLLMCostSummary("run", run, total, false, true, now)
	v = get()
	if v.Total.Amount == nil || native.Amount == nil || *v.Total.Amount != *native.Amount || v.Total.Coverage != native.Coverage || v.Total.Basis != native.Basis || v.Total.Priced != 1 {
		t.Fatalf("experiment and Run pricing disagree: %+v / %+v", v, native)
	}
}
