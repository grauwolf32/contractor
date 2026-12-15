package runstore

import (
	"fmt"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/contracts/reporting"
)

func TestPostgresRunSpendPartialPhasesKeepMeasuredZero(t *testing.T) {
	ctx := t.Context()
	pool := isolatedRunStorePool(t, ctx)
	store, at, _ := seedRunAnalytics(t, pool)
	phase := reporting.WorkerModelUsage{ModelCalls: 1, InputTokens: 8, TokenUsageUnavailable: 1}
	calls, input, zero := int64(2), int64(16), int64(0)
	m := reporting.ExecutionMetrics{
		Tools:      map[string]reporting.ToolMetrics{},
		ModelCalls: &calls, InputTokens: &input, OutputTokens: &zero,
		ModelPhases: &reporting.WorkerModelPhases{Main: phase, Finalization: phase},
		PhaseModels: map[string]string{"main": "primary", "finalization": "primary"},
	}
	for _, tc := range []struct {
		model, input string
		same         bool
	}{{"primary", "16", true}, {"secondary", "8", false}} {
		t.Run(tc.model, func(t *testing.T) {
			m.PhaseModels["finalization"] = tc.model
			if err := m.Validate(); err != nil {
				t.Fatal(err)
			}
			c := reporting.CostContribution{Complete: true, ReportID: "two-phases", ReceivedAt: at,
				ModelCalls: calls, Usage: m.TokenContribution(),
				Cost: &reporting.LLMCost{Calls: calls, Currency: "USD", Groups: []reporting.LLMCostGroup{}},
			}
			ledger, err := reporting.UpdateRunLLMCostTotals([]byte("{}"), reporting.CostDelta{Role: "worker", Next: &c}, false)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := pool.Exec(ctx, "UPDATE workflow_runs SET llm_cost=$1::jsonb WHERE run_id='run-1'", ledger.JSON()); err != nil {
				t.Fatal(err)
			}
			for _, check := range []struct {
				group, key, input string
				wantZero          bool
			}{
				{"run", "run-1", "16", true},
				{"model", "model:primary", tc.input, tc.same},
			} {
				group, key := check.group, check.key
				q := SpendQuery{OwnerID: "owner", End: at.Add(time.Second), Days: 7, Group: group, Order: "spend", Limit: 100}
				rows, err := store.RunSpend(ctx, q)
				if err != nil {
					t.Fatal(err)
				}
				var usage *SpendUsage
				for _, row := range rows.Items {
					if row.Key == key {
						usage = row.Usage
					}
				}
				if usage == nil || usage.Coverage != "partial" || usage.Input == nil || *usage.Input != check.input ||
					(usage.Output != nil) != check.wantZero || usage.Output != nil && *usage.Output != "0" || usage.Total != nil {
					t.Errorf("%s lost partial usage: %+v", key, usage)
				}
			}
		})
	}
}

func TestPostgresRunSpendModelTokens(t *testing.T) {
	ctx := t.Context()
	pool := isolatedRunStorePool(t, ctx)
	store, at, _ := seedRunAnalytics(t, pool)
	q := SpendQuery{OwnerID: "owner", End: at.Add(time.Second), Days: 7, Group: "model", Order: "spend", Limit: 100}
	read := func() SpendOverview {
		t.Helper()
		v, err := store.RunSpend(ctx, q)
		if err != nil {
			t.Fatal(err)
		}
		return v
	}
	seed := func(id string, models []string) {
		t.Helper()
		raw := []byte("{}")
		for i, name := range models {
			in, out, total := int64(100), int64(20), int64(120)
			cost := &reporting.LLMCost{Calls: 1, Currency: "USD", Groups: []reporting.LLMCostGroup{}}
			if i == 0 {
				in, out, total = 900, 100, 1000
				cost.Groups = []reporting.LLMCostGroup{{Source: "provider", Model: name, Phase: "main", Calls: 1, Amount: "0.2"}}
			}
			calls := int64(1)
			phase := reporting.WorkerModelUsage{ModelCalls: 1, InputTokens: uint64(in), OutputTokens: uint64(out), TotalTokens: uint64(total)}
			m := reporting.ExecutionMetrics{ModelCalls: &calls, InputTokens: &in, OutputTokens: &out, TotalTokens: &total, ModelPhases: &reporting.WorkerModelPhases{Main: phase}, PhaseModels: map[string]string{"main": name}}
			if i == 0 {
				m.PromptCache = map[string]reporting.PromptCacheHits{"main": {Hits: 1, CachedInputTokens: 720}}
			}
			if name == "" {
				m.PhaseModels = nil
			}
			c := reporting.CostContribution{
				Complete: true, ReportID: fmt.Sprint(i), ReceivedAt: at, ModelCalls: 1,
				Cost: cost, Usage: m.TokenContribution(),
			}
			next, err := reporting.UpdateRunLLMCostTotals(raw, reporting.CostDelta{Role: "worker", Next: &c}, false)
			if err != nil {
				t.Fatal(err)
			}
			raw = []byte(next.JSON())
		}
		if _, err := pool.Exec(ctx, "UPDATE workflow_runs SET llm_cost=$2::jsonb WHERE run_id=$1", id, raw); err != nil {
			t.Fatal(err)
		}
	}
	seed("run-1", []string{"A", "B"})
	seed("run-10", []string{"foreign"})
	rows := read()
	if c := rows.PromptCache; c == nil || c.Hits != "1" || c.Calls != "2" || c.InputTokens != "1000" || c.CachedInputTokens != "720" || c.Coverage != "partial" {
		t.Fatalf("owner and period cache totals: %+v", c)
	}
	if len(rows.Items) != 3 {
		t.Fatalf("expected legacy and two selected models: %+v", rows.Items)
	}
	for _, item := range rows.Items {
		u := item.Usage
		switch item.Key {
		case "model:A":
			if c := u.PromptCache; c == nil || c.Hits != "1" || c.InputTokens != "900" || c.CachedInputTokens != "720" || c.Coverage != "complete" {
				t.Fatalf("priced cache: %+v", c)
			}
			if u == nil || u.Coverage != "complete" || *u.Total != "1000" || *item.Current.Amount != "0.2" {
				t.Fatalf("priced: %+v", item)
			}
		case "model:B":
			if c := u.PromptCache; c == nil || c.Hits != "0" || c.InputTokens != "100" || c.CachedInputTokens != "0" || c.Coverage != "complete" {
				t.Fatalf("unpriced cache miss: %+v", c)
			}
			if u == nil || u.Coverage != "complete" || *u.Total != "120" || item.Current.Amount != nil || item.Current.Unavailable != 1 {
				t.Fatalf("unpriced: %+v", item)
			}
		case "model:model":
			if u == nil || u.Coverage != "unavailable" || u.Total != nil {
				t.Fatal("invented legacy tokens")
			}
		default:
			t.Fatalf("foreign model: %s", item.Key)
		}
	}
	q.Group, q.Facet, q.Value = "run", "model", "model:B"
	selected := read()
	if len(selected.Items) != 1 || selected.Items[0].Key != "run-1" || selected.Selection.Amount != nil || *selected.Items[0].Usage.Input != "100" || *selected.Items[0].Usage.Output != "20" || selected.Items[0].Run.Basis != "none" {
		t.Fatalf("usage-only model drill: %+v", selected)
	}
	if c := selected.Items[0].Usage.PromptCache; c == nil || c.Calls != "1" || c.Hits != "0" {
		t.Fatalf("model drill cache: %+v", c)
	}
	q.Facet, q.Value = "", ""
	found := false
	for _, item := range read().Items {
		if item.Key == "run-1" {
			found = true
			if item.Usage.Coverage != "complete" || *item.Usage.Total != "1120" || *item.Usage.Input != "1000" || *item.Usage.Output != "120" {
				t.Fatalf("run double counted: %+v", item)
			}
		}
	}
	if !found {
		t.Fatal("missing Run")
	}
	// A real model named "unattributed" must not absorb a second model's
	// unlabelled observations, even when it is the only priced model.
	seed("run-1", []string{"unattributed", ""})
	q.Facet, q.Value = "model", "unattributed"
	unknown := read()
	if len(unknown.Items) != 1 || unknown.Selection.Amount != nil || unknown.Items[0].Usage == nil ||
		unknown.Items[0].Usage.Coverage != "partial" || *unknown.Items[0].Usage.Total != "120" {
		t.Fatalf("unattributed drill: %+v", unknown)
	}
	q.Value = "model:unattributed"
	priced := read()
	if len(priced.Items) != 1 || *priced.Selection.Amount != "0.2" || *priced.Items[0].Usage.Total != "1000" {
		t.Fatalf("attributed drill: %+v", priced)
	}
	q.Facet, q.Value = "", ""
	models := []string{"A"}
	for i := range 66 {
		models = append(models, fmt.Sprintf("b-%02d", i))
	}
	seed("run-1", models)
	q.Group = "model"
	rows = read()
	if len(rows.Items) != 65 {
		t.Fatalf("bounded models: %d", len(rows.Items))
	}
	for _, item := range rows.Items {
		if item.Key == "other" {
			if c := item.Usage.PromptCache; c == nil || c.InputTokens != "400" || c.Calls != "4" {
				t.Fatalf("remainder cache: %+v", c)
			}
			if *item.Usage.Total != "480" || item.Current.Count != 1 {
				t.Fatalf("overflow lost: %+v", item)
			}
			return
		}
	}
	t.Fatal("missing Other models")
}
