package runstore

import (
	"testing"
	"time"
)

func TestPostgresRunSpend(t *testing.T) {
	ctx := t.Context()
	pool := isolatedRunStorePool(t, ctx)
	store, at, snapshot := seedRunAnalytics(t, pool)
	q := SpendQuery{OwnerID: "owner", End: at.Add(time.Second), Days: 7, Group: "project", Order: "spend", Limit: 10}
	read := func() SpendOverview {
		t.Helper()
		v, err := store.RunSpend(ctx, q)
		if err != nil {
			t.Fatal(err)
		}
		return v
	}
	v := read()
	if v.Current.Count != 6 || v.Current.Partial != 1 || v.Current.Unavailable != 1 || *v.Current.Amount != "0.600000000000000001" ||
		v.Current.CompleteAmount != "0.4" || *v.Reported != "0.4" || *v.Estimated != "0.200000000000000001" ||
		v.Failed.Count != 4 || v.Previous.Count != 2 || *v.Previous.Amount != "0.2" ||
		len(v.Daily) != 7 || *v.Daily[6].Failed != "0.400000000000000001" ||
		len(v.Items) != 2 || v.Items[0].Key != "shop" || v.Driver == nil || v.Driver.Key != "example" {
		t.Fatalf("summary: %+v", v)
	}
	q.Group = "run"
	q.Limit = 2
	seen := map[string]bool{}
	for range 3 {
		page := read()
		if len(page.Items) != 2 || page.Current.Count != 6 {
			t.Fatalf("page: %+v", page)
		}
		for _, item := range page.Items {
			if seen[item.Key] || item.Run == nil {
				t.Fatalf("unexpected row %+v", item)
			}
			seen[item.Key] = true
			q.BeforeScore, q.BeforeTie = item.Score, item.Tie
		}
	}
	if len(read().Items) != 0 || !seen["run-3"] {
		t.Fatal("missing or repeated rows")
	}
	q.BeforeScore, q.BeforeTie = "", ""
	q.Facet, q.Value = "coverage", "unavailable"
	if missing := read(); missing.Selection.Amount != nil || missing.Selection.Count != 1 || missing.Items[0].Key != "run-3" {
		t.Fatalf("unpriced: %+v", missing)
	}
	q.Facet, q.Value = "day", "2026-12-13"
	q.ProjectID = "shop"
	if scoped := read(); scoped.Selection.Count != 5 || scoped.Previous.Count != 0 {
		t.Fatal("day/project")
	}
	q.ProjectID = ""
	q.Scope = "eval"
	q.Days = 30
	if eval := read(); eval.Current.Count != 1 || len(eval.Daily) != 30 || eval.Items[0].Key != "run-11" {
		t.Fatal("eval window")
	}
	q.Scope, q.Days = "all", 7
	if v := read(); v.Current.Count != 7 || v.ByScope["project"].Count != 6 || v.ByScope["eval"].Count != 1 {
		t.Fatalf("combined cohort: %+v", v)
	}
	q.Scope = "project"
	q.Days = 7
	q.Facet, q.Value = "", ""
	q.Group = "model"
	// A Run with two models and two sources contributes once to global totals.
	_, err := pool.Exec(ctx, `UPDATE workflow_runs SET llm_cost=llm_cost || '{"amount":"0.4","calls":"2","pricedCalls":"2","gatewayCalls":"1"}'::jsonb
 || jsonb_build_object('groups',(llm_cost->'groups')||'[{"model":"extra","role":"planner","phase":"main","source":"gateway","amount":"0.3","calls":"1"}]'::jsonb)
 WHERE run_id='run-1'`)
	if err != nil {
		t.Fatal(err)
	}
	if models := read(); len(models.Items) != 2 || models.Items[1].Key != "model:extra" || *models.Items[1].Current.Amount != "0.3" || models.Current.Count != 6 || *models.Current.Amount != "0.900000000000000001" {
		t.Fatalf("models: %+v", models)
	}
	q.Group = "run"
	q.Facet, q.Value = "model", "model:extra"
	if model := read(); model.Selection.Count != 1 || *model.Selection.Amount != "0.3" || model.Items[0].Run.Model != "extra" || model.Items[0].Run.Basis != "estimated" {
		t.Fatalf("attribution: %+v", model)
	}
	q.Facet, q.Value = "source", "estimated"
	if source := read(); source.Selection.Count != 2 || *source.Selection.Amount != *source.Estimated {
		t.Fatalf("source: %+v", source)
	}
	q.End = at.Truncate(24 * time.Hour).Add(-time.Microsecond)
	q.Facet, q.Value = "", ""
	if prior := read(); prior.Current.Count != 2 || prior.Current.Partial != 0 {
		t.Fatal("previous UTC day cutoff")
	}

	seedManyTerminalRuns(t, pool, snapshot, at)
	q = SpendQuery{OwnerID: "many", End: at.Add(time.Second), Days: 30, Group: "run", Order: "latest", Limit: 26}
	many := read()
	if many.Current.Count != 1000 || many.Current.Unavailable != 999 || many.Current.Amount == nil || *many.Current.Amount != "0" || len(many.Items) != 26 {
		t.Fatalf("unpriced and known zero: %+v", many.Current)
	}
	q.Group = "workflow"
	q.Order = "change"
	if groups := read(); len(groups.Items) != 1 || groups.Items[0].Current.Count != 1000 || groups.Items[0].Current.Amount == nil {
		t.Fatal("workflow totals depend on page size")
	}
}

func TestPostgresRunComparisonCutoffs(t *testing.T) {
	ctx := t.Context()
	pool := isolatedRunStorePool(t, ctx)
	store, at, _ := seedRunAnalytics(t, pool)
	for _, days := range []int{7, 30} {
		for _, cutoff := range []time.Time{at.Add(123456 * time.Microsecond), at.Truncate(24 * time.Hour)} {
			start := cutoff.Truncate(24*time.Hour).AddDate(0, 0, 1-days)
			prior := cutoff.AddDate(0, 0, -days)
			// The gap between the prior cutoff and the current start belongs to neither period.
			dates := []time.Time{start, cutoff, cutoff.Add(time.Microsecond), start.Add(-time.Microsecond), prior, prior.Add(time.Microsecond), start.AddDate(0, 0, -days), start.AddDate(0, 0, -days).Add(-time.Microsecond)}
			if _, err := pool.Exec(ctx, `UPDATE workflow_runs r SET finished_at=d.at,started_at=d.at-interval '1 second'
       FROM unnest($1::timestamptz[]) WITH ORDINALITY AS d(at,i) WHERE r.run_id='run-'||d.i`, dates); err != nil {
				t.Fatal(err)
			}
			q := SpendQuery{OwnerID: "owner", End: cutoff, Days: days, Group: "run", Order: "latest", Limit: 25}
			spend, err := store.RunSpend(ctx, q)
			if err != nil {
				t.Fatal(err)
			}
			if spend.Current.Count != 2 || spend.Previous.Count != 2 || len(spend.Items) != 2 || len(spend.Daily) != days || spend.Daily[0].Day != start.Format(time.DateOnly) || spend.Daily[days-1].Day != cutoff.Format(time.DateOnly) || spend.Daily[days-1].Count != 1 || spend.Daily[days-1].Previous == nil || *spend.Daily[days-1].Previous != "0.1" {
				t.Fatalf("spend %dd through %v: current %d previous %d daily %+v", days, cutoff, spend.Current.Count, spend.Previous.Count, spend.Daily)
			}
			q.Order, q.Facet, q.Value = "elapsed", "day", cutoff.Format(time.DateOnly)
			perf, err := store.RunPerformance(ctx, PerformanceQuery(q))
			if err != nil {
				t.Fatal(err)
			}
			if perf.Current.Timed != 2 || perf.Previous.Timed != 2 || len(perf.Items) != 1 || perf.Items[0].Key != "run-2" || len(perf.Daily) != days || perf.Daily[days-1].Stats.Count != 1 || perf.Daily[days-1].Day != q.Value {
				t.Fatalf("timing %dd through %v: %+v", days, cutoff, perf)
			}
		}
	}
}
