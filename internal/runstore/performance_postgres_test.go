package runstore

import (
	"testing"
	"time"
)

func TestPostgresRunPerformance(t *testing.T) {
	ctx := t.Context()
	pool := isolatedRunStorePool(t, ctx)
	store, at, _ := seedRunAnalytics(t, pool)
	q := PerformanceQuery{OwnerID: "owner", End: at.Truncate(24 * time.Hour).Add(24 * time.Hour), Days: 7, Group: "workflow", Order: "elapsed", Limit: 10}
	read := func() PerformanceOverview {
		t.Helper()
		v, err := store.RunPerformance(ctx, q)
		if err != nil {
			t.Fatal(err)
		}
		return v
	}
	if v := read(); v.Current.Count != 6 || v.Current.Timed != 0 || v.Current.Elapsed != nil || v.Driver != nil || v.Previous.Count != 2 || len(v.Daily) != 7 {
		t.Fatalf("missing starts %+v", v)
	}
	if _, err := pool.Exec(ctx, `UPDATE workflow_runs SET started_at=created_at+interval '10 seconds' WHERE run_id!='run-5'`); err != nil {
		t.Fatal(err)
	}
	v := read()
	if v.Current.Timed != 5 || *v.Current.Before != 10000 || *v.Current.P90 != float64((60*24*time.Hour+time.Second).Milliseconds()) || v.Daily[6].Stats.Timed != 5 || len(v.Items) != 1 || v.Items[0].Current.Timed != 5 {
		t.Fatalf("timings %+v", v)
	}
	q.Group = "run"
	q.Facet = "timing"
	q.Value = "p90"
	if v = read(); len(v.Items) != 1 || v.Items[0].Key != "run-9" || v.Selected != 1 {
		t.Fatalf("slow %+v", v)
	}
	q.Value = "missing"
	if v = read(); v.Selected != 1 || v.Items[0].Key != "run-5" || v.Items[0].Run.StartedAt != nil {
		t.Fatalf("excluded %+v", v)
	}
	q.ProjectID = "shop"
	q.Facet = "day"
	q.Value = "2026-12-13"
	q.Limit = 2
	seen := map[string]bool{}
	for range 3 {
		v = read()
		if v.Selected != 5 || v.Current.Count != 5 {
			t.Fatalf("selection %+v", v)
		}
		for _, item := range v.Items {
			seen[item.Key] = true
			q.BeforeScore, q.BeforeTie = item.Score, item.Tie
		}
	}
	if len(seen) != 5 {
		t.Fatal(seen)
	}
	q = PerformanceQuery{OwnerID: "owner", End: q.End, Days: 30, Group: "project", Limit: 10, Scope: "eval"}
	if v = read(); v.Current.Count != 1 || len(v.Daily) != 30 || v.Items[0].Key != "~standalone" {
		t.Fatalf("scope %+v", v)
	}
	q.Scope, q.Days = "all", 7
	if v := read(); v.Current.Count != 7 || v.ByScope["project"].Count != 6 || v.ByScope["eval"].Count != 1 {
		t.Fatalf("combined cohort: %+v", v)
	}
}

func TestPostgresRunAnalyticsNumericCursor(t *testing.T) {
	ctx := t.Context()
	pool := isolatedRunStorePool(t, ctx)
	store, at, _ := seedRunAnalytics(t, pool)
	// A numeric order of 10, 9 is reversed if the continuation uses the
	// text representation of the score as its ORDER BY expression.
	_, err := pool.Exec(ctx, `UPDATE workflow_runs r
 SET started_at=created_at+v.n*interval '1 second',
 llm_cost=jsonb_set(jsonb_set(llm_cost,'{amount}',to_jsonb(v.n::text)),'{groups,0,amount}',to_jsonb(v.n::text))
 FROM (VALUES ('run-1',10),('run-2',9)) v(id,n) WHERE r.run_id=v.id`)
	if err != nil {
		t.Fatal(err)
	}
	for _, order := range []string{"before", "spend"} {
		t.Run(order, func(t *testing.T) {
			q := SpendQuery{OwnerID: "owner", End: at.Truncate(24 * time.Hour).Add(24 * time.Hour), Days: 7, Group: "run", Order: order, Limit: 2}
			for _, want := range []string{"run-1", "run-2"} {
				var got string
				if order == "before" {
					v, err := store.RunPerformance(ctx, PerformanceQuery(q))
					if err != nil || len(v.Items) == 0 {
						t.Fatalf("performance page: %v, %v", v.Items, err)
					}
					row := v.Items[0]
					got, q.BeforeScore, q.BeforeTie = row.Key, row.Score, row.Tie
				} else {
					v, err := store.RunSpend(ctx, q)
					if err != nil || len(v.Items) == 0 {
						t.Fatalf("spend page: %v, %v", v.Items, err)
					}
					row := v.Items[0]
					got, q.BeforeScore, q.BeforeTie = row.Key, row.Score, row.Tie
				}
				if got != want {
					t.Fatalf("first row %s, want %s", got, want)
				}
			}
		})
	}
}
