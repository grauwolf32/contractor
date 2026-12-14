package postgres_test

import (
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/grauwolf32/contractor/internal/persistence/postgrestest"
	"github.com/grauwolf32/contractor/internal/settingsstore"
)

var fixtureAllocation = settingsstore.StageModelAllocation(&settingsstore.ModelAllocation{ExpectedRevision: "1", CatalogDigest: settingsstore.CatalogFreeDigest, ModelLimits: settingsstore.ModelLimits{"*": 1}})

func TestPostgresModelCapacityMigration(t *testing.T) {
	ctx := t.Context()
	pool := postgrestest.NewPool(t, ctx, "", postgrestest.Options{})
	postgres.ApplyMigrationsBefore(t, pool, "model_capacity")
	if _, err := pool.Exec(ctx, "UPDATE scheduler_settings SET max_concurrent_runs=7,max_concurrent_tool_runs=5,revision=revision+1,updated_at=clock_timestamp()"); err != nil {
		t.Fatal(err)
	}
	for _, stage := range []bool{false, true} {
		var plan *settingsstore.ModelAllocation
		if stage {
			plan = &settingsstore.ModelAllocation{ExpectedRevision: "1", CatalogDigest: settingsstore.CatalogFreeDigest, ModelLimits: settingsstore.ModelLimits{"*": 1}}
		}
		if _, err := postgres.ApplyMigrations(ctx, pool, postgres.MigrationBudgets{}, settingsstore.StageModelAllocation(plan)); err == nil || !strings.Contains(err.Error(), "explicit model allocation") {
			t.Fatalf("missing/stale allocation: %v", err)
		}
	}
	plan := settingsstore.ModelAllocation{ExpectedRevision: "2", CatalogDigest: "sha256:" + strings.Repeat("a", 64), ModelLimits: settingsstore.ModelLimits{"a": 1, "b": 4}}
	if _, err := postgres.ApplyMigrations(ctx, pool, postgres.MigrationBudgets{}, settingsstore.StageModelAllocation(&plan)); err != nil {
		t.Fatal(err)
	}
	s := settingsstore.NewPostgresStore(pool)
	v, err := s.GetSchedulerSettings(ctx)
	if err != nil || v.Revision != 3 || v.ModelLimits["a"] != 1 || v.ModelLimits["b"] != 4 || v.MaxConcurrentToolRuns != 5 || v.CatalogDigest != plan.CatalogDigest {
		t.Fatalf("transferred: %+v %v", v, err)
	}
	if err = s.BindSchedulerCatalog(ctx, settingsstore.CatalogFreeDigest, settingsstore.ModelLimits{"*": 1}); err == nil {
		t.Fatal("bound a changed catalog without a plan")
	}
}
