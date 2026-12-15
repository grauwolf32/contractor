package postgres_test

import (
	"testing"

	"github.com/grauwolf32/contractor/internal/evalstore"
	"github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/grauwolf32/contractor/internal/persistence/postgrestest"
)

// Existing frozen plans must retain their exact series across the migration.
// Distinct dataset revisions force ten complete cursor pages with tied times.
func TestPostgresEvalSeriesMigration(t *testing.T) {
	ctx := t.Context()
	pool := postgrestest.NewPool(t, ctx, "", postgrestest.Options{})
	postgres.ApplyMigrationsBefore(t, pool, "eval_series")
	if _, err := pool.Exec(ctx, migrationEvalSeriesSQL); err != nil {
		t.Fatal(err)
	}
	if _, err := postgres.ApplyMigrations(ctx, pool, postgres.MigrationBudgets{}); err != nil {
		t.Fatal(err)
	}
	// Fingerprint produced by the pre-migration grouping for the first setup.
	const expected = "sha256:86cc73aea4eb9c3d8897837e79990c72d48ed7449e8bdb96cb2aea99ba60de11"
	var key string
	var draft bool
	if err := pool.QueryRow(ctx, `SELECT series_id, (SELECT series_id IS NULL FROM eval_experiments WHERE experiment_id='draft')
     FROM eval_experiments WHERE experiment_id='one'`).Scan(&key, &draft); err != nil || key != expected || !draft {
		t.Fatalf("backfill %s, draft without key %t: %v", key, draft, err)
	}
	store := evalstore.NewPostgresStore(pool, nil)
	params := evalstore.LeaderboardParams{OwnerID: "owner", Limit: 100}
	seen := map[string]bool{}
	for page := 1; page <= 10; page++ {
		got, err := store.Leaderboard(ctx, params)
		if err != nil || len(got.Series) != 100 || got.HasMore != (page < 10) {
			t.Fatalf("page %d: %d series, more %t: %v", page, len(got.Series), got.HasMore, err)
		}
		for _, group := range got.Series {
			if group.ExperimentCount != 1 || seen[group.SeriesID] {
				t.Fatalf("unexpected series %+v", group)
			}
			seen[group.SeriesID] = true
		}
		params.AfterCreatedAt, params.AfterID, params.Snapshot = &got.LastTime, got.LastID, got.Snapshot
	}
	if !seen[expected] {
		t.Fatal("original series not returned")
	}
}
