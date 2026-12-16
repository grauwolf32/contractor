package postgres_test

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/grauwolf32/contractor/internal/persistence/postgrestest"
	"github.com/jackc/pgx/v5"
)

func TestModelCapacityMigrationExclusive(t *testing.T) {
	ctx := t.Context()
	pool := postgrestest.NewPool(t, ctx, "", postgrestest.Options{})
	if _, err := postgres.ApplyMigrations(ctx, pool, postgres.MigrationBudgets{}); err != nil {
		t.Fatal(err)
	}
	const key int64 = 0x636f6e7472616374
	lock, err := pool.Begin(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer lock.Rollback(ctx)
	if _, err = lock.Exec(ctx, "SELECT pg_advisory_xact_lock($1)", key); err != nil {
		t.Fatal(err)
	}
	rejected := errors.New("preflight rejected")
	apply := func() error {
		_, err := postgres.ApplyOfflineMigrations(ctx, pool, postgres.MigrationBudgets{}, key, func(ctx context.Context, tx pgx.Tx) error {
			if _, err := tx.Exec(ctx, "UPDATE scheduler_settings SET catalog_bound=true"); err != nil {
				return err
			}
			return rejected
		})
		return err
	}
	if err := apply(); err == nil || !strings.Contains(err.Error(), "active Server") {
		t.Fatalf("active deployment: %v", err)
	}
	if err = lock.Rollback(ctx); err != nil {
		t.Fatal(err)
	}
	if err := apply(); !errors.Is(err, rejected) {
		t.Fatal(err)
	}
	var revision int
	if err := pool.QueryRow(ctx, "SELECT revision FROM scheduler_settings WHERE NOT catalog_bound").Scan(&revision); err != nil || revision != 1 {
		t.Fatalf("rollback: %d %v", revision, err)
	}
}
