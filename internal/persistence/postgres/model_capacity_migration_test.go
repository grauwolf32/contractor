package postgres

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/jackc/pgx/v5"
)

func TestModelCapacityMigrationExclusive(t *testing.T) {
	ctx, pool := leaseTestPool(t)
	if _, err := ApplyMigrations(ctx, pool, MigrationBudgets{}); err != nil {
		t.Fatal(err)
	}
	key := randomLeaseKey(t)
	holder := connectLeaseSession(t, ctx, pool)
	takeLease(t, ctx, holder, key)
	rejected := errors.New("preflight rejected")
	apply := func() error {
		_, err := ApplyOfflineMigrations(ctx, pool, MigrationBudgets{}, key, func(ctx context.Context, tx pgx.Tx) error {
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
	if err := holder.Close(ctx); err != nil {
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
