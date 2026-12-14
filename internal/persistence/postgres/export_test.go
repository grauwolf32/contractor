package postgres

import (
	"strings"
	"testing"

	"github.com/jackc/pgx/v5/pgxpool"
)

// ApplyMigrationsBefore leaves a committed populated-upgrade starting point.
// Match by logical file suffix so independently developed migrations can move.
func ApplyMigrationsBefore(t testing.TB, pool *pgxpool.Pool, next string) {
	t.Helper()
	all, err := loadMigrations()
	if err != nil {
		t.Fatal(err)
	}
	for i, item := range all {
		if strings.HasSuffix(item.name, "_"+next+".sql") {
			if _, err := applyMigrations(t.Context(), pool, MigrationBudgets{}, all[:i]); err != nil {
				t.Fatal(err)
			}
			return
		}
	}
	t.Fatalf("no migration for %q", next)
}
