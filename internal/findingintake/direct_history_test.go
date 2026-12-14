package findingintake

import (
	"context"
	"testing"

	artifactpostgres "github.com/grauwolf32/contractor/internal/artifacts/postgres"
	"github.com/grauwolf32/contractor/internal/findinghistory"
	"github.com/jackc/pgx/v5/pgxpool"
)

// Use the typed history reader, including its cursor and revision fence.
func readDirectHistoryForTest(t *testing.T, ctx context.Context, pool *pgxpool.Pool, owner, project, receipt, audit string, storage *artifactpostgres.Storage) []findinghistory.Record {
	t.Helper()
	intake, err := New(pool, storage)
	if err != nil {
		t.Fatal(err)
	}
	var records []findinghistory.Record
	after := ""
	var revision *uint64
	for pass := 0; ; pass++ {
		if pass > 4 {
			t.Fatal("unexpected history cardinality in functional fixture")
		}
		page, err := intake.ListProjectSourceHistory(ctx, owner, project, receipt, after, 64, revision)
		if err != nil {
			t.Fatal(err)
		}
		revision = &page.ProjectRevision
		for _, fact := range page.Items {
			if fact.Kind == "direct-verification" && (audit == "" || fact.AuditID == audit) {
				records = append(records, fact)
			}
		}
		if len(page.Items) < 64 {
			break
		}
		after = page.Items[len(page.Items)-1].ID
	}
	return records
}
