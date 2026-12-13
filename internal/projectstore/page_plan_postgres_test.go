package projectstore

import (
	"fmt"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/persistence/explaintest"
	"os"
)

// Every timestamp is tied across kinds, including the cursor boundary.
func TestPostgresProjectPageMergesKindRanges(t *testing.T) {
	ctx := t.Context()
	url := os.Getenv("CONTRACTOR_TEST_DATABASE_URL")
	if url == "" {
		t.Skip("CONTRACTOR_TEST_DATABASE_URL is not set")
	}
	pool := isolatedProjectPool(t, ctx, url)
	if _, err := pool.Exec(ctx, `
INSERT INTO projects(project_id,owner_id,kind,name,request_idempotency_key,request_digest,created_at)
SELECT 'p-'||lpad(i::text,5,'0'),'owner',CASE WHEN i%2=0 THEN 'project' ELSE 'evaluation' END,
'Fixture','key-'||i,'sha256:'||repeat('a',64),timestamptz '2026-09-01 00:00:00+00' + ((i-1)/2)*interval '1 second'
FROM generate_series(1,12000)i;
ANALYZE projects`); err != nil {
		t.Fatal(err)
	}
	at := time.Date(2026, 9, 1, 0, 0, 0, 0, time.UTC).Add(499 * time.Second)
	for _, kind := range []Kind{"", KindProject, KindEvaluation} {
		params := ListParams{OwnerID: "owner", BeforeCreatedAt: &at, BeforeProjectID: "p-01000", Limit: 51}
		var arg any
		if kind != "" {
			params.Kind = &kind
			arg = string(kind)
		}
		for _, mode := range explaintest.Modes {
			plan, err := explaintest.ExplainPrepared(ctx, pool, mode, listProjectsSQL, "owner", arg, at, "p-01000", 51, false)
			if err != nil {
				t.Fatal(err)
			}
			if n := plan.Reads.Of("projects"); n < 51 || n > 110 {
				t.Fatalf("kind %q, %s read %d projects: %s", kind, mode, n, plan.Plan)
			}
		}
		rows, err := NewPostgresStore(pool).List(ctx, params)
		if err != nil || len(rows) != 51 {
			t.Fatalf("kind %q: %d, %v", kind, len(rows), err)
		}
		for j, row := range rows {
			want := 999 - j
			if kind != "" {
				want = 999 - 2*j
			}
			if kind == KindProject {
				want--
			}
			if row.ProjectID != fmt.Sprintf("p-%05d", want) {
				t.Fatalf("kind %q row %d: %s", kind, j, row.ProjectID)
			}
		}
	}
}
