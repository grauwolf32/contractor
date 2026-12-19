package runtimeconfig

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"
	"time"

	persistencepostgres "github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/jackc/pgx/v5"
)

func TestMCPSummaryUsesNormalizedMergeValue(t *testing.T) {
	left := mcpVersion(t, "one", `{"endpoint":"https://unreachable.example/docs/mcp","credential":"docs-key"}`)
	right := mcpVersion(t, "two", `{"endpoint":"https://unreachable.example/docs/mcp","credential":"docs-key","connectTimeoutSeconds":10,"rpcTimeoutSeconds":60}`)
	a, b := Summarize(left.Spec), Summarize(right.Spec)
	if a.MCP != b.MCP || a.MCP.State != "configured" || a.MCP.ValueDigest == "" || left.Ref == right.Ref {
		t.Fatal("equivalent atomic settings did not deduplicate across identities")
	}
	for _, block := range []string{`null`, `{"endpoint":"https://unreachable.example/docs/mcp","credential":"other-key"}`, `{"endpoint":"https://unreachable.example/docs/mcp","credential":"docs-key","rpcTimeoutSeconds":61}`} {
		other := mcpVersion(t, "other", block)
		if Summarize(other.Spec).MCP == a.MCP {
			t.Fatal("different MCP value had equal summary")
		}
		_, err := MergeSameLayer([]LayerEntry{{Ref: left.Ref, Spec: left.Spec}, {Ref: other.Ref, Spec: other.Spec}})
		if !errors.Is(err, ErrConflict) {
			t.Fatal("summary disagreed with merge", err)
		}
	}
	if Summarize(Spec{}).MCP.State != "absent" || Summarize(mcpVersion(t, "clear", "null").Spec).MCP.State != "clear" {
		t.Fatal("absence and clear collapsed")
	}
	left.Spec.Worker.Telemetry.Present = true
	left.Spec.Worker.Telemetry.Clear = true
	summary := Summarize(left.Spec)
	encoded, _ := json.Marshal(summary)
	if strings.Contains(string(encoded), "unreachable.example") || strings.Contains(string(encoded), "docs-key") || len(summary.OtherSections) != 1 || summary.OtherSections[0] != "worker.telemetry" {
		t.Fatal("summary leaked settings or hid a mixed-profile effect")
	}
}

// Rebind between the binding statement and exact-version read deterministically.
type rebindBeforeVersionRead struct {
	persistencepostgres.DBTX
	rebind func()
}

func (db *rebindBeforeVersionRead) Query(ctx context.Context, sql string, args ...any) (pgx.Rows, error) {
	if strings.Contains(sql, "runtime_config_versions") && db.rebind != nil {
		fn := db.rebind
		db.rebind = nil
		fn()
	}
	return db.DBTX.Query(ctx, sql, args...)
}

func TestMCPPostgresSummaryPagesAndConcurrentRebind(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 60*time.Second)
	defer cancel()
	f := newBindingLockFixture(t, ctx, 200)
	repo := NewRepository(f.counted)
	for _, size := range []int{1, 200} {
		f.trace.take()
		rows, err := repo.ListBindingViews(ctx, "", size)
		if err != nil || len(rows) != size {
			t.Fatal("bounded summary read", err)
		}
		bindings, versions := f.trace.take()
		if bindings != 1 || versions != 1 {
			t.Fatalf("page size %d used %d binding and %d version statements", size, bindings, versions)
		}
		for _, row := range rows {
			if row.Summary.MCP.State != "absent" {
				t.Fatal("native profile claimed MCP")
			}
		}
	}
	first, err := repo.ListBindingViews(ctx, "", 200)
	if err != nil {
		t.Fatal(err)
	}
	last, err := repo.ListBindingViews(ctx, first[len(first)-1].Label, 200)
	if err != nil || len(last) != 1 || last[0].Label != "default" {
		t.Fatal("201st binding was lost", err)
	}
	before := first[0]
	db := &rebindBeforeVersionRead{DBTX: f.pool}
	db.rebind = func() {
		_, err := NewRepository(f.pool).Rebind(ctx, before.Label, before.Revision, last[0].Ref, "operator", time.Now().UTC())
		if err != nil {
			t.Fatal(err)
		}
	}
	observed, err := NewRepository(db).ListBindingViews(ctx, "", 1)
	if err != nil || len(observed) != 1 || observed[0].Ref != before.Ref || observed[0].Revision != before.Revision || len(observed[0].Summary.OtherSections) != 1 {
		t.Fatal("rebind mixed an old revision and new summary", err)
	}
	after, err := repo.GetBindingView(ctx, before.Label)
	if err != nil || after.Revision != before.Revision+1 || after.Ref != last[0].Ref || len(after.Summary.OtherSections) != 0 {
		t.Fatal("rebind was not visible on refresh", err)
	}
}
