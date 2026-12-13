package scheduler

import (
	"context"
	"fmt"
	"sync/atomic"
	"testing"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/planner"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/grauwolf32/contractor/internal/stageresult"
	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
)

// Trace SQL independently of the repository adapter. Only the candidate
// inspector uses this pool. No statement text or parameters are retained.
type candidateReadBudget struct {
	artifacts.Repository
	calls   int
	queries atomic.Int64
}

func (c *candidateReadBudget) TraceQueryStart(ctx context.Context, _ *pgx.Conn, _ pgx.TraceQueryStartData) context.Context {
	c.queries.Add(1)
	return ctx
}

func (*candidateReadBudget) TraceQueryEnd(context.Context, *pgx.Conn, pgx.TraceQueryEndData) {}

func (c *candidateReadBudget) Metadata(ctx context.Context, scope artifacts.Scope, ref contracts.ArtifactRef) (artifacts.Metadata, error) {
	c.calls++
	return c.Repository.Metadata(ctx, scope, ref)
}

func (c *candidateReadBudget) ResolveBindings(ctx context.Context, scope artifacts.Scope, refs []contracts.ArtifactRef) ([]contracts.ExactArtifact, error) {
	c.calls++
	return c.Repository.ResolveBindings(ctx, scope, refs)
}

func TestPostgresPlannerCandidateReadBudget(t *testing.T) {
	ctx := t.Context()
	pool := isolatedSchedulerPool(t, ctx)
	storage := artifactpgtest.NewStorage()
	store := createSchedulerRun(t, ctx, runstore.NewPostgresStore(pool, storage), artifacts.NewService(storage.Repository(pool)), loadSchedulerWorkflow(t))
	target := contracts.ArtifactRef{Namespace: "builder", Name: "document"}
	old, err := store.Write(ctx, target, artifacts.Payload{MediaType: "text/plain", Data: []byte("original")}, nil)
	if err != nil {
		t.Fatal(err)
	}
	next, err := store.Write(ctx, target, artifacts.Payload{MediaType: "application/json", Data: []byte("{}")}, old.Ref.Revision)
	if err != nil {
		t.Fatal(err)
	}
	counter := &candidateReadBudget{}
	cfg := pool.Config()
	cfg.ConnConfig.Tracer = counter
	measured, err := pgxpool.NewWithConfig(ctx, cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer measured.Close()
	if err := measured.Ping(ctx); err != nil {
		t.Fatal(err)
	}
	counter.Repository = storage.Repository(measured)
	inspector, err := planner.NewArtifactServiceInspector(artifacts.NewService(counter))
	if err != nil {
		t.Fatal(err)
	}
	for _, n := range []int{0, 1, 7, artifacts.MaxExactReadBatchSize, artifacts.MaxExactReadBatchSize + 1, stageresult.MaxStageResultArtifacts} {
		contract := map[string]resolved.ArtifactSlot{}
		candidate := stageresult.StageContentResult{APIVersion: contracts.APIVersion, Outcome: stageresult.StageSucceeded, Summary: "done", Artifacts: map[string]contracts.ArtifactRef{}}
		for i := range n {
			name := fmt.Sprintf("slot%03d", i)
			ref, media := old.Ref, "text/plain"
			if i%2 == 1 {
				ref, media = next.Ref, "application/json"
			}
			contract[name] = resolved.ArtifactSlot{Required: true, MediaTypes: []string{media}}
			candidate.Artifacts[name] = ref
		}
		counter.calls = 0
		counter.queries.Store(0)
		if failure := planner.ValidateCandidate(ctx, "run-1", contract, candidate, inspector); failure != nil {
			t.Fatal(failure)
		}
		size, err := contracts.ResultJSONSize(candidate)
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("slots=%d bytes=%d calls=%d SQL=%d", n, size, counter.calls, counter.queries.Load())
		want := (n + artifacts.MaxExactReadBatchSize - 1) / artifacts.MaxExactReadBatchSize
		if counter.calls != want || counter.queries.Load() != int64(want) {
			t.Fatalf("%d slots: expected %d reads", n, want)
		}
	}
	// A repeated exact position and a valid older binding stay in place,
	// while a different Run cannot resolve either entry.
	for _, runID := range []string{"run-1", "different-run"} {
		scope, err := artifacts.NewService(counter).Run(runID)
		if err != nil {
			t.Fatal(err)
		}
		missing := old.Ref.Clone()
		*missing.Revision = "not-in-this-run"
		got, err := scope.ResolveBindings(ctx, []contracts.ArtifactRef{old.Ref, missing, old.Ref, next.Ref})
		if err != nil || len(got) != 4 {
			t.Fatalf("descriptors=%d, error=%v", len(got), err)
		}
		for index, ref := range []contracts.ArtifactRef{old.Ref, missing, old.Ref, next.Ref} {
			if runID != "run-1" || index == 1 {
				if got[index] != (contracts.ExactArtifact{}) {
					t.Fatal("foreign or missing revision resolved")
				}
			} else if !got[index].Ref.SameExact(ref) {
				t.Fatal("revision or position changed")
			}
		}
	}

}
