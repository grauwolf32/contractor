package public

import (
	"context"
	"fmt"
	"testing"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/artifactstest"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/grauwolf32/contractor/internal/runservice"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/grauwolf32/contractor/internal/runstore/runstoretest"
	"github.com/grauwolf32/contractor/internal/runtimeconfig/runtimeconfigtest"
	"github.com/jackc/pgx/v5"
)

type repeatArtifactQueries struct {
	postgres.DBTX
	rows, sets int
}

func (c *repeatArtifactQueries) QueryRow(ctx context.Context, q string, args ...any) pgx.Row {
	c.rows++
	return c.DBTX.QueryRow(ctx, q, args...)
}
func (c *repeatArtifactQueries) Query(ctx context.Context, q string, args ...any) (pgx.Rows, error) {
	c.sets++
	return c.DBTX.Query(ctx, q, args...)
}
func TestPostgresRunRepeatBatchesExactSourceMetadata(t *testing.T) {
	ctx := t.Context()
	pool := isolatedPublicPool(t, ctx)
	fixture := newHandlerFixture(t)
	storage := artifactpgtest.NewStorage()
	runs := runstore.NewPostgresStore(pool, storage)
	trace := &repeatArtifactQueries{DBTX: pool}
	service := artifacts.NewService(storage.Repository(trace))
	reader := runservice.NewRepeatReader(runservice.RepeatOptions{Runs: runs, Artifacts: service, Config: fixture.configs, Credentials: fixture.credentials, RuntimeConfigs: fixture.runtimeConfigs})
	user, err := service.User("user-1")
	if err != nil {
		t.Fatal(err)
	}
	for _, n := range []int{1, 32, 33, 128} {
		workflow, err := fixture.configs.Workflow("artifact-copy@1")
		if err != nil {
			t.Fatal(err)
		}
		for i := 1; i < n; i++ {
			workflow.Inputs[fmt.Sprintf("src%d", i)] = workflow.Inputs["source"]
		}
		snapshot, err := resolved.EncodeResolvedWorkflowSnapshot(workflow)
		if err != nil {
			t.Fatal(err)
		}
		runID := fmt.Sprintf("repeat-%d", n)
		_, err = runstoretest.CreateRun(ctx, runs, runstore.CreateRunParams{RunID: runID, OwnerID: "user-1", LaneClass: resolved.LaneClassModel, WorkflowName: "artifact-copy", WorkflowVersion: "1", WorkflowSchemaVersion: contracts.APIVersion, WorkflowSnapshot: snapshot, Parameters: map[string]string{"objective": "original objective"}, RuntimeConfig: runtimeconfigtest.BuiltInRunSnapshot()})
		if err != nil {
			t.Fatal(err)
		}
		refs := make(map[string]contracts.ArtifactRef, n)
		for slot := range workflow.Inputs {
			ref, err := user.Write(ctx, contracts.ArtifactRef{Namespace: "sources", Name: runID + "-" + slot}, artifacts.Payload{MediaType: "text/plain", Data: []byte(slot)}, nil)
			if err != nil {
				t.Fatal(err)
			}
			refs[slot] = ref.Ref
			if _, err := artifactstest.ForkInput(ctx, service, "user-1", ref.Ref, runID, slot); err != nil {
				t.Fatal(err)
			}
		}
		if _, err := runs.TransitionRun(ctx, runID, runstore.RunInitializing, runstore.RunFailed, runstore.Reason{Code: "fixture-complete"}); err != nil {
			t.Fatal(err)
		}
		trace.rows, trace.sets = 0, 0
		projected, err := reader.Read(ctx, "user-1", runID)
		if err != nil || projected.Draft == nil || len(projected.Draft.Inputs) != n {
			t.Fatalf("inputs=%d failed: %v notices=%+v", n, err, projected.Notices)
		}
		for slot, ref := range refs {
			input := projected.Draft.Inputs[slot]
			if input.Metadata == nil || !input.Metadata.Ref.Equal(ref) || !input.CanReplace {
				t.Fatalf("wrong metadata for %s: %+v", slot, input)
			}
		}
		batches := (n + artifacts.MaxExactReadBatchSize - 1) / artifacts.MaxExactReadBatchSize
		if trace.sets+trace.rows > 2*batches {
			t.Errorf("%d inputs: %d batch and %d single artifact reads, budget %d", n, trace.sets, trace.rows, 2*batches)
		}
	}
}
