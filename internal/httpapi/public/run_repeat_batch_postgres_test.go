package public

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/artifactstest"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/runtimesettings"
	"github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/grauwolf32/contractor/internal/runservice"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/grauwolf32/contractor/internal/runstore/runstoretest"
	"github.com/grauwolf32/contractor/internal/runtimeconfig"
	"github.com/grauwolf32/contractor/internal/runtimeconfig/runtimeconfigtest"
	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
)

type repeatQueries struct {
	postgres.DBTX
	rows, sets int
}

func (c *repeatQueries) QueryRow(ctx context.Context, q string, args ...any) pgx.Row {
	c.rows++
	return c.DBTX.QueryRow(ctx, q, args...)
}

func (c *repeatQueries) Query(ctx context.Context, q string, args ...any) (pgx.Rows, error) {
	c.sets++
	return c.DBTX.Query(ctx, q, args...)
}

func TestPostgresRunRepeatBatchesExactSourceMetadata(t *testing.T) {
	ctx := t.Context()
	pool := isolatedPublicPool(t, ctx)
	fixture := newHandlerFixture(t)
	storage := artifactpgtest.NewStorage()
	runs := runstore.NewPostgresStore(pool, storage)
	trace := &repeatQueries{DBTX: pool}
	service := artifacts.NewService(storage.Repository(trace))
	labelTrace := &repeatQueries{DBTX: pool}
	bindings := runtimeconfig.NewRepository(pool)
	reader := runservice.NewRepeatReader(runservice.RepeatOptions{Runs: runs, Artifacts: service, Config: fixture.configs, Credentials: fixture.credentials, RuntimeConfigs: runtimeconfig.NewRepository(labelTrace)})
	user, err := service.User("user-1")
	if err != nil {
		t.Fatal(err)
	}
	pins := runtimeconfigtest.BuiltInRunSnapshot()
	at := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	for _, sizes := range []struct{ inputs, labels int }{{1, 0}, {32, 1}, {33, 16}, {128, runtimesettings.MaxRuntimeLabels}} {
		n := sizes.inputs
		for len(pins.Labels) < sizes.labels {
			label := fmt.Sprintf("repeat-%02d", len(pins.Labels))
			binding, err := bindings.CreateBinding(ctx, label, pins.Default.Config, "operator", at)
			if err != nil {
				t.Fatal(err)
			}
			pins.Labels = append(pins.Labels, runtimeconfig.PinnedLabel{Label: label, Explicit: true, BindingRevision: binding.Revision, Config: binding.Ref})
		}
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
		_, err = runstoretest.CreateRun(ctx, runs, runstore.CreateRunParams{RunID: runID, OwnerID: "user-1", LaneClass: resolved.LaneClassModel, WorkflowName: "artifact-copy", WorkflowVersion: "1", WorkflowSchemaVersion: contracts.APIVersion, WorkflowSnapshot: snapshot, Parameters: map[string]string{"objective": "original objective"}, RuntimeConfig: pins})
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
		labelTrace.rows, labelTrace.sets = 0, 0
		trace.rows, trace.sets = 0, 0
		projected, err := reader.Read(ctx, "user-1", runID)
		if err != nil || projected.Draft == nil || len(projected.Draft.Inputs) != n {
			t.Fatalf("inputs=%d failed: %v notices=%+v", n, err, projected.Notices)
		}
		if labelTrace.sets != 1 || labelTrace.rows != 0 {
			t.Errorf("%d explicit labels: %d batch and %d single reads, want exactly one batch", sizes.labels, labelTrace.sets, labelTrace.rows)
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
		if sizes.labels == runtimesettings.MaxRuntimeLabels {
			checkRepeatBindingDrift(t, pool, reader, runID, pins, labelTrace, at)
		}
	}
}

func checkRepeatBindingDrift(t *testing.T, pool *pgxpool.Pool, reader *runservice.RepeatReader, runID string, pins runtimeconfig.RunSnapshot, trace *repeatQueries, at time.Time) {
	t.Helper()
	ctx := t.Context()
	bindings := runtimeconfig.NewRepository(pool)
	// Live labels can disappear or move after the Run pinned its inputs.
	for _, pin := range []runtimeconfig.PinnedLabel{pins.Labels[0], pins.Labels[len(pins.Labels)-1]} {
		if err := bindings.DeleteBinding(ctx, pin.Label, pin.BindingRevision); err != nil {
			t.Fatal(err)
		}
	}
	publisher, err := runtimeconfig.NewPublisher(runtimeconfig.PublisherOptions{
		Pool: pool, RuntimeCredentials: parityRuntimeCredentials{},
		PlannerTelemetryAdapters: runtimeconfigtest.PlannerTelemetryAdapterCatalogFunc(func(string) bool { return false }),
	})
	if err != nil {
		t.Fatal(err)
	}
	published, err := publisher.Publish(ctx, []byte(`{"apiVersion":"contractor/v1alpha1","kind":"RuntimeConfig","metadata":{"name":"repeat-new","version":"1"},"spec":{"worker":{"telemetry":null}}}`), "publish-repeat", "operator")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := bindings.Rebind(ctx, pins.Labels[1].Label, 1, published.Version.Ref, "operator", at.Add(time.Minute)); err != nil {
		t.Fatal(err)
	}
	if _, err := bindings.GetBindingsByLabels(ctx, []string{pins.Labels[0].Label, pins.Labels[1].Label}); !errors.Is(err, runtimeconfig.ErrUnknownLabel) {
		t.Fatalf("strict reader accepted missing label: %v", err)
	}
	trace.rows, trace.sets = 0, 0
	projected, err := reader.Read(ctx, "user-1", runID)
	if err != nil || projected.Draft == nil || trace.rows != 0 || trace.sets != 1 {
		t.Fatalf("repeat after change: %v, singles=%d batches=%d", err, trace.rows, trace.sets)
	}
	var got []string
	for _, notice := range projected.Notices {
		if notice.Code == "runtime_binding_changed" || notice.Code == "runtime_binding_unavailable" {
			got = append(got, notice.Field+" "+notice.Severity+" "+notice.Code)
		}
	}
	want := []string{
		"runtimeLabels." + pins.Labels[0].Label + " blocking runtime_binding_unavailable",
		"runtimeLabels." + pins.Labels[1].Label + " warning runtime_binding_changed",
		"runtimeLabels." + pins.Labels[len(pins.Labels)-1].Label + " blocking runtime_binding_unavailable",
	}
	if !slices.Equal(got, want) || len(projected.Draft.RuntimeLabels) != len(pins.Labels) {
		t.Fatalf("binding review changed: %v, retained %d labels", got, len(projected.Draft.RuntimeLabels))
	}

	// A database failure must never become a list of removed labels.
	tx, err := pool.Begin(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if err := tx.Rollback(ctx); err != nil {
		t.Fatal(err)
	}
	broken := *reader
	broken.RuntimeConfigs = runtimeconfig.NewRepository(tx)
	if result, err := broken.Read(ctx, "user-1", runID); err == nil || result.Draft != nil || len(result.Notices) > 0 {
		t.Fatalf("failed binding lookup returned a partial review: %v, %v", result.Notices, err)
	}
}
