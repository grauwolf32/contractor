package scheduler

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/artifactstest"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/configload"
	"github.com/grauwolf32/contractor/internal/configtest"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/operations"
	"github.com/grauwolf32/contractor/internal/operations/artifactcopy"
	"github.com/grauwolf32/contractor/internal/projectstore"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/grauwolf32/contractor/internal/runstore/runstoretest"
	"github.com/grauwolf32/contractor/internal/runtimeconfig/runtimeconfigtest"
)

func newRepeatHarness(t *testing.T, data string) *operationHarness {
	t.Helper()
	ctx := t.Context()
	pool := isolatedSchedulerPool(t, ctx)
	root := configtest.CopyWithPolicies(t, "../../testdata/configs")
	raw, err := os.ReadFile("../config/testdata/workflow-repeat/workflow.yaml")
	if err != nil {
		t.Fatal(err)
	}
	if err = os.WriteFile(filepath.Join(root, "workflows/repeat.yaml"), raw, 0600); err != nil {
		t.Fatal(err)
	}
	catalog, _, err := configload.LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed"))
	if err != nil {
		t.Fatal(err)
	}
	workflow, err := catalog.ResolveRunWorkflow(ctx, "bounded-repeat@1", nil)
	if err != nil {
		t.Fatal(err)
	}
	storage := artifactpgtest.NewStorage()
	service := artifacts.NewService(storage.Repository(pool))
	store := runstore.NewPostgresStore(pool, storage)
	projectID := "repeat-project"
	if _, _, err = projectstore.NewPostgresStore(pool).Create(ctx, projectstore.CreateParams{ProjectID: projectID, OwnerID: "user-1", Kind: projectstore.KindProject, Name: "Repeat", IdempotencyKey: "create", RequestDigest: "sha256:" + strings.Repeat("a", 64)}); err != nil {
		t.Fatal(err)
	}
	snapshot, err := json.Marshal(workflow)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = runstoretest.CreateRun(ctx, store, runstore.CreateRunParams{RunID: "operation-run", LaneClass: resolved.EntryLaneClass(workflow), OwnerID: "user-1", ProjectID: &projectID, WorkflowName: workflow.Ref.Name, WorkflowVersion: workflow.Ref.Version, WorkflowSchemaVersion: contracts.APIVersion, WorkflowSnapshot: snapshot, Parameters: map[string]string{}, RuntimeConfig: runtimeconfigtest.BuiltInRunSnapshot()}); err != nil {
		t.Fatal(err)
	}
	project, _ := service.Project(projectID)
	source, err := project.Write(ctx, contracts.ArtifactRef{Namespace: "material", Name: "source"}, artifacts.Payload{MediaType: "application/json", Data: []byte(data)}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = artifactstest.ForkProjectInput(ctx, service, projectID, source.Ref, "operation-run", "source"); err != nil {
		t.Fatal(err)
	}
	if _, err = store.TransitionRun(ctx, "operation-run", runstore.RunInitializing, runstore.RunPending, runstore.Reason{Code: "initialized"}); err != nil {
		t.Fatal(err)
	}
	registry, err := operations.NewRegistry(artifactcopy.New(pool, storage))
	if err != nil {
		t.Fatal(err)
	}
	tx, _ := NewPostgresPersistence(pool, storage)
	return &operationHarness{pool: pool, store: store, artifacts: service, workflow: workflow, registry: registry, transactions: tx}
}

type repeatProgressionFault struct {
	*PostgresPersistence
	mode   string
	done   bool
	cancel func()
}

func (p *repeatProgressionFault) CommitResultProgression(ctx context.Context, v ResultProgression) error {
	if p.done {
		return p.PostgresPersistence.CommitResultProgression(ctx, v)
	}
	p.done = true
	if p.mode == "cancel" {
		p.cancel()
		return p.PostgresPersistence.CommitResultProgression(ctx, v)
	}
	if p.mode == "after" {
		if err := p.PostgresPersistence.CommitResultProgression(ctx, v); err != nil {
			return err
		}
	}
	return errStagePilotLostAcknowledgement
}

func TestPostgresRepeatProgression(t *testing.T) {
	for _, c := range []struct {
		name, data, fault string
		stages            int
		state             runstore.WorkflowRunState
	}{
		{"exhausted", `{"kind":"continue"}`, "", 7, runstore.RunSucceeded},
		{"stop", `{"kind":"stop"}`, "", 2, runstore.RunSucceeded},
		{"before-commit", `{"kind":"stop"}`, "before", 2, runstore.RunSucceeded},
		{"after-commit", `{"kind":"continue"}`, "after", 7, runstore.RunSucceeded},
		{"cancel", `{"kind":"stop"}`, "cancel", 1, runstore.RunCancelled},
		{"missing", `{}`, "", 1, runstore.RunFailed},
		{"type", `{"kind":true}`, "", 1, runstore.RunFailed},
		{"malformed", `{"kind":`, "", 1, runstore.RunFailed},
		{"oversize", `{"kind":"stop"}` + strings.Repeat(" ", 32768), "", 1, runstore.RunFailed},
	} {
		t.Run(c.name, func(t *testing.T) {
			h := newRepeatHarness(t, c.data)
			var persistence AtomicPersistence = h.transactions
			fault := &repeatProgressionFault{PostgresPersistence: h.transactions, mode: c.fault, cancel: func() {
				_, err := h.store.RequestRunCancellation(t.Context(), "operation-run", runstore.WorkflowRunCancellation{Code: runstore.CancellationUserRequested, RequestedAt: time.Now()})
				if err != nil {
					t.Fatal(err)
				}
			}}
			if c.fault != "" {
				persistence = fault
			}
			scheduler := h.scheduler(t, persistence, h.registry)
			_, err := scheduler.RunOnce(t.Context())
			if c.fault == "before" || c.fault == "after" {
				if !errors.Is(err, errStagePilotLostAcknowledgement) || !fault.done {
					t.Fatalf("fault not observed: %v", err)
				}
			} else if err != nil {
				t.Fatal(err)
			}
			// Discard all Scheduler process memory. The next instance reads the pinned
			// graph, candidate and existing atomic transition receipt from PostgreSQL.
			restarted := h.scheduler(t, h.transactions, h.registry)
			for range c.stages + 3 {
				if _, err = restarted.RunOnce(t.Context()); err != nil {
					t.Fatal(err)
				}
			}
			run, err := h.store.GetRun(t.Context(), "operation-run")
			if err != nil || run.State != c.state {
				t.Fatalf("state=%s err=%v", run.State, err)
			}
			stages, err := h.store.ListStageExecutions(t.Context(), run.RunID)
			if err != nil || len(stages) != c.stages {
				t.Fatalf("stages=%d err=%v", len(stages), err)
			}
			names := map[string]bool{}
			for _, stage := range stages {
				if names[stage.StageName] || stage.Attempt != 1 {
					t.Fatal("iteration replayed as a new attempt")
				}
				names[stage.StageName] = true
			}
			if c.state == runstore.RunSucceeded {
				scope, _ := h.artifacts.Run(run.RunID)
				output, err := scope.Read(t.Context(), contracts.ArtifactRef{Namespace: "outputs", Name: "result"})
				if err != nil || string(output.Payload.Data) != c.data {
					t.Fatalf("exact carried output: %v", err)
				}
				if (c.stages == 7 && !names["r3_exhausted"]) || (c.stages == 2 && !names["r1_stopped"]) {
					t.Fatal("wrong exit")
				}
			}
		})
	}
}
