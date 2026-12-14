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
	"github.com/grauwolf32/contractor/internal/runcost"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/grauwolf32/contractor/internal/runstore/runstoretest"
	"github.com/grauwolf32/contractor/internal/runtimeconfig/runtimeconfigtest"
)

func newRepeatHarness(t *testing.T, data string) *operationHarness {
	t.Helper()
	return newSelectionHarness(t, data, "bounded-repeat@1", []string{"workflow-repeat/workflow.yaml"})
}

func newSelectionHarness(t *testing.T, data, ref string, manifests []string) *operationHarness {
	t.Helper()
	ctx := t.Context()
	pool := isolatedSchedulerPool(t, ctx)
	root := configtest.CopyWithPolicies(t, "../../testdata/configs")
	for _, manifest := range manifests {
		raw, err := os.ReadFile(filepath.Join("../config/testdata", manifest))
		if err != nil {
			t.Fatal(err)
		}
		if err = os.WriteFile(filepath.Join(root, "workflows", filepath.Base(manifest)), raw, 0600); err != nil {
			t.Fatal(err)
		}
	}
	catalog, _, err := configload.LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed"))
	if err != nil {
		t.Fatal(err)
	}
	workflow, err := catalog.ResolveRunWorkflow(ctx, ref, nil)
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
	var limit *int64
	var reserve int64
	if b := workflow.TokenBudget; b != nil {
		limit = &b.MaxTotalTokens
		reserve = b.VerificationReserve
	}
	if _, err = runstoretest.CreateRun(ctx, store, runstore.CreateRunParams{RunID: "operation-run", MaxTotalTokens: limit, VerificationReserve: reserve, LaneClass: resolved.EntryLaneClass(workflow), OwnerID: "user-1", ProjectID: &projectID, WorkflowName: workflow.Ref.Name, WorkflowVersion: workflow.Ref.Version, WorkflowSchemaVersion: contracts.APIVersion, WorkflowSnapshot: snapshot, Parameters: map[string]string{}, RuntimeConfig: runtimeconfigtest.BuiltInRunSnapshot()}); err != nil {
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
	tx, _ := NewPostgresPersistence(pool, storage, runcost.ProjectParents)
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
		{"duplicate", `{"kind":"stop","k\u0069nd":"continue"}`, "", 1, runstore.RunFailed},
		{"nested-only", `{"decision":{"kind":"stop"}}`, "", 1, runstore.RunFailed},
		{"invalid-surrogate", `{"kind":"\ud800"}`, "", 1, runstore.RunFailed},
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
			reader := &repeatGateReadFault{ArtifactResolver: scheduler.artifacts}
			scheduler.artifacts = reader
			_, err := scheduler.RunOnce(t.Context())
			if c.name == "stop" && reader.reads != 1 {
				t.Fatalf("direct selection read the payload %d times", reader.reads)
			}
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
			if c.state == runstore.RunFailed {
				if failure := stages[0].Termination; failure == nil || failure.Code != "result_contract_violation" || failure.Retryable {
					t.Fatalf("invalid condition termination: %+v", failure)
				}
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

// Recovery must retain the saved candidate and its original deadline across
// process loss, including when a condition payload is temporarily unavailable.
type repeatGateReadFault struct {
	ArtifactResolver
	failure    error
	beforeRead func()
	reads      int
}

func (r *repeatGateReadFault) ReadExactJSON(ctx context.Context, runID string, ref contracts.ArtifactRef, maximum int) ([]byte, error) {
	r.reads++
	if r.beforeRead != nil {
		r.beforeRead()
	}
	if r.failure != nil {
		return nil, r.failure
	}
	return r.ArtifactResolver.ReadExactJSON(ctx, runID, ref, maximum)
}

func TestPostgresRepeatConditionRecoveryDeadline(t *testing.T) {
	for _, scenario := range []string{"recover", "expired", "boundary", "late-success", "cancel", "cancel-during-read", "permanent"} {
		t.Run(scenario, func(t *testing.T) {
			ctx := t.Context()
			h := newRepeatHarness(t, `{"kind":"stop"}`)
			fault := &repeatProgressionFault{PostgresPersistence: h.transactions, mode: "before"}
			first := h.scheduler(t, fault, h.registry)
			if _, err := first.RunOnce(ctx); !errors.Is(err, errStagePilotLostAcknowledgement) {
				t.Fatalf("retain candidate: %v", err)
			}
			saved, err := h.store.GetActiveStageExecution(ctx, "operation-run")
			if err != nil || saved.State != runstore.StageFinalizing || saved.FinalizationDeadline == nil {
				t.Fatalf("candidate: %+v %v", saved, err)
			}
			restarted := h.scheduler(t, h.transactions, h.registry)
			now := saved.FinalizationDeadline.Add(-time.Second)
			if scenario != "recover" && scenario != "permanent" {
				now = saved.FinalizationDeadline.Add(time.Hour)
			}
			if scenario == "boundary" {
				now = *saved.FinalizationDeadline
			}
			restarted.options.Clock = staticClock{now: now}
			resolver := &repeatGateReadFault{ArtifactResolver: restarted.artifacts, failure: errors.New("temporary condition read failure")}
			restarted.artifacts = resolver
			if scenario == "late-success" {
				resolver.failure = nil
			}
			if scenario == "permanent" {
				resolver.failure = contracts.Invalidf("condition rejected")
			}
			cancel := func() {
				if _, err := h.store.RequestRunCancellation(ctx, "operation-run", runstore.WorkflowRunCancellation{Code: runstore.CancellationUserRequested, RequestedAt: now}); err != nil {
					t.Fatal(err)
				}
			}
			if scenario == "cancel" {
				cancel()
			}
			if scenario == "cancel-during-read" {
				resolver.beforeRead = cancel
			}
			_, err = restarted.RunOnce(ctx)
			if scenario == "recover" {
				var unavailable *candidateVerificationError
				if !errors.As(err, &unavailable) {
					t.Fatalf("before deadline: %v", err)
				}
				still, e := h.store.GetActiveStageExecution(ctx, "operation-run")
				if e != nil || still.State != runstore.StageFinalizing || !still.FinalizationDeadline.Equal(*saved.FinalizationDeadline) {
					t.Fatalf("budget changed: %+v %v", still, e)
				}
				resolver.failure = nil
			} else if err != nil {
				t.Fatal(err)
			}
			// The next ordinary Stage is admitted by the store's real clock;
			// restore normal time after exercising the saved source deadline.
			restarted.options.Clock = first.options.Clock
			for range 4 {
				if _, err := restarted.RunOnce(ctx); err != nil {
					t.Fatal(err)
				}
			}
			run, err := h.store.GetRun(ctx, "operation-run")
			want, count := runstore.RunFailed, 1
			switch scenario {
			case "recover", "late-success":
				want, count = runstore.RunSucceeded, 2
			case "cancel", "cancel-during-read":
				want = runstore.RunCancelled
			}
			if err != nil || run.State != want {
				t.Fatalf("state=%s want=%s error=%v", run.State, want, err)
			}
			if want == runstore.RunFailed && run.StateReason.Code != "scheduler_state_invalid" {
				t.Fatalf("reason: %+v", run.StateReason)
			}
			stages, err := h.store.ListStageExecutions(ctx, run.RunID)
			if err != nil || len(stages) != count {
				t.Fatalf("stages=%d error=%v", len(stages), err)
			}
			for _, stage := range stages {
				if !stage.State.Terminal() || stage.Attempt != 1 {
					t.Fatalf("nonterminal/replayed stage: %+v", stage)
				}
			}
			if stages[0].AcceptedResult == nil {
				t.Fatal("lost accepted candidate")
			}
			scope, err := h.artifacts.Run(run.RunID)
			if err != nil {
				t.Fatal(err)
			}
			_, err = scope.Metadata(ctx, contracts.ArtifactRef{Namespace: "outputs", Name: "result"})
			if want == runstore.RunSucceeded && err != nil {
				t.Fatal(err)
			}
			if want != runstore.RunSucceeded && !errors.Is(err, artifacts.ErrArtifactNotFound) {
				t.Fatalf("failed/cancelled Run published output: %v", err)
			}
			expectedReads := 1
			if scenario == "recover" {
				expectedReads = 2
			}
			if scenario == "cancel" {
				expectedReads = 0
			}
			if resolver.reads != expectedReads {
				t.Fatalf("condition reads=%d want=%d", resolver.reads, expectedReads)
			}
		})
	}
}
