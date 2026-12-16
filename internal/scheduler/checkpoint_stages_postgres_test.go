package scheduler

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/configload"
	"github.com/grauwolf32/contractor/internal/configtest"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/controlplane"
	"github.com/grauwolf32/contractor/internal/operations"
	"github.com/grauwolf32/contractor/internal/operations/artifactcopy"
	"github.com/grauwolf32/contractor/internal/runstore"
)

// Compile a real Worker -> operation -> Worker chain. The ordinary copy is
// deliberately immediate. This tests the transitions, not a durable wait.
func checkpointStages(t *testing.T) resolved.ResolvedWorkflow {
	t.Helper()
	root := configtest.CopyWithPolicies(t, "../../testdata/configs")
	manifest, err := os.ReadFile("testdata/checkpoint-stages.yaml")
	if err != nil {
		t.Fatal(err)
	}
	if err = os.WriteFile(filepath.Join(root, "workflows", "checkpoint-stages.yaml"), manifest, 0600); err != nil {
		t.Fatal(err)
	}
	catalog, _, err := configload.LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed"))
	if err != nil {
		t.Fatal(err)
	}
	workflow, err := catalog.Workflow("checkpoint-stages@1")
	if err != nil {
		t.Fatal(err)
	}
	return workflow
}

type checkpointSlot struct{ *memoryAllocator }

func (slot checkpointSlot) ReserveAllContext(ctx context.Context, req controlplane.ReservationRequest) ([]controlplane.Reservation, error) {
	if len(req.Bindings) != 1 || len(slot.grants) != 0 {
		return nil, controlplane.ErrInsufficientCapacity
	}
	return slot.memoryAllocator.ReserveAllContext(ctx, req)
}

func TestCheckpointStageReuse(t *testing.T) {
	for _, mode := range []string{"direct", "continue", "cancel", "lost-ack"} {
		t.Run(mode, func(t *testing.T) {
			ctx := t.Context()
			var lost *repeatProgressionFault
			h := newDeferredPlacementHarness(t, ctx, func(p AtomicPersistence) AtomicPersistence {
				if mode != "lost-ack" {
					return p
				}
				lost = &repeatProgressionFault{PostgresPersistence: p.(*PostgresPersistence), mode: "after"}
				return lost
			}, func(w *resolved.ResolvedWorkflow) {
				if mode != "direct" {
					*w = checkpointStages(t)
				}
			})
			storage := artifactpgtest.NewStorage()
			registry, err := operations.NewRegistry(artifactcopy.New(h.pool, storage))
			if err != nil {
				t.Fatal(err)
			}
			s := h.scheduler
			s.allocator = checkpointSlot{h.workers.allocator}
			s.options.ServerOperations = registry
			scope, err := artifacts.NewService(storage.Repository(h.pool)).Run("run-1")
			if err != nil {
				t.Fatal(err)
			}
			output := contracts.ArtifactRef{Namespace: "outputs", Name: "result"}
			source := h.invoker.result.Artifacts["copied"]
			step := func(want error) {
				t.Helper()
				if worked, err := s.RunOnce(ctx); !worked || !errors.Is(err, want) {
					t.Fatalf("progress = %v, %v, want %v", worked, err, want)
				}
			}
			assertReleased := func(id string) {
				t.Helper()
				rows, err := h.store.ListStageAllocations(ctx, id)
				if err != nil || len(rows) != 1 || rows[0].ReleaseCompletedAt == nil || len(h.workers.allocator.grants) != 0 {
					t.Fatalf("unreleased slot for %s: %v", id, err)
				}
			}
			stages := func(count int) []runstore.StageExecution {
				t.Helper()
				list, err := h.store.ListStageExecutions(ctx, "run-1")
				if err != nil || len(list) != count {
					t.Fatalf("stages=%v err=%v", stageExecutionStates(list), err)
				}
				for _, stage := range list {
					if stage.Attempt != 1 {
						t.Fatal("transition consumed a retry")
					}
				}
				return list
			}
			requireOutput := func() {
				t.Helper()
				result, err := scope.Read(ctx, output)
				if err != nil || string(result.Payload.Data) != "copied\n" {
					t.Fatalf("wrong final output: %v", err)
				}
				run, err := h.store.GetRun(ctx, "run-1")
				if err != nil || run.State != runstore.RunSucceeded || run.SchedulerClaim != nil {
					t.Fatalf("terminal run=%s err=%v", run.State, err)
				}
			}
			noOutput := func() {
				t.Helper()
				if _, err := scope.Metadata(ctx, output); !errors.Is(err, artifacts.ErrArtifactNotFound) {
					t.Fatalf("early output: %v", err)
				}
			}
			if mode == "direct" {
				step(nil)
				first := stages(1)[0]
				assertReleased(first.StageExecutionID)
				requireOutput()
				if h.invoker.calls != 1 {
					t.Fatal("direct path repeated")
				}
				return
			}
			if lost != nil {
				step(errStagePilotLostAcknowledgement)
				// Recreate Scheduler and drop the injector. Its first tick reconciles
				// the terminal allocation before continuing the already recorded edge.
				resolver, errResolve := NewArtifactServiceResolver(artifacts.NewService(storage.Repository(h.pool)))
				if errResolve != nil {
					t.Fatal(errResolve)
				}
				s, err = New(h.store, lost.PostgresPersistence, resolver, s.allocator, s.workers, s.planners, s.options)
				if err != nil {
					t.Fatal(err)
				}
			} else {
				step(nil)
			}
			pair := stages(2)
			first, decision := pair[0], pair[1]
			if first.StageName != "author" || first.State != runstore.StageSucceeded ||
				decision.StageName != "decision" || decision.State != runstore.StagePreparing || decision.AdmittedAt != nil {
				t.Fatalf("handoff: %v", stageExecutionStates(pair))
			}
			if lost == nil {
				assertReleased(first.StageExecutionID)
			}
			noOutput()
			pinned := decision.StageContext.Artifacts["source"].Artifact
			if pinned == nil || !pinned.SameExact(source) {
				t.Fatal("first transition lost the exact source")
			}
			if mode == "cancel" {
				if _, err = h.store.RequestRunCancellation(ctx, "run-1", runstore.WorkflowRunCancellation{Code: runstore.CancellationUserRequested, RequestedAt: time.Now()}); err != nil {
					t.Fatal(err)
				}
				step(nil)
				end := stages(2)[1]
				if end.State != runstore.StageCancelled || end.AdmittedAt != nil || h.invoker.calls != 1 {
					t.Fatal("cancelled target started")
				}
				noOutput()
				return
			}
			// Advance the head after the first commit. A late name lookup would copy
			// different bytes and fail the exact-input assertion below.
			if _, err = scope.Write(ctx, contracts.ArtifactRef{Namespace: source.Namespace, Name: source.Name}, artifacts.Payload{MediaType: "text/plain", Data: []byte("changed")}, source.Revision); err != nil {
				t.Fatal(err)
			}
			step(nil)
			assertReleased(first.StageExecutionID)
			noOutput()
			list := stages(3)
			middle, finish := list[1], list[2]
			if middle.StageExecutionID != decision.StageExecutionID || middle.State != runstore.StageSucceeded ||
				middle.PlannerInvocationID != nil || middle.AcceptedResult == nil ||
				finish.StageName != "finish" || finish.State != runstore.StagePreparing || h.invoker.calls != 1 {
				t.Fatalf("operation: %v", stageExecutionStates(list))
			}
			if rows, err := h.store.ListStageAllocations(ctx, middle.StageExecutionID); err != nil || len(rows) != 0 {
				t.Fatalf("operation occupied a slot: %v", err)
			}
			choice := finish.StageContext.Artifacts["choice"].Artifact
			original := finish.StageContext.Artifacts["source"].Artifact
			input := first.StageContext.Artifacts["source"].Artifact
			if choice == nil || !choice.SameExact(middle.AcceptedResult.Artifacts["copied"]) ||
				input == nil || original == nil || !original.SameExact(*input) {
				t.Fatal("second transition lost exact inputs")
			}
			copied, err := scope.Read(ctx, *choice)
			if err != nil || string(copied.Payload.Data) != "copied\n" {
				t.Fatalf("operation changed source: %v", err)
			}
			report, err := scope.Write(ctx, contracts.ArtifactRef{Namespace: "builder", Name: "report"}, copied.Payload, nil)
			if err != nil {
				t.Fatal(err)
			}
			h.invoker.result.Artifacts["copied"] = report.Ref
			step(nil)
			requireOutput()
			final := stages(3)[2]
			assertReleased(final.StageExecutionID)
			// This proves the *gap*: each ordinary Stage gets a fresh allowance.
			// A logical resume will need to carry the remaining budget instead.
			if final.AdmittedAt == nil || len(h.invoker.deadlines) != 2 ||
				!h.invoker.deadlines[1].Equal(final.AdmittedAt.Add(s.options.PlannerTimeout)) {
				t.Fatal("ordinary second Worker did not get its own Stage deadline")
			}
			if final.StageExecutionID != finish.StageExecutionID || h.invoker.calls != 2 ||
				h.workers.prepareCalls != 2 || h.workers.releaseCalls != 2 {
				t.Fatal("replayed or lost a Worker")
			}
			transitions, err := h.store.ListStageTransitionDecisions(ctx, "run-1")
			if err != nil || len(transitions) != 3 {
				t.Fatalf("transition count %d: %v", len(transitions), err)
			}
			want := map[string]string{
				first.StageExecutionID:  middle.StageExecutionID,
				middle.StageExecutionID: final.StageExecutionID,
			}
			for _, d := range transitions {
				if d.SourceExecutionID == final.StageExecutionID {
					continue
				}

				if d.Action != runstore.StageTransitionNext || d.TargetExecutionID == nil || *d.TargetExecutionID != want[d.SourceExecutionID] {
					t.Fatal("wrong transition target")
				}
			}
		})
	}
}
