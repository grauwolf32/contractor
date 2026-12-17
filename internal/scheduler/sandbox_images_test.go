package scheduler

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/controlplane"
	"github.com/grauwolf32/contractor/internal/runstore"
)

type pendingImage struct {
	*memoryAllocator
	request   controlplane.ReservationRequest
	forgotten string
}

func (a *pendingImage) ForgetSandboxImages(run string) { a.forgotten = run }
func (a *pendingImage) EnsureSandboxImages(_ context.Context, r controlplane.ReservationRequest) error {
	a.request = r
	return controlplane.ErrInsufficientCapacity
}
func TestPodmanColdStageDefersBeforeModelAdmission(t *testing.T) {
	h := newSchedulerHarness(t)
	a := &pendingImage{memoryAllocator: h.allocator}
	h.scheduler.allocator = a
	stage := h.workflow.Stages[h.workflow.EntryStage]
	stage.SandboxEnvironment = resolved.SandboxEnvironment{Ref: "math@1", ARM64: "sha256:" + strings.Repeat("a", 64)}
	worker := stage.Agents["builder"]
	worker.Template.SandboxProfile = contracts.SandboxProfileRef{SandboxProfileID: "podman", Version: "1"}
	stage.Agents["builder"] = worker
	h.workflow.Stages[h.workflow.EntryStage] = stage
	workflow := executableWorkflow{workflow: h.workflow, stage: stage, stageName: h.workflow.EntryStage}
	execution := h.persistedExecution(t, runstore.StagePreparing)
	h.store.stages = []runstore.StageExecution{execution}
	err := h.scheduler.prepareAndPlan(memoryFixtureClaim(t.Context(), h), h.store.run, workflow, execution)
	if !errors.Is(err, ErrDeferred) || len(a.request.Bindings) != 1 || a.request.Bindings[0].SandboxEnvironment != stage.SandboxEnvironment {
		t.Fatalf("image not requested: %v", err)
	}
	if a.reserveCalls != 0 || h.planners.runCalls != 0 || len(h.scheduler.capacity.grants) != 0 || len(h.scheduler.capacity.blocked) != 0 || h.store.stages[0].AdmittedAt != nil {
		t.Fatal("a cold image consumed admission")
	}
	run := h.store.run
	run.State = runstore.RunPending
	h.persistence.queuePaused = true
	if err := h.scheduler.ensureSandboxImages(t.Context(), run, workflow, execution); !errors.Is(err, runstore.ErrQueuePaused) || a.forgotten != "" {
		t.Fatalf("paused queue reset wait: %v, %q", err, a.forgotten)
	}
	h.scheduler.Cancel(run.RunID)
	if a.forgotten != run.RunID {
		t.Fatal("cancelled Run retained its wait")
	}
}
