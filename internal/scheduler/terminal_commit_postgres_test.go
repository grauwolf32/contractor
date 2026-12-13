package scheduler

import (
	"context"
	"errors"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/runstore"
)

// Intercept only the final progression transaction. Entering the durable
// phase and persisting the reports have already succeeded in every case.
type terminalCommitFault struct {
	AtomicPersistence
	point     string
	cancelRun func()
	calls     int
}

func (p *terminalCommitFault) intercept(commit func() error) error {
	p.calls++
	switch p.point {
	case "before":
		return errStagePilotLostAcknowledgement
	case "cancel":
		p.cancelRun()
		return commit()
	case "after":
		if err := commit(); err != nil {
			return err
		}
		return errStagePilotLostAcknowledgement
	}
	panic("invalid test point")
}
func (p *terminalCommitFault) CommitResultProgression(ctx context.Context, v ResultProgression) error {
	return p.intercept(func() error { return p.AtomicPersistence.CommitResultProgression(ctx, v) })
}
func (p *terminalCommitFault) CommitTerminationProgression(ctx context.Context, v TerminationProgression) error {
	return p.intercept(func() error { return p.AtomicPersistence.CommitTerminationProgression(ctx, v) })
}

func TestPostgresTerminalProgressionReplyLoss(t *testing.T) {
	for _, phase := range []string{"result", "termination"} {
		for _, point := range []string{"before", "after", "cancel"} {
			t.Run(phase+"/"+point, func(t *testing.T) {
				ctx := t.Context()
				fault := &terminalCommitFault{point: point}
				h := newDeferredPlacementHarness(t, ctx, func(p AtomicPersistence) AtomicPersistence { fault.AtomicPersistence = p; return fault })
				fault.cancelRun = func() { requestTestCancellation(t, ctx, h.store) }
				want := runstore.RunSucceeded
				if phase == "termination" {
					h.invoker.before = func(context.Context, contracts.WorkerHandle) error { return errors.New("injected interruption") }
					want = runstore.RunFailed
				}
				worked, err := h.scheduler.RunOnce(ctx)
				if !worked || fault.calls != 1 {
					t.Fatalf("first pass worked=%v attempts=%d err=%v", worked, fault.calls, err)
				}
				if point == "cancel" {
					want = runstore.RunCancelled
					if err != nil || h.workers.abortCalls+h.workers.finalizeCalls != 1 || h.workers.releaseCalls != 1 {
						t.Fatalf("cancel race drained %d times, released %d times, err=%v", h.workers.abortCalls+h.workers.finalizeCalls, h.workers.releaseCalls, err)
					}
				} else {
					if !errors.Is(err, errStagePilotLostAcknowledgement) || h.workers.releaseCalls != 0 {
						t.Fatalf("ambiguous result released: %d %v", h.workers.releaseCalls, err)
					}
					planners := &stagePilotNoReplayPlanners{}
					restart, err := New(h.store, fault.AtomicPersistence, h.scheduler.artifacts, h.scheduler.allocator, h.workers, planners, h.scheduler.options)
					if err != nil {
						t.Fatal(err)
					}
					for range 2 {
						if _, err := restart.RunOnce(ctx); err != nil {
							t.Fatal(err)
						}
					}
					if planners.calls != 0 {
						t.Fatal("recovery created another Planner")
					}
				}
				run, err := h.store.GetRun(ctx, "run-1")
				if err != nil || run.State != want || h.invoker.calls != 1 {
					t.Fatalf("run=%s calls=%d err=%v", run.State, h.invoker.calls, err)
				}
				stages, err := h.store.ListStageExecutions(ctx, "run-1")
				if err != nil || len(stages) != 1 || (stages[0].AcceptedResult != nil) != (phase == "result") || (stages[0].Termination != nil) != (phase == "termination") {
					t.Fatalf("changed durable phase: %v", err)
				}
				rows, err := h.store.ListStageAllocations(ctx, stages[0].StageExecutionID)
				if err != nil || len(rows) != 1 || rows[0].ReleaseCompletedAt == nil {
					t.Fatalf("release missing: %v", err)
				}
				decisions, err := h.store.ListStageTransitionDecisions(ctx, "run-1")
				count := 1
				if point == "cancel" {
					count = 0
				}
				if err != nil || len(decisions) != count {
					t.Fatalf("decisions=%d want=%d err=%v", len(decisions), count, err)
				}
			})
		}
	}
}
