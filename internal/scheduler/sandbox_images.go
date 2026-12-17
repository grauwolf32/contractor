package scheduler

import (
	"context"
	"errors"

	"github.com/grauwolf32/contractor/internal/controlplane"
	"github.com/grauwolf32/contractor/internal/runstore"
)

// The production allocator owns matching and the process-local heartbeat demand.
// Waiting consumes only a short ordinary claim. No model place, placement hold,
// allocation, Gateway admission or Stage execution clock exists yet.
type imageAllocator interface {
	EnsureSandboxImages(context.Context, controlplane.ReservationRequest) error
	ForgetSandboxImages(string)
}

func (s *Scheduler) forgetSandboxImages(run string) {
	if a, ok := s.allocator.(imageAllocator); ok {
		a.ForgetSandboxImages(run)
	}
}

func (s *Scheduler) ensureSandboxImages(ctx context.Context, run runstore.WorkflowRun, w executableWorkflow, e runstore.StageExecution) error {
	a, ok := s.allocator.(imageAllocator)
	if !ok {
		return controlplane.ErrInvalidRequest
	}
	if run.State == runstore.RunPending {
		if err := s.requireOwnerQueueRunning(ctx, run.OwnerID); err != nil {
			// A paused queue still owns its original wait. The heartbeat
			// demand expires independently, even without another claim.
			return err
		}
	}
	reqs, err := workerBindingRequirements(run, w, e)
	if err != nil {
		return err
	}
	op, cancel := context.WithTimeout(ctx, s.options.OperationTimeout)
	defer cancel()
	err = a.EnsureSandboxImages(op, stagePlacementRequest(run, w, e, reqs))
	if ctx.Err() != nil {
		if errors.Is(context.Cause(ctx), ErrRunCancellationRequested) {
			a.ForgetSandboxImages(run.RunID)
		}
		return ctx.Err()
	}
	if errors.Is(err, controlplane.ErrInsufficientCapacity) {
		return ErrDeferred
	}
	// Preserve the deadline through transient failures or a lost abort
	// receipt. Abort reconciliation detaches after the durable transition.
	return err
}
