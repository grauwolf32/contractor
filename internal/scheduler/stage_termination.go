package scheduler

import (
	"context"
	"errors"
	"fmt"

	"github.com/grauwolf32/contractor/internal/apierror"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/controlplane"
	"github.com/grauwolf32/contractor/internal/planner"
	"github.com/grauwolf32/contractor/internal/runstore"
)

func (s *Scheduler) beginAbort(
	ctx context.Context,
	run runstore.WorkflowRun,
	workflow executableWorkflow,
	execution runstore.StageExecution,
	reservations []controlplane.Reservation,
	failure planner.Failure,
) error {
	return s.beginTermination(ctx, run, workflow, execution, reservations, runstore.StageTermination{
		Outcome: runstore.TerminationInterrupted,
		Code:    failure.Code, Message: failure.Message, Retryable: failure.Retryable,
	})
}

func (s *Scheduler) beginCancellationAbort(
	ctx context.Context,
	run runstore.WorkflowRun,
	workflow executableWorkflow,
	execution runstore.StageExecution,
	reservations []controlplane.Reservation,
) error {
	message := "WorkflowRun cancellation was requested"
	if run.Cancellation != nil && run.Cancellation.Reason != nil {
		message = *run.Cancellation.Reason
	}
	return s.beginTermination(ctx, run, workflow, execution, reservations, runstore.StageTermination{
		Outcome: runstore.TerminationCancelled,
		Code:    runstore.CancellationUserRequested, Message: message, Retryable: false,
	})
}

func (s *Scheduler) beginTermination(
	ctx context.Context,
	run runstore.WorkflowRun,
	workflow executableWorkflow,
	execution runstore.StageExecution,
	reservations []controlplane.Reservation,
	termination runstore.StageTermination,
) error {
	s.endModelRoutes(run.RunID, execution.StageExecutionID)
	if execution.State != runstore.StagePreparing && execution.State != runstore.StageRunning {
		return fmt.Errorf("cannot abort StageExecution from %s", execution.State)
	}
	if err := s.fenceRecordedAllocations(ctx, execution.StageExecutionID, reservations); err != nil {
		return fmt.Errorf("write-fence Stage allocations: %w", err)
	}
	abortID, err := s.newID("abort_")
	if err != nil {
		return err
	}
	deadline := s.now().Add(s.options.AbortTimeout)
	phase := runstore.TerminationPreparing
	if execution.State == runstore.StageRunning {
		phase = runstore.TerminationRunning
	}
	termination.Phase = phase
	termination.OccurredAt = s.now()
	transitionContext, cancelTransition := context.WithTimeout(ctx, s.options.OperationTimeout)
	err = s.persistence.EnterAbortingWithTermination(
		transitionContext,
		run.RunID,
		runstore.EnterAbortingParams{
			StageExecutionID:         execution.StageExecutionID,
			ExpectedState:            execution.State,
			TerminationSchemaVersion: contracts.APIVersion,
			Termination:              termination,
			AbortID:                  abortID,
			Deadline:                 deadline,
			Reason:                   runstore.Reason{Code: "stage_" + string(termination.Outcome)},
		},
	)
	cancelTransition()
	if err != nil {
		return err
	}
	execution.State = runstore.StageAborting
	execution.TerminationSchemaVersion = stringPointer(contracts.APIVersion)
	execution.Termination = &termination
	execution.AbortID = &abortID
	execution.AbortDeadline = &deadline
	return s.resumeAborting(ctx, run, workflow, execution, reservations)
}

func (s *Scheduler) fenceRecordedAllocations(
	ctx context.Context,
	stageExecutionID string,
	reservations []controlplane.Reservation,
) error {
	seen := make(map[string]struct{}, len(reservations))
	var failures []error
	for _, reservation := range reservations {
		allocationID := reservation.Grant.AllocationID
		seen[allocationID] = struct{}{}
		if err := s.allocator.SetWriteFence(allocationID); err != nil &&
			!errors.Is(err, controlplane.ErrAllocationNotFound) {
			failures = append(failures, err)
		}
	}
	allocations, err := s.store.ListStageAllocations(ctx, stageExecutionID)
	if err != nil {
		failures = append(failures, err)
	} else {
		failures = append(failures, s.fenceLiveAllocations(allocations, seen))
	}
	return errors.Join(failures...)
}

// fenceLiveAllocations write-fences every durable allocation that still has a
// live grant, except those already fenced through a reservation in seen.
func (s *Scheduler) fenceLiveAllocations(
	allocations []runstore.StageAllocation,
	seen map[string]struct{},
) error {
	var failures []error
	for _, allocation := range allocations {
		if _, ok := seen[allocation.AllocationID]; ok {
			continue
		}
		if _, err := s.allocator.GetGrant(allocation.AllocationID); errors.Is(err, controlplane.ErrAllocationNotFound) {
			continue
		} else if err != nil {
			failures = append(failures, err)
			continue
		}
		if err := s.allocator.SetWriteFence(allocation.AllocationID); err != nil &&
			!errors.Is(err, controlplane.ErrAllocationNotFound) {
			failures = append(failures, err)
		}
	}
	return errors.Join(failures...)
}

func (s *Scheduler) resumeAborting(
	ctx context.Context,
	run runstore.WorkflowRun,
	workflow executableWorkflow,
	execution runstore.StageExecution,
	reservations []controlplane.Reservation,
) error {
	if execution.Termination == nil || execution.AbortID == nil || execution.AbortDeadline == nil {
		return s.failInvalidRunState(ctx, run.RunID, fmt.Errorf("aborting StageExecution is incomplete"))
	}
	s.forgetSandboxImages(run.RunID)
	reservations = s.collectTerminalReports(ctx, run, workflow, execution, reservations)

	commitContext, cancelCommit := s.terminalOperationContext(ctx)
	state, err := s.store.GetRunState(commitContext, run.RunID)
	if err != nil {
		cancelCommit()
		return err
	}
	if state == runstore.RunCancelling {
		err = s.commitCancelledTermination(commitContext, run.RunID, execution.StageExecutionID)
		cancelCommit()
		return s.releaseAfterCancellation(execution.StageExecutionID, reservations, err)
	}
	// The stored interruption is authoritative on recovery as well as on
	// the initial attempt. A handler can inspect the committed Run report.
	action := workflow.stage.On.Interrupted
	if workflow.stage.On.Conflict != nil && execution.Termination.Code == apierror.Conflict.Code() && !execution.Termination.Retryable {
		action = *workflow.stage.On.Conflict
	}
	progression, err := s.buildProgression(
		commitContext,
		run,
		workflow,
		execution,
		action,
		execution.Termination.Retryable,
		execution.Termination.Code,
		runstore.StageExecutionConfigInterruptedEscalation,
	)
	if err == nil {
		err = s.persistence.CommitTerminationProgression(commitContext, TerminationProgression{
			RunID: run.RunID, StageExecutionID: execution.StageExecutionID, Progression: progression,
		})
	}
	cancelCommit()
	if errors.Is(err, errInvalidRunState) {
		// No replay can progress this termination, such as an escalation
		// history that the budget cannot count: end the Run as durable state
		// the Scheduler cannot progress (SCH-R102), which commits the stored
		// termination without a transition decision.
		return s.failInvalidRunState(ctx, run.RunID, err)
	}
	if errors.Is(err, runstore.ErrConflict) {
		stateContext, cancelState := s.terminalOperationContext(ctx)
		state, loadErr := s.store.GetRunState(stateContext, run.RunID)
		if loadErr == nil && state == runstore.RunCancelling {
			// The guarded commit rechecks both the claim and cancelling state.
			// Reuse this state-read budget without fencing or draining again.
			err = s.commitCancelledTermination(stateContext, run.RunID, execution.StageExecutionID)
			cancelState()
			return s.releaseAfterCancellation(execution.StageExecutionID, reservations, err)
		}
		cancelState()
	}
	return s.releaseAfterProgression(execution.StageExecutionID, reservations, err)
}

func (s *Scheduler) commitCancelledTermination(ctx context.Context, runID, stageID string) error {
	return s.persistence.CommitTerminationAndFinishRun(ctx, runID, stageID, runstore.RunCancelling, runstore.RunCancelled, runstore.Reason{Code: runstore.CancellationUserRequested})
}
