package scheduler

import (
	"context"
	"errors"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/reporting"
	"github.com/grauwolf32/contractor/internal/controlplane"
	"github.com/grauwolf32/contractor/internal/runstore"
)

// The caller has validated the durable terminal phase. Recovery may repeat
// the same operation until its original deadline, never with a new budget.
func (s *Scheduler) collectTerminalReports(ctx context.Context, run runstore.WorkflowRun, workflow executableWorkflow, execution runstore.StageExecution, reservations []controlplane.Reservation) []controlplane.Reservation {
	if reservations == nil && len(workflow.stage.Agents) > 0 {
		reservations = s.existingLiveReservations(ctx, run, workflow, execution)
	}
	aborting := execution.State == runstore.StageAborting
	deadline := execution.FinalizationDeadline
	if aborting {
		// Unlike finalization an abort also fences recorded allocations whose
		// live reservation could not be recovered.
		fenceContext, cancel := s.terminalOperationContext(ctx)
		_ = s.fenceRecordedAllocations(fenceContext, execution.StageExecutionID, reservations)
		cancel()
		deadline = execution.AbortDeadline
	}
	var reports map[string]reporting.AllocationFinalReport
	if len(reservations) > 0 && deadline.After(s.now()) {
		drain, cancel := context.WithDeadline(ctx, *deadline)
		var err error
		if aborting {
			reason := execution.Termination
			reports, err = s.workers.AbortAll(drain, reservations, *execution.AbortID, contracts.TerminationError{
				Code: reason.Code, Message: reason.Message, Retryable: reason.Retryable,
			}, *deadline)
		} else {
			reports, err = s.workers.FinalizeAll(drain, reservations, *execution.FinalizationID, *deadline)
		}
		cancel()
		if err != nil {
			message := "bounded allocation finalization was incomplete"
			if aborting {
				message = "bounded allocation abort was incomplete"
			}
			s.options.Logger.Warn(message, "stage_execution_id", execution.StageExecutionID)
		}
	}
	s.persistReports(ctx, run, workflow, execution, reservations, reports)
	return reservations
}

// A queue pause is the sole exception to release after committed progression
// (SCH-R68). Cancellation has no deferred next Stage and needs a confirmed write.
func (s *Scheduler) releaseAfterProgression(stageID string, reservations []controlplane.Reservation, err error) error {
	if err == nil || errors.Is(err, runstore.ErrQueuePaused) {
		_ = s.releaseTerminal(stageID, reservations)
	}
	return err
}
func (s *Scheduler) releaseAfterCancellation(stageID string, reservations []controlplane.Reservation, err error) error {
	if err == nil {
		_ = s.releaseTerminal(stageID, reservations)
	}
	return err
}
