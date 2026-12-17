package scheduler

import (
	"context"
	"errors"
	"fmt"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/controlplane"
	"github.com/grauwolf32/contractor/internal/planner"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/grauwolf32/contractor/internal/telemetry"
)

// executeRun performs one progression attempt of the claimed run by a lane of
// class laneClass. It reads the Run's state and its active StageExecution,
// not its Stage history (SCH-R164), and progresses only a Stage of the lane's
// class (SCH-R175).
func (s *Scheduler) executeRun(
	ctx context.Context, run runstore.WorkflowRun, claimID string, laneClass resolved.LaneClass, expiryOnly bool,
) error {
	// The claim returned the whole Run, and what a progression attempt uses
	// of it changes only with its state (cancellation, a model-route wait;
	// Skill initialization reads its own copy), so only a changed state
	// makes the attempt read the whole Run again.
	state, err := s.store.GetRunState(ctx, run.RunID)
	if err != nil {
		return err
	}
	if state != run.State {
		if run, err = s.store.GetRun(ctx, run.RunID); err != nil {
			return err
		}
	}
	if run.State == runstore.RunInitializing &&
		run.StateReason.Code == runstore.SkillInitializationPendingReason {
		if s.options.RunSkills == nil {
			return fmt.Errorf("Run Skill initializer is not configured")
		}
		run, err = s.options.RunSkills.InitializeRunSkills(ctx, run.RunID)
		if err != nil {
			return err
		}
	}
	if run.State == runstore.RunCancelling {
		return s.executeCancelling(ctx, run, claimID)
	}
	if run.State != runstore.RunRunning && run.State != runstore.RunPending && run.State != runstore.RunWaiting {
		return nil
	}
	workflow, err := s.workflows.executableWorkflow(run)
	if err != nil {
		return s.failUnsupportedRun(ctx, run.RunID, err)
	}
	execution, err := s.store.GetActiveStageExecution(ctx, run.RunID)
	switch {
	case err == nil:
		workflow, err = workflow.selectStage(execution.StageName)
		if err != nil {
			return s.failInvalidRunState(ctx, run.RunID, err)
		}
	case errors.Is(err, runstore.ErrNotFound):
		// Only a Run whose first Stage was never created has no active
		// StageExecution: every later Stage, retry and manual continuation is
		// created in the transaction that ends its predecessor. An existence
		// probe, not the Stage history, proves it (SCH-R164).
		hasHistory, probeErr := s.store.HasStageExecutions(ctx, run.RunID)
		if probeErr != nil {
			return probeErr
		}
		if hasHistory {
			return s.failInvalidRunState(
				ctx, run.RunID, fmt.Errorf("running WorkflowRun has no active StageExecution"),
			)
		}
		if handOff, classErr := s.checkLaneClass(ctx, run, workflow, laneClass); handOff || classErr != nil {
			return classErr
		}
		execution, err = s.createStageExecution(ctx, run, workflow)
		if errors.Is(err, errInvalidRunState) {
			return s.failInvalidRunState(ctx, run.RunID, err)
		}
		if err != nil {
			return err
		}
	case errors.Is(err, runstore.ErrMultipleActiveStages):
		return s.failInvalidRunState(ctx, run.RunID, err)
	default:
		return err
	}
	workflow, err = workflow.selectExecution(execution)
	if err != nil {
		return s.failInvalidRunState(ctx, run.RunID, err)
	}
	if err := validatePersistedExecution(execution, run, workflow); err != nil {
		return s.failInvalidRunState(ctx, run.RunID, err)
	}
	if handOff, err := s.checkLaneClass(ctx, run, workflow, laneClass); handOff || err != nil {
		return err
	}
	if err := s.verifyActionSource(ctx, run, workflow, execution); err != nil {
		if errors.Is(err, errInvalidRunState) {
			return s.failInvalidRunState(ctx, run.RunID, err)
		}
		return err
	}
	if err := s.validateSummarySource(ctx, run, execution); err != nil {
		if errors.Is(err, errInvalidRunState) {
			return s.failInvalidRunState(ctx, run.RunID, err)
		}
		return err
	}
	// Scope allocation-loss interrupts to the Stage this lane is now
	// progressing; a loss for an already-finished Stage must not cancel it.
	s.setActiveStage(run.RunID, claimID, execution.StageExecutionID)

	if expiryOnly && (run.WorkerCheckpoint == nil || run.WorkerCheckpoint.HoldUntilUS == 0 || run.WorkerCheckpoint.Source != execution.StageExecutionID || (execution.State != runstore.StageRunning && execution.State != runstore.StageFinalizing)) {
		return errInvalidRunState
	}
	switch execution.State {
	case runstore.StagePreparing:
		if missing := missingRequiredContext(execution); missing != "" {
			return s.beginAbort(ctx, run, workflow, execution, nil, planner.Failure{
				Code:      "context_artifact_missing",
				Message:   "Required Stage context artifact is unavailable",
				Retryable: false,
			})
		}
		return s.prepareAndPlan(ctx, run, workflow, execution)
	case runstore.StageRunning:
		if workflow.stage.Operation == nil {
			h := run.WorkerCheckpoint
			if h != nil && h.Phase == "holding" {
				if h.Source != execution.StageExecutionID || !workflow.stage.CanAskHuman() || run.InputStageID == nil {
					return s.failInvalidRunState(ctx, run.RunID, errInvalidRunState)
				}
				if expiryOnly || run.AwaitingInput || run.InputActiveUntil == nil {
					return s.releaseHeldAuthor(ctx, run, workflow, execution)
				}
				return s.prepareAndPlan(ctx, run, workflow, execution)
			}
			if handled, err := s.recoverCompletedHandoff(ctx, run, workflow, execution); handled || err != nil {
				return err
			}
			if h != nil && h.LocalResume() {
				return s.beginAbort(ctx, run, workflow, execution, nil, planner.Failure{Code: "control_plane_state_lost", Message: "Author continuation was interrupted"})
			}
		}
		return s.prepareAndPlan(ctx, run, workflow, execution)
	case runstore.StageFinalizing:
		s.endModelRoutes(run.RunID, execution.StageExecutionID)
		return s.resumeFinalizing(ctx, run, workflow, execution, nil, resolved.Selection{})
	case runstore.StageAborting:
		s.endModelRoutes(run.RunID, execution.StageExecutionID)
		return s.resumeAborting(ctx, run, workflow, execution, nil)
	default:
		if execution.State.Terminal() {
			return s.failInvalidRunState(ctx, run.RunID, fmt.Errorf("running WorkflowRun selected a terminal StageExecution"))
		}
		return s.failInvalidRunState(ctx, run.RunID, fmt.Errorf("unknown StageExecution state %q", execution.State))
	}
}

// checkLaneClass compares the Run's stored lane class with the class of the
// effective Stage spec the attempt is about to progress. A disagreement is a
// storage invariant failure that ends the Run, never a value to correct
// (SCH-R175). A Stage of the other class is not this lane's work: handOff
// reports that the lane releases the claim without deferral, so the other
// pool claims the Run in its own order.
func (s *Scheduler) checkLaneClass(
	ctx context.Context, run runstore.WorkflowRun, workflow executableWorkflow, laneClass resolved.LaneClass,
) (handOff bool, err error) {
	class := resolved.StageLaneClass(workflow.stage)
	if class != run.SchedulerLaneClass {
		return true, s.failInvalidRunState(ctx, run.RunID, fmt.Errorf(
			"stored Scheduler lane class %q differs from class %q of Stage %q",
			run.SchedulerLaneClass, class, workflow.stageName,
		))
	}
	return class != laneClass, nil
}

func (s *Scheduler) executeCancelling(ctx context.Context, run runstore.WorkflowRun, claimID string) error {
	s.forgetSandboxImages(run.RunID)
	workflow, workflowErr := s.workflows.executableWorkflow(run)
	if workflowErr != nil {
		s.options.Logger.Warn(
			"cancelling Run has an unreadable Workflow snapshot",
			"run_id", run.RunID, "cause", s.loggedCause(workflowErr),
		)
	}
	execution, err := s.store.GetActiveStageExecution(ctx, run.RunID)
	if errors.Is(err, runstore.ErrNotFound) {
		if err := s.releaseEarlierAttempts(ctx, run, workflow, workflowErr); err != nil {
			return err
		}
		return s.finishCancelledRun(ctx, run.RunID)
	}
	if err != nil {
		return fmt.Errorf("cancelling Run %q: %w", run.RunID, err)
	}

	s.setActiveStage(run.RunID, claimID, execution.StageExecutionID)
	var reservations []controlplane.Reservation
	if workflowErr == nil {
		workflow, workflowErr = workflow.selectExecution(execution)
	}
	if workflowErr == nil {
		reservations = s.existingLiveReservations(ctx, run, workflow, execution)
	}
	switch execution.State {
	case runstore.StagePreparing, runstore.StageRunning:
		return s.beginCancellationAbort(ctx, run, workflow, execution, reservations)
	case runstore.StageAborting:
		s.endModelRoutes(run.RunID, execution.StageExecutionID)
		return s.resumeAborting(ctx, run, workflow, execution, reservations)
	case runstore.StageFinalizing:
		s.endModelRoutes(run.RunID, execution.StageExecutionID)
		return s.resumeFinalizing(ctx, run, workflow, execution, reservations, resolved.Selection{})
	default:
		return fmt.Errorf("unhandled cancelling StageExecution state %q", execution.State)
	}
}

// releaseEarlierAttempts fences and releases, before a cancelling Run without
// an active Stage ends, the allocations of its earlier attempts whose release
// is incomplete (SCH-R179). It reads only those StageExecutions and, in one
// statement, their allocation rows, never the attempts whose release is
// complete. Only a failure to read the executions is returned, so the next
// claim retries. An unreadable allocation set, a fence or release failure, or
// an unreadable Workflow snapshot (workflowErr) leaves the remaining release
// to terminal release recovery (SCH-R71) and does not hold the cancellation.
func (s *Scheduler) releaseEarlierAttempts(
	ctx context.Context, run runstore.WorkflowRun, workflow executableWorkflow, workflowErr error,
) error {
	executions, err := s.store.ListStageExecutionsWithUnreleasedAllocations(ctx, run.RunID)
	if err != nil || len(executions) == 0 {
		return err
	}
	ids := make([]string, len(executions))
	for index, execution := range executions {
		ids[index] = execution.StageExecutionID
	}
	allocations, err := s.store.ListStageAllocationsBatch(ctx, ids)
	if err != nil {
		s.options.Logger.Warn("cancelling Run left earlier allocation release to recovery", "run_id", run.RunID)
		return nil
	}
	for _, execution := range executions {
		recorded := allocations[execution.StageExecutionID]
		_ = s.fenceLiveAllocations(recorded, nil)
		if workflowErr != nil {
			continue
		}
		var reservations []controlplane.Reservation
		if requirements, requirementsErr := auditBindingRequirements(run, workflow, execution.StageContext); requirementsErr == nil {
			reservations = s.liveReservationsFor(ctx, run, workflow, execution, requirements, recorded)
		}
		_ = s.releaseTerminal(execution.StageExecutionID, reservations)
	}
	return nil
}

func (s *Scheduler) finishCancelledRun(ctx context.Context, runID string) error {
	operationContext, cancel := s.terminalOperationContext(ctx)
	defer cancel()
	// The commit freezes the outputs that earlier Stages bound (ART-R94).
	err := s.persistence.FinishCancelledRun(operationContext, runID)
	if err == nil && s.options.GatewayRecovery != nil {
		s.options.GatewayRecovery.EndRun(runID)
	}
	if errors.Is(err, runstore.ErrConflict) {
		state, loadErr := s.store.GetRunState(operationContext, runID)
		if loadErr == nil && state == runstore.RunCancelled {
			return nil
		}
	}
	return err
}

func (s *Scheduler) failUnsupportedRun(ctx context.Context, runID string, cause error) error {
	return s.failActiveRun(ctx, runID, "unsupported_workflow_shape", cause)
}
func (s *Scheduler) failInvalidRunState(ctx context.Context, runID string, cause error) error {
	return s.failActiveRun(ctx, runID, "scheduler_state_invalid", cause)
}
func (s *Scheduler) failActiveRun(ctx context.Context, runID, code string, cause error) error {
	operationContext, cancel := context.WithTimeout(ctx, s.options.OperationTimeout)
	defer cancel()
	state, err := s.store.GetRunState(operationContext, runID)
	if err != nil {
		return errors.Join(cause, err)
	}
	next, reason := runstore.RunFailed, runstore.Reason{Code: code}
	termination := runstore.StageTermination{
		Outcome: runstore.TerminationInterrupted, Code: code,
		Message: "Scheduler could not progress the WorkflowRun", OccurredAt: s.now(),
	}
	if state == runstore.RunCancelling {
		// Cancellation already owns the outcome; cancelling may only end as
		// cancelled, so failing it would leave a poison Run.
		next, reason = runstore.RunCancelled, runstore.Reason{Code: runstore.CancellationUserRequested}
		termination.Outcome = runstore.TerminationCancelled
	}
	abortID, err := s.newID("abort_")
	if err != nil {
		return errors.Join(cause, err)
	}
	// Active Stages end with the Run so terminal recovery releases their
	// allocations; this is a single commit and never re-enters Stage recovery.
	err = s.persistence.FailRunWithActiveStages(operationContext, runID, state, next, reason, termination, abortID)
	if err != nil {
		return errors.Join(cause, err)
	}
	s.forgetSandboxImages(runID)
	if s.options.GatewayRecovery != nil {
		s.options.GatewayRecovery.EndRun(runID)
	}
	// The Run keeps only the stable code and the fixed, owner-facing
	// StageTermination message; the operator finds the cause here, once per
	// ending (SCH-R170).
	s.options.Logger.Error(
		"Scheduler ended a WorkflowRun it could not progress",
		"run_id", runID, "code", code, "run_state", string(next), "cause", s.loggedCause(cause),
	)
	return nil
}

// loggedCause is the text of the cause of an unprogressable Run as the
// Scheduler logs it, under the rule of an execution-report error message:
// the Server's deployment secrets are removed and the text is bounded
// (OBS-R30, LIM-OBS-6). The causes name Stages, outputs and fields of durable
// Scheduler state, never request bodies, artifact bytes or environment values.
func (s *Scheduler) loggedCause(cause error) string {
	if cause == nil {
		return ""
	}
	return telemetry.NewPolicy(s.options.TelemetrySecrets...).RedactMessage(cause.Error())
}

func infrastructureFailure(code, message string, cause error) planner.Failure {
	retryable, _, classified := classifyCredentialError(cause)
	if !classified {
		retryable = true
	}
	// Failed-prepare cleanup may add a transient Runtime error to a permanent
	// missing/invalid/unreadable credential; it cannot restore that authority.
	var apiError *controlplane.RuntimeAPIError
	if retryable && errors.As(cause, &apiError) {
		retryable = apiError.Retryable
	}
	return planner.Failure{Code: code, Message: message, Retryable: retryable}
}
