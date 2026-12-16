package scheduler

import (
	"context"
	"errors"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/controlplane"
	"github.com/grauwolf32/contractor/internal/planner"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/grauwolf32/contractor/internal/stageresult"
)

// One release at a time outside the model lanes. Even a paused owner or a
// fully occupied pool cannot extend eligibility. No Worker is dispatched here.
func (s *Scheduler) monitorAuthorHolds(ctx context.Context) {
	for ctx.Err() == nil {
		worked, err := s.progressClaim(ctx, resolved.LaneClassModel, nil, true)
		if err != nil && ctx.Err() == nil {
			s.options.Logger.Warn("author hold release failed")
		}
		if worked && err == nil {
			continue
		}
		select {
		case <-ctx.Done():
			return
		case <-s.after(s.options.PollInterval):
		}
	}
}

func (s *Scheduler) parkAuthor(ctx context.Context, r runstore.WorkflowRun, w executableWorkflow, e runstore.StageExecution, claim string, p *preparedStageWorkers) error {
	id, err := s.newID("stage_execution_")
	if err != nil {
		return err
	}
	if s.options.AuthorWaits == nil || len(p.workers) != 1 || len(p.reservations) != 1 {
		return s.failInvalidRunState(ctx, r.RunID, errInvalidRunState)
	}
	op, cancel := context.WithTimeout(ctx, s.options.OperationTimeout)
	err = s.options.AuthorWaits.ParkAuthor(op, r.RunID, e.StageExecutionID, claim, id, *w.pause, s.options.AskHumanHold)
	cancel()
	if err != nil {
		// Do not turn an acknowledgement lost after commit into an abort.
		reload, stop := s.terminalOperationContext(ctx)
		current, loadErr := s.store.GetRun(reload, r.RunID)
		stop()
		if loadErr != nil {
			return errors.Join(err, loadErr)
		}
		if current.InputStageID == nil || *current.InputStageID != id || current.WorkerCheckpoint == nil || current.WorkerCheckpoint.Phase != "holding" {
			failure := planner.Failure{Code: "invalid_worker_result", Message: "The author question could not be opened"}
			switch {
			case errors.Is(err, runstore.ErrInputCapacity):
				failure = planner.Failure{Code: "human_input_capacity", Message: "Too many pending owner questions"}
			case errors.Is(err, context.DeadlineExceeded):
				failure = stageDeadlineFailure()
			}
			return s.beginAbort(ctx, r, w, e, p.reservations, failure)
		}
	}
	for _, handle := range p.workers {
		s.heldAuthors.Store(e.StageExecutionID, handle.Clone())
	}
	return nil
}

func (s *Scheduler) authorReservations(r runstore.WorkflowRun) []controlplane.Reservation {
	h := r.WorkerCheckpoint
	a, err := s.allocator.GetReservation(h.Allocation)
	if err != nil || a.Grant.RunID != r.RunID || a.Grant.StageExecutionID != h.Source || a.Grant.AllocationID != h.Allocation || a.Grant.Lost {
		return nil
	}
	return []controlplane.Reservation{a}
}

func authorSession(e runstore.StageExecution) (planner.SessionIdentity, error) {
	if e.PlannerSessionID == nil || e.PlannerInvocationID == nil {
		return planner.SessionIdentity{}, errInvalidRunState
	}
	return planner.SessionIdentity{SessionID: *e.PlannerSessionID, StageExecutionID: e.StageExecutionID, InvocationID: *e.PlannerInvocationID}, nil
}

// The dispatch claim and capacity have been reacquired. Confirm the current
// heartbeat lease, never the timestamp returned by the original preparation.
func (s *Scheduler) dispatchHeldAuthor(ctx context.Context, r runstore.WorkflowRun, w executableWorkflow, e runstore.StageExecution) error {
	id, err := authorSession(e)
	if err != nil {
		return s.failInvalidRunState(ctx, r.RunID, err)
	}
	cached, ok := s.heldAuthors.Load(e.StageExecutionID)
	reservations := s.authorReservations(r)
	if !ok || len(reservations) != 1 || s.options.ConfirmAuthorLease == nil {
		return s.releaseHeldAuthor(ctx, r, w, e)
	}
	handle := cached.(contracts.WorkerHandle)
	a, err := s.options.ConfirmAuthorLease(reservations[0])
	if err != nil || a.Grant.WriteFenced || a.Grant.Lost || a.Grant.AllocationID != handle.AllocationID {
		return s.releaseHeldAuthor(ctx, r, w, e)
	}
	reservations[0] = a
	if !s.confirmCapacity(ctx, r.RunID, e.StageExecutionID, w.stage.ExecutionConfig.Planner, reservations) {
		return ErrDeferred
	}
	// This is still a parked question until dispatch commits. A blocked
	// gateway must not move its holder into an active model wait.
	if gateway := s.options.GatewayRecovery; gateway != nil {
		allowed, err := gateway.Admit(ctx, r.RunID, e.StageExecutionID, admissionModelRoutes(r.OwnerID, reservations))
		if err != nil {
			return err
		}
		defer s.endModelRoutes(r.RunID, e.StageExecutionID)
		if !allowed {
			return ErrDeferred
		}
		if err = s.bindModelRoutes(ctx, r, reservations); err != nil {
			return err
		}
	}
	claim, err := claimIDForRun(ctx, r.RunID)
	if err != nil {
		return err
	}
	op, stop := context.WithTimeout(ctx, s.options.OperationTimeout)
	admitted, err := s.options.AuthorWaits.AdmitAuthor(op, r.RunID, e.StageExecutionID, claim, *r.InputStageID)
	stop()
	if errors.Is(err, context.DeadlineExceeded) {
		return s.beginAbort(ctx, r, w, e, reservations, stageDeadlineFailure())
	}
	if err != nil {
		return err
	}
	if !admitted {
		return s.releaseHeldAuthor(ctx, r, w, e)
	}
	s.heldAuthors.Delete(e.StageExecutionID)
	p := &preparedStageWorkers{liveAuthor: &id, coveredReply: *r.InputStageID, reservations: reservations,
		deadline: *r.InputActiveUntil, workers: map[string]contracts.WorkerHandle{a.Grant.LogicalAgentName: handle}}
	return s.invokeStagePlanner(ctx, r, w, e, p.deadline, p)
}

// A parked pause already proved the Worker result. Complete that exact
// Planner request and use ordinary fenced finalization, even after restart.
func (s *Scheduler) releaseHeldAuthor(ctx context.Context, r runstore.WorkflowRun, w executableWorkflow, e runstore.StageExecution) error {
	h := r.WorkerCheckpoint
	id, err := authorSession(e)
	sessions, ok := s.options.PlannerSessions.(planner.SessionService)
	if err != nil || !ok {
		return s.failInvalidRunState(ctx, r.RunID, errInvalidRunState)
	}
	s.heldAuthors.Delete(e.StageExecutionID)
	w.pause = &contracts.WorkerPause{Artifact: h.Artifact.Clone(), InvocationID: h.Invocation}
	candidate := stageresult.StageContentResult{APIVersion: contracts.APIVersion, Outcome: stageresult.StageSucceeded, Summary: contracts.PauseSummary, Artifacts: map[string]contracts.ArtifactRef{}}
	if err = planner.CompleteSession(ctx, sessions, id, planner.Completion{Result: &candidate, Pause: w.pause}); err != nil {
		return err
	}
	return s.enterFinalizing(ctx, r, w, e, s.authorReservations(r), candidate)
}
