package runstore

import (
	"context"
	"errors"
	"time"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	pg "github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/jackc/pgx/v5"
)

// ParkAuthor is called only after the Planner has joined the author and
// validated its pause. The question and eligibility window become visible
// together. The original Stage keeps its single allocation and session.
func (s *PostgresStore) ParkAuthor(ctx context.Context, run, stage, claim, id string, pause contracts.WorkerPause, hold time.Duration) error {
	return pg.Within(ctx, s.db, pgx.TxOptions{}, func(tx pgx.Tx) error {
		q := NewPostgresTxStore(tx, s.storage)
		if _, err := q.LockClaimedRunState(ctx, run, claim, RunRunning, RunWaiting); err != nil {
			return err
		}
		if _, err := q.LockStageState(ctx, run, stage, StageRunning); err != nil {
			return err
		}
		r, err := q.GetRun(ctx, run)
		if err != nil {
			return err
		}
		h := r.WorkerCheckpoint
		if !contracts.ValidResourceID(id) || h == nil || h.Phase != "uploaded" || h.Source != stage || !pause.Valid() || !h.Artifact.SameExact(pause.Artifact) || h.Invocation != pause.InvocationID {
			return ErrInvalid
		}
		e, err := q.GetStageExecution(ctx, stage)
		if err != nil {
			return err
		}
		spec, err := resolved.DecodeResolvedStageSnapshot(e.StageSpecSnapshot)
		if err != nil || !spec.CanAskHuman() || hold <= 0 || hold%time.Microsecond != 0 {
			return ErrInvalid
		}
		target, err := spec.SelectQuestion()
		if err != nil {
			return ErrInvalid
		}
		w, err := resolved.DecodeResolvedWorkflowSnapshot(r.WorkflowSnapshot)
		if err != nil || w.Stages[target.Next].Operation == nil {
			return ErrInvalid
		}
		form, err := resolved.InputForm(w.Stages[target.Next].Operation.Arguments)
		if err != nil {
			return ErrInvalid
		}
		_, snapshot, err := q.WithInputCipher(s.inputCipher).openCheckpoint(ctx, run, *h)
		if err != nil {
			return err
		}
		form.Question = snapshot.Question
		if form.Validate() != nil {
			return ErrInvalid
		}
		// The Planner and its model wait monitor have joined. Reconcile any
		// delayed route projection in the same commit that exposes the question.
		if r.State == RunWaiting {
			if err := q.LeaveWaiting(ctx, run); err != nil {
				return err
			}
		}
		if _, err = q.openQuestion(ctx, run, id, claim, time.UnixMicro(h.DeadlineUS), s.inputCipher, form); err != nil {
			return err
		}
		// Derive both absolute deadlines from openQuestion's single DB instant.
		var until time.Time
		offset := max(0, (time.Duration(form.TimeoutSeconds)*time.Second - hold).Microseconds())
		if err = tx.QueryRow(ctx, `SELECT input_expires_at-$2::bigint*interval '1 microsecond' FROM workflow_runs WHERE run_id=$1 AND awaiting_input`, run, offset).Scan(&until); err != nil {
			return err
		}
		h.HoldUntilUS = until.UnixMicro()
		h.Phase = "holding"
		return q.saveCheckpointHold(ctx, run, *h)
	})
}

// AdmitAuthor consumes local eligibility exactly once. An elapsed window
// chooses ordinary cold transfer even if the answer arrived just before it.
func (s *PostgresStore) AdmitAuthor(ctx context.Context, run, stage, claim, id string) (bool, error) {
	admitted := false
	err := pg.Within(ctx, s.db, pgx.TxOptions{}, func(tx pgx.Tx) error {
		q := NewPostgresTxStore(tx, s.storage)
		if _, err := q.LockClaimedRunState(ctx, run, claim, RunRunning); err != nil {
			return err
		}
		if err := q.LockRunQueueAdmission(ctx, run); err != nil {
			return err
		}
		if _, err := q.LockStageState(ctx, run, stage, StageRunning); err != nil {
			return err
		}
		r, err := q.GetRun(ctx, run)
		if err != nil {
			return err
		}
		h := r.WorkerCheckpoint
		if h == nil || h.Phase != "holding" || h.Source != stage || r.InputStageID == nil || *r.InputStageID != id || r.InputActiveUntil == nil || r.InputAnsweredAt == nil {
			return ErrConflict
		}
		var instant time.Time
		if err = tx.QueryRow(ctx, `SELECT clock_timestamp()`).Scan(&instant); err != nil {
			return err
		}
		if !instant.Before(*r.InputActiveUntil) {
			return context.DeadlineExceeded
		}
		if instant.UnixMicro() >= h.HoldUntilUS {
			return nil
		}
		h.Phase = "resume"
		h.HoldUntilUS = 0
		admitted = true
		return q.saveCheckpointHold(ctx, run, *h)
	})
	return admitted && err == nil, err
}

// ClaimExpiredAuthor authorizes release only. It never starts the active
// budget of a queued answer or uses a model lane.
func (s *PostgresStore) ClaimExpiredAuthor(ctx context.Context, claim string, duration time.Duration, excluded []string) (WorkflowRun, error) {
	if validateOpaque("claimID", claim) != nil || duration.Microseconds() <= 0 {
		return WorkflowRun{}, ErrInvalid
	}
	r, err := scanWorkflowRun(s.db.QueryRow(ctx, claimExpiredAuthorSQL+prefixedWorkflowRunColumns("r"), claim, duration.Microseconds(), excluded))
	if errors.Is(err, pgx.ErrNoRows) {
		return WorkflowRun{}, ErrNoWork
	}
	return r, err
}
