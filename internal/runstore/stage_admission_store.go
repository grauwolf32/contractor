package runstore

import (
	"context"
	"errors"
	"fmt"

	"github.com/grauwolf32/contractor/internal/contracts/reporting"
	"github.com/jackc/pgx/v5"
)

// MarkStageAdmitted records the admission of StageExecution
// stageExecutionID and returns the Stage. Its first admission sets
// admitted_at, which starts the Stage's wall-clock budget (RUN-R28); a later
// one keeps it. The caller holds the Run and Stage row locks of the
// admission transaction (LockRunState, LockStageState).
func (s *PostgresStore) MarkStageAdmitted(ctx context.Context, stageExecutionID string) (StageExecution, error) {
	if err := validateOpaque("stageExecutionID", stageExecutionID); err != nil {
		return StageExecution{}, err
	}
	result, err := scanStageExecution(s.db.QueryRow(ctx, markStageAdmittedSQL, stageExecutionID))
	if errors.Is(err, pgx.ErrNoRows) {
		return StageExecution{}, fmt.Errorf("admit StageExecution %q: %w", stageExecutionID, ErrNotFound)
	}
	if err != nil {
		return StageExecution{}, fmt.Errorf("admit StageExecution %q: %w", stageExecutionID, err)
	}
	return result, nil
}

// DiscardUnadmittedAllocations deletes the unreleased allocation rows of
// StageExecution stageExecutionID of Run runID, whose admission Queue Pause
// deferred. The Stage must still be preparing and never admitted: then no
// Runtime prepared those allocations, and the next claim after resume places
// the Stage again instead of finding pinned rows without grants (SCH-R152).
// It locks the Stage row after the caller locked the Run row (LockRunState);
// a Stage that was admitted or left preparing is a StateConflictError.
// The caller must project the returned delta into the owning parents before commit.
func (s *PostgresTxStore) DiscardUnadmittedAllocations(ctx context.Context, runID, stageExecutionID string) (LLMCostChange, error) {
	var change LLMCostChange
	if _, err := s.LockStageState(ctx, runID, stageExecutionID, StagePreparing); err != nil {
		return change, err
	}
	var unadmitted bool
	var raw []byte
	if err := s.tx.QueryRow(ctx, `SELECT e.admitted_at IS NULL, r.owner_id, r.project_id, r.audit_execution_id, r.llm_cost
		FROM stage_executions e JOIN workflow_runs r USING(run_id)
		WHERE e.stage_execution_id=$1`, stageExecutionID).Scan(&unadmitted, &change.OwnerID, &change.ProjectID, &change.AuditExecutionID, &raw); err != nil {
		return change, fmt.Errorf("check admission of StageExecution %q: %w", stageExecutionID, err)
	}
	if !unadmitted {
		return change, &StateConflictError{Resource: "StageExecution", ID: stageExecutionID, Expected: "unadmitted preparing"}
	}
	// Count only this transaction's deleted rows. On replay there are none.
	rows, err := s.tx.Query(ctx, `
DELETE FROM stage_allocations
WHERE stage_execution_id = $1 AND release_attempted_at IS NULL AND release_completed_at IS NULL
RETURNING llm_cost, token_reservation IS NOT NULL`, stageExecutionID)
	if err != nil {
		return change, err
	}
	var slot []byte
	var reserved bool
	tag, err := pgx.ForEachRow(rows, []any{&slot, &reserved}, func() error {
		c, err := reporting.DecodeCostContribution(slot)
		if err != nil {
			return err
		}
		if c == nil || c.ReportID != "" || reserved {
			return invalidf("unadmitted Worker must have an empty report slot and no reservation")
		}
		return nil
	})
	if err != nil {
		return change, fmt.Errorf("discard unadmitted allocations of StageExecution %q: %w", stageExecutionID, err)
	}
	if tag.RowsAffected() == 0 {
		return change, nil
	}
	change.RunID, change.Changed = runID, true
	change.CostDelta = reporting.CostDelta{Role: "worker", Discarded: tag.RowsAffected()}
	change.RunTotal, err = reporting.UpdateRunLLMCostTotals(raw, change.CostDelta, change.AuditExecutionID != nil)
	if err != nil {
		return change, err
	}
	_, err = s.tx.Exec(ctx, "UPDATE workflow_runs SET llm_cost=$2::jsonb WHERE run_id=$1", runID, change.RunTotal.JSON())
	return change, err
}
