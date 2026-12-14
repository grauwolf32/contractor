package runstore

import (
	"context"
	"encoding/json"
	"errors"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts/reporting"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
	"github.com/jackc/pgx/v5"
)

var ErrRunTokenLimit = errors.New("insufficient remaining Run tokens")

// ReserveStageTokens runs inside AdmitStage after the Scheduler has fenced
// cancellation, claim replacement and queue pause under the Run and Stage
// locks. The transaction also writes admitted_at, the replay fence. Placement
// before admission owns no paid grant and can still be discarded.
func (s *PostgresTxStore) ReserveStageTokens(ctx context.Context, runID, stageID string) error {
	var raw, usage, snapshot []byte
	err := s.tx.QueryRow(ctx, `SELECT r.token_budget, r.llm_cost, e.stage_spec_snapshot
		FROM workflow_runs r JOIN stage_executions e USING(run_id)
		WHERE r.run_id=$1 AND e.stage_execution_id=$2 AND r.token_budget IS NOT NULL AND e.admitted_at IS NULL`, runID, stageID).Scan(&raw, &usage, &snapshot)
	if errors.Is(err, pgx.ErrNoRows) {
		return nil
	}
	if err != nil {
		return err
	}
	var b runTokenBudget
	if err := strictjson.DecodeNonNull(raw, &b); err != nil {
		return err
	}
	if err := b.validate(); err != nil {
		return err
	}
	stage, err := resolved.DecodeResolvedStageSnapshot(snapshot)
	if err != nil {
		return err
	}
	amount, err := stage.TokenAmount()
	if err != nil {
		return err
	}
	if stage.Operation != nil {
		return nil
	}
	var g resolved.TokenGrant
	if stage.TokenGrant != nil {
		g = *stage.TokenGrant
	}
	total, err := reporting.DecodeLLMCostTotals(usage)
	if err != nil {
		return err
	}
	left, err := b.available(total, g.Verification)
	if err != nil {
		return err
	}
	if amount > left {
		return ErrRunTokenLimit
	}
	// A single set update covers the pinned allocation set. The zero shares
	// are explicit so a free participant can still report a zero.
	workers := make(map[string]participantReservation, len(stage.Agents))
	for name := range stage.Agents {
		workers[name] = participantReservation{Tokens: g.Agents[name], Verification: g.Verification}
	}
	workerJSON, err := json.Marshal(workers)
	if err != nil {
		return err
	}
	updated, err := s.tx.Exec(ctx, `UPDATE stage_allocations SET token_reservation=$2::jsonb -> logical_agent_name
		WHERE stage_execution_id=$1 AND token_reservation IS NULL AND $2::jsonb ? logical_agent_name`, stageID, workerJSON)
	if err != nil {
		return err
	}
	if updated.RowsAffected() != int64(len(workers)) {
		return invalidf("token reservation participants differ from the Stage")
	}
	planner, err := json.Marshal(participantReservation{Tokens: g.Planner, Verification: g.Verification})
	if err != nil {
		return err
	}
	updated, err = s.tx.Exec(ctx, `UPDATE stage_executions SET planner_token_reservation=$2::jsonb
		WHERE stage_execution_id=$1 AND planner_token_reservation IS NULL AND state='preparing'`, stageID, planner)
	if err != nil {
		return err
	}
	if updated.RowsAffected() != 1 {
		return ErrConflict
	}
	b.Held += amount
	encoded, err := json.Marshal(b)
	if err != nil {
		return err
	}
	_, err = s.tx.Exec(ctx, "UPDATE workflow_runs SET token_budget=$2::jsonb WHERE run_id=$1", runID, encoded)
	return err
}

func (s *PostgresStore) operationBalance(ctx context.Context, runID string) (*reporting.RunTokenBalance, error) {
	var raw, usage []byte
	if err := s.db.QueryRow(ctx, "SELECT token_budget, llm_cost FROM workflow_runs WHERE run_id=$1", runID).Scan(&raw, &usage); err != nil {
		return nil, err
	}
	if len(raw) == 0 {
		return nil, invalidf("budgeted operation has no Run allowance")
	}
	total, err := reporting.DecodeLLMCostTotals(usage)
	if err != nil {
		return nil, err
	}
	return projectTokenBalance(raw, total)
}
