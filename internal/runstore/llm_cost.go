package runstore

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"

	"github.com/grauwolf32/contractor/internal/contracts/reporting"
	"github.com/jackc/pgx/v5"
)

// ErrObsoletePartialReport asks the receipt owner to roll back a stale
// diagnostic insertion along with the no-op cost replacement.
var ErrObsoletePartialReport = errors.New("obsolete partial cost report")

type LLMCostReport struct {
	// Only the initial participant registration can request a reservation.
	ReserveTokens    *int64
	Verification     bool
	StageExecutionID string
	AllocationID     string // Empty identifies the Stage's single Planner.
	Contribution     reporting.CostContribution
}

type LLMCostChange struct {
	RunID, OwnerID, Role        string
	ProjectID, AuditExecutionID *string
	Previous                    *reporting.CostContribution
	Next                        reporting.CostContribution
	RunTotal                    reporting.LLMCostSnapshot
	Changed                     bool
}

// ApplyLLMCostReport runs inside the report composition's transaction. The
// existing Run row serializes its participants; their last counted snapshots
// survive expiring diagnostic reports without another receipt table.
func (s *PostgresStore) ApplyLLMCostReport(ctx context.Context, p LLMCostReport) (LLMCostChange, error) {
	result := LLMCostChange{Next: p.Contribution, Role: "planner"}
	if _, ok := s.db.(pgx.Tx); !ok {
		return result, ErrInvalid
	}
	if err := p.Contribution.Validate(); err != nil {
		return result, err
	}
	var total, prior, budget, reservation []byte
	var state WorkflowRunState
	var stageState StageExecutionState
	err := s.db.QueryRow(ctx, costRunContextSQL, p.StageExecutionID).Scan(&result.RunID, &result.OwnerID, &result.ProjectID, &result.AuditExecutionID, &total, &stageState, &budget, &state)
	if errors.Is(err, pgx.ErrNoRows) {
		return result, ErrNotFound
	}
	if err != nil {
		return result, err
	}
	query := costPlannerContributionSQL
	args := []any{p.StageExecutionID}
	if p.AllocationID != "" {
		result.Role = "worker"
		query = costAllocationContributionSQL
		args = append(args, p.AllocationID)
	}
	if err := s.db.QueryRow(ctx, query, args...).Scan(&prior, &reservation); err != nil {
		if errors.Is(err, pgx.ErrNoRows) {
			return result, ErrNotFound
		}
		return result, err
	}
	result.Previous, err = reporting.DecodeCostContribution(prior)
	if err != nil {
		return result, fmt.Errorf("decode counted cost: %w", err)
	}
	result.Changed, err = reporting.CostContributionChanged(result.Previous, p.Contribution)
	if err != nil {
		return result, fmt.Errorf("%w: invalid cost replay", ErrConflict)
	}
	// Only terminal stages can lose receipts to expiry. A later partial
	// delivery can no longer prove it supersedes the retained observation.
	// Missing slots and late complete reports still settle normally.
	if stageState.Terminal() && !p.Contribution.Complete && p.Contribution.ReportID != "" &&
		result.Previous != nil && result.Previous.ReportID != "" && result.Previous.ReportID != p.Contribution.ReportID {
		return result, ErrObsoletePartialReport
	}
	active := (state == RunRunning || state == RunPending) && stageState == StagePreparing
	budget, reservation, err = applyTokenReservation(budget, reservation, total, p, result.Previous, result.Changed, active)
	if err != nil {
		return result, err
	}
	if !result.Changed {
		return result, nil
	}
	result.RunTotal, err = reporting.UpdateRunLLMCostTotals(total, result.Previous, &result.Next, result.Role, result.AuditExecutionID != nil)
	if err != nil {
		return result, err
	}
	encoded, err := json.Marshal(result.Next)
	if err != nil {
		return result, err
	}
	if p.AllocationID == "" {
		_, err = s.db.Exec(ctx, updatePlannerCostContributionSQL, p.StageExecutionID, encoded, reservation)
	} else {
		_, err = s.db.Exec(ctx, updateAllocationCostContributionSQL, p.StageExecutionID, p.AllocationID, encoded, reservation)
	}
	if err != nil {
		return result, err
	}
	_, err = s.db.Exec(ctx, updateRunCostSQL, result.RunID, result.RunTotal.JSON(), budget)
	return result, err
}

// RunCost keeps the token view and cost projection on the same row version.
type RunCost struct {
	reporting.LLMCostTotals
	TokenBudget *reporting.RunTokenBalance
}

func (s *PostgresStore) ReadLLMCost(ctx context.Context, ownerID, runID string) (RunCost, bool, bool, error) {
	var raw, budget []byte
	var pending, hasWork bool
	err := s.db.QueryRow(ctx, readRunCostSQL, ownerID, runID).Scan(&raw, &budget, &pending, &hasWork)
	if errors.Is(err, pgx.ErrNoRows) {
		return RunCost{}, false, false, ErrNotFound
	}
	if err != nil {
		return RunCost{}, false, false, err
	}
	value, err := reporting.DecodeLLMCostTotals(raw)
	if err != nil {
		return RunCost{}, false, false, err
	}
	balance, err := projectTokenBalance(budget, value)
	return RunCost{LLMCostTotals: value, TokenBudget: balance}, pending, hasWork, err
}
