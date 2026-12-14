package runcost

import (
	"context"

	"github.com/grauwolf32/contractor/internal/auditstore/hookstore"
	"github.com/grauwolf32/contractor/internal/projectstore"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/jackc/pgx/v5"
)

// ApplyReport projects one expected or received contribution into all owning
// scopes in the caller's transaction; it never changes another store's tables.
func ApplyReport(ctx context.Context, tx pgx.Tx, p runstore.LLMCostReport) error {
	change, err := runstore.NewPostgresStore(tx, nil).ApplyLLMCostReport(ctx, p)
	if err != nil {
		return err
	}
	return ProjectParents(ctx, tx, change)
}

// ProjectParents applies the Run delta in the same transaction, including
// when Scheduler discards a placement before the Workers could start.
func ProjectParents(ctx context.Context, tx pgx.Tx, change runstore.LLMCostChange) error {
	if !change.Changed {
		return nil
	}
	// Audit execution updates dirty Eval projections; their queue must not be
	// held while waiting for Project cost, the earlier Eval admission fence.
	if change.ProjectID != nil {
		if err := projectstore.NewPostgresStore(tx).ApplyLLMCost(ctx, change.OwnerID, *change.ProjectID, change.CostDelta, change.AuditExecutionID != nil); err != nil {
			return err
		}
	}
	if change.AuditExecutionID != nil {
		return hookstore.NewRunCostsTx(tx).Apply(ctx, *change.AuditExecutionID, change.RunID, change.CostDelta, change.RunTotal)
	}
	return nil
}
