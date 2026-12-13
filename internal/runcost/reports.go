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
	if err != nil || !change.Changed {
		return err
	}
	// Audit execution updates dirty Eval projections; their queue must not be
	// held while waiting for Project cost, the earlier Eval admission fence.
	if change.ProjectID != nil {
		if err := projectstore.NewPostgresStore(tx).ApplyLLMCost(ctx, change.OwnerID, *change.ProjectID, change.Role, change.AuditExecutionID != nil, change.Previous, &change.Next); err != nil {
			return err
		}
	}
	if change.AuditExecutionID != nil {
		return hookstore.NewRunCostsTx(tx).Apply(ctx, *change.AuditExecutionID, change.RunID, change.Role, change.Previous, &change.Next, change.RunTotal)
	}
	return nil
}
