// Package humaninput parks an admitted operation until the owner decides.
package humaninput

import (
	"context"
	"errors"
	artifactpostgres "github.com/grauwolf32/contractor/internal/artifacts/postgres"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/operations"
	pg "github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/grauwolf32/contractor/internal/projectstore"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/grauwolf32/contractor/internal/stageresult"
	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
)

type module struct {
	pool    *pgxpool.Pool
	storage *artifactpostgres.Storage
	cipher  runstore.InputCipher
}

func New(pool *pgxpool.Pool, storage *artifactpostgres.Storage, cipher runstore.InputCipher) operations.Operation {
	return &module{pool, storage, cipher}
}
func (*module) Ref() string { return contracts.HumanInputOperation }
func (m *module) Run(ctx context.Context, c operations.Call) (stageresult.StageContentResult, error) {
	var empty stageresult.StageContentResult
	if m.pool == nil || m.cipher == nil || m.cipher.KeyID() == "" {
		return empty, &operations.Failure{Code: "server_operation_unavailable", Message: "Owner input is unavailable"}
	}
	var answered, opening bool
	err := pg.InTxWithRetry(ctx, m.pool, pgx.TxOptions{}, func(tx pgx.Tx) error {
		opening = false
		runs := runstore.NewPostgresTxStore(tx, m.storage)
		owner, err := runs.ProjectContext(ctx, c.RunID)
		if err == nil {
			if _, err = projectstore.NewPostgresStore(tx).LockActiveProject(ctx, owner.OwnerID, owner.ProjectID); err != nil {
				return err
			}
		} else if !errors.Is(err, runstore.ErrNotFound) {
			return err
		}
		answered, err = runs.WaitForInput(ctx, c.RunID, c.StageExecutionID, c.ClaimID, c.Deadline, m.cipher)
		opening = err == nil && !answered
		return err
	})
	// After a lost commit response the next claim is the reconciliation.
	// A committed opening is already excluded, an aborted one can be retried
	// with its original execution identity and unchanged admission deadline.
	if err != nil && opening && pg.IsTransientFailure(err) && !pg.IsTransactionConflict(err) {
		return empty, operations.ErrAwaitingInput
	}
	if errors.Is(err, runstore.ErrInputCapacity) {
		return empty, &operations.Failure{Code: "human_input_capacity", Message: "Too many pending owner questions"}
	}
	if errors.Is(err, runstore.ErrInvalid) || errors.Is(err, runstore.ErrInputUnavailable) {
		return empty, &operations.Failure{Code: "invalid_request", Message: "Invalid owner input request"}
	}
	if err != nil {
		return empty, err
	}
	if !answered {
		return empty, operations.ErrAwaitingInput
	}
	return stageresult.StageContentResult{APIVersion: contracts.APIVersion, Outcome: stageresult.StageSucceeded, Summary: "The owner answered.", Artifacts: map[string]contracts.ArtifactRef{}}, nil
}
