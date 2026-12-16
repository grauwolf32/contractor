package postgres_test

import (
	"github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/grauwolf32/contractor/internal/persistence/postgrestest"
	"testing"
)

func TestHumanInputMigration(t *testing.T) {
	ctx := t.Context()
	pool := postgrestest.NewPool(t, ctx, "", postgrestest.Options{})
	postgres.ApplyMigrationsBefore(t, pool, "human_input")
	if _, err := pool.Exec(ctx, `INSERT INTO mutation_receipts(key_scope,idempotency_key,operation,request_digest,resource_id,response)
 VALUES(ARRAY['configuration'],'config','configuration.publish','sha256:'||repeat('1',64),'managed-catalog','{}')`); err != nil {
		t.Fatal(err)
	}
	if _, err := postgres.ApplyMigrations(ctx, pool, postgres.MigrationBudgets{}); err != nil {
		t.Fatal(err)
	}
	var ok bool
	if err := pool.QueryRow(ctx, `SELECT run_id IS NULL AND response='{}'::bytea AND to_regclass('workflow_runs_input_due_idx') IS NOT NULL FROM mutation_receipts WHERE idempotency_key='config'`).Scan(&ok); err != nil || !ok {
		t.Fatal("lost unrelated receipt or missing input readiness index", err)
	}
}
