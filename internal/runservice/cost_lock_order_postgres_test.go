package runservice

import (
	"context"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	pg "github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/grauwolf32/contractor/internal/projectstore"
	"github.com/grauwolf32/contractor/internal/runcost"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
)

func TestSharedPostgresParticipantCostLocksProjectBeforeAudit(t *testing.T) {
	for _, path := range []string{"planner-start", "worker-admission", "planner-report", "worker-report"} {
		t.Run(path, func(t *testing.T) {
			f := newCostParticipantFixture(t)
			ctx, cancel := context.WithTimeout(t.Context(), 30*time.Second)
			defer cancel()
			// The common fixture deliberately has one connection. This test
			// needs a writer, a lock holder and an independent lock observer.
			config := f.pool.Config()
			config.MaxConns = 3
			concurrent, err := pgxpool.NewWithConfig(ctx, config)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(concurrent.Close)
			f.pool = concurrent
			f.participants = runcost.NewParticipants(concurrent, artifactpgtest.NewStorage())
			f.reports = NewCostReports(concurrent)
			var write func() error
			amount, unknown, coverage := "", "1", "unavailable"
			switch path {
			case "planner-start":
				write = func() error { return f.participants.StartPlanner(ctx, f.start) }
			case "worker-admission":
				write = func() error {
					return pg.Within(ctx, f.pool, pgx.TxOptions{}, func(tx pgx.Tx) error {
						if _, err := runstore.NewPostgresTxStore(tx, artifactpgtest.NewStorage()).LockRunState(ctx, f.runID, runstore.RunRunning); err != nil {
							return err
						}
						return f.participants.RecordStageAllocation(ctx, tx, f.allocation)
					})
				}
			case "planner-report":
				if err := f.participants.StartPlanner(ctx, f.start); err != nil {
					t.Fatal(err)
				}
				write = func() error { return f.reports.RecordPlannerReport(ctx, f.planner) }
				amount, unknown, coverage = "0.2", "0", "pending"
			case "worker-report":
				if err := f.registerWorker(t); err != nil {
					t.Fatal(err)
				}
				write = func() error { return f.reports.RecordAllocationReport(ctx, f.worker) }
				amount, unknown, coverage = "0.1", "0", "pending"
			}
			holder, err := f.pool.Begin(ctx)
			if err != nil {
				t.Fatal(err)
			}
			defer holder.Rollback(context.Background())
			if _, err := projectstore.NewPostgresStore(holder).LockActiveProject(ctx, f.audit.OwnerID, f.audit.ProjectID); err != nil {
				t.Fatal(err)
			}
			done := make(chan error, 1)
			joined := make(chan struct{})
			go func() { defer close(joined); done <- write() }()
			t.Cleanup(func() { cancel(); <-joined })
			for {
				var waiting bool
				if err := f.pool.QueryRow(ctx, `SELECT EXISTS (
SELECT 1 FROM pg_stat_activity WHERE $1::integer = ANY(pg_blocking_pids(pid))
AND query LIKE 'SELECT llm_cost FROM projects%')`, holder.Conn().PgConn().PID()).Scan(&waiting); err != nil {
					t.Fatal(err)
				}
				if waiting {
					break
				}
				select {
				case err := <-done:
					t.Fatalf("cost write did not wait for Project: %v", err)
				case <-ctx.Done():
					t.Fatal(ctx.Err())
				case <-time.After(5 * time.Millisecond):
				}
			}
			// Audit execution updates dirty Eval projections. No Audit row may
			// already be owned while cost waits for the earlier Project fence.
			if _, err := holder.Exec(ctx, `SELECT audit_id FROM audits WHERE audit_id=$1 FOR UPDATE NOWAIT`, f.audit.AuditID); err != nil {
				t.Fatalf("cost owns Audit before Project: %v", err)
			}
			if err := holder.Commit(ctx); err != nil {
				t.Fatal(err)
			}
			if err := <-done; err != nil {
				t.Fatal(err)
			}
			f.requireCosts(t, amount, unknown, "1", coverage, false)
		})
	}
}
