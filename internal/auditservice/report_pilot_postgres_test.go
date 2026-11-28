package auditservice

import (
	"context"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/auditstore/claimstore"
	"github.com/jackc/pgx/v5/pgxpool"
)

// The public service must establish its snapshot before publication. Holding
// the link table stops its real first link read after its real Audit read;
// the lock owner can still publish and COMMIT on that same transaction.
// Changing GetReport to READ COMMITTED makes this test observe ready, not the
// pending projection of the snapshot in which its Audit was read.
func TestSharedAuditReportPublicReadPinsSnapshotBeforePublication(t *testing.T) {
	f := newCommonTaskServiceFixture(t, nil)
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()
	if _, err := f.pool.Exec(ctx, `UPDATE audits SET state='finalizing',paused_at=NULL WHERE audit_id=$1`, f.audit.AuditID); err != nil {
		t.Fatal(err)
	}
	var readerPID int
	if err := f.pool.QueryRow(ctx, `SELECT pg_backend_pid()`).Scan(&readerPID); err != nil {
		t.Fatal(err)
	}
	cfg := f.pool.Config().Copy()
	cfg.MaxConns = 3
	observers, err := pgxpool.NewWithConfig(ctx, cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer observers.Close()
	held, err := claimstore.New(observers, artifactpgtest.NewStorage()).Claim(ctx, auditstore.ClaimParams{HolderID: "report-snapshot-pilot", Lease: time.Minute, Limit: 1})
	if err != nil || len(held) != 1 {
		t.Fatalf("claim: %v %v", held, err)
	}
	tx, err := observers.Begin(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = tx.Rollback(context.Background()) }()
	if _, err := tx.Exec(ctx, `LOCK TABLE audit_artifact_links IN ACCESS EXCLUSIVE MODE`); err != nil {
		t.Fatal(err)
	}
	type outcome struct {
		report ReportProjection
		err    error
	}
	result := make(chan outcome, 1)
	go func() {
		report, err := f.service.GetReport(ctx, f.audit.OwnerID, f.audit.AuditID)
		result <- outcome{report, err}
	}()
	for {
		select {
		case done := <-result:
			t.Fatalf("reader never reached the held link boundary: %+v %v", done.report, done.err)
		default:
		}
		var blocked bool
		if err := observers.QueryRow(ctx, `SELECT $2::int=ANY(pg_blocking_pids($1::int))`, readerPID, tx.Conn().PgConn().PID()).Scan(&blocked); err != nil {
			t.Fatal(err)
		}
		if blocked {
			break
		}
		select {
		case <-ctx.Done():
			t.Fatal(ctx.Err())
		case <-time.After(time.Millisecond):
		}
	}
	if _, err := claimstore.New(tx, artifactpgtest.NewStorage()).FinalizeReport(ctx, held[0], f.audit.Revision); err != nil {
		t.Fatal(err)
	}
	if err := tx.Commit(ctx); err != nil {
		t.Fatal(err)
	}
	done := <-result
	if done.err != nil || done.report.Status != ReportPending || done.report.MachineArtifact != nil || done.report.SummaryArtifact != nil {
		t.Fatalf("reader combined pre/post-commit state: %+v %v", done.report, done.err)
	}
	current, err := f.service.GetReport(ctx, f.audit.OwnerID, f.audit.AuditID)
	if err != nil || current.Status != ReportReady || current.MachineArtifact == nil || current.SummaryArtifact == nil {
		t.Fatalf("fresh read missed published pair: %+v %v", current, err)
	}
}
