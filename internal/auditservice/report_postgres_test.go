package auditservice

import (
	"context"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/auditstore/claimstore"
	"github.com/grauwolf32/contractor/internal/auditstore/querystore"
	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
)

func TestSharedAuditReportSnapshotAcrossPublication(t *testing.T) {
	f := newCommonTaskServiceFixture(t, nil)
	ctx := t.Context()
	// This fixture starts paused; seed the finalizing boundary with no Tasks
	// or child Runs. The controller/drain path is exercised by its own real test.
	if _, err := f.pool.Exec(ctx, `UPDATE audits SET state='finalizing',paused_at=NULL WHERE audit_id=$1`, f.audit.AuditID); err != nil {
		t.Fatal(err)
	}
	cfg := f.pool.Config().Copy()
	cfg.MaxConns = 3
	pool, err := pgxpool.NewWithConfig(ctx, cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer pool.Close()
	claims := claimstore.New(pool, artifactpgtest.NewStorage())
	held, err := claims.Claim(ctx, auditstore.ClaimParams{HolderID: "report-reader-test", Lease: time.Minute, Limit: 1})
	if err != nil || len(held) != 1 {
		t.Fatalf("claim: %v %v", held, err)
	}
	tx, err := pool.BeginTx(ctx, pgx.TxOptions{IsoLevel: pgx.RepeatableRead, AccessMode: pgx.ReadOnly})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = tx.Rollback(context.Background()) }()
	reads := querystore.New(tx, artifactpgtest.NewStorage())
	audit, err := reads.Get(ctx, f.audit.OwnerID, f.audit.AuditID)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = claims.FinalizeReport(ctx, held[0], audit.Revision); err != nil {
		t.Fatal(err)
	}
	snapshot, err := readReport(ctx, audit.OwnerID, audit.AuditID, reads, artifacts.NewService(artifactpgtest.NewStorage().Repository(tx)))
	if err != nil || snapshot.Status != ReportPending || snapshot.MachineArtifact != nil || snapshot.SummaryArtifact != nil {
		t.Fatalf("snapshot mixed publication states: %+v %v", snapshot, err)
	}
	if err := tx.Commit(ctx); err != nil {
		t.Fatal(err)
	}
	ready, err := f.service.GetReport(ctx, audit.OwnerID, audit.AuditID)
	if err != nil || ready.Status != ReportReady || ready.MachineArtifact == nil || ready.SummaryArtifact == nil {
		t.Fatalf("new snapshot missed exact pair: %+v %v", ready, err)
	}
}
