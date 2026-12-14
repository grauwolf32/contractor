package auditservice

import (
	"bytes"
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

	var private bool
	if err := pool.QueryRow(ctx, `SELECT
 (SELECT count(*)=2 AND bool_and(artifact_scope='audit') FROM audit_artifact_links WHERE audit_id=$1 AND logical_key IN ('report/machine','report/summary'))
 AND (SELECT count(*)=2 AND bool_and(frozen AND retained_revisions=1) FROM artifact_bindings WHERE scope_kind='audit' AND scope_id=$1 AND name LIKE 'report-%-report.%')
 AND NOT EXISTS(SELECT FROM artifact_bindings WHERE scope_kind='project' AND scope_id=$2 AND namespace LIKE 'audit-%')`, audit.AuditID, audit.ProjectID).Scan(&private); err != nil || !private {
		t.Fatalf("report leaked into the Project or lost its pair: %v", err)
	}
	for _, part := range []struct {
		key   string
		exact *auditstore.ExactArtifact
		data  []byte
	}{
		{auditstore.ReportMachineLogicalKey, ready.MachineArtifact, ready.Machine},
		{auditstore.ReportSummaryLogicalKey, ready.SummaryArtifact, []byte(ready.Summary)},
	} {
		read, err := f.service.ReadArtifact(ctx, audit.OwnerID, audit.AuditID, part.key, *part.exact.Ref.Revision)
		if err != nil || !bytes.Equal(read.Payload.Data, part.data) || !read.Ref.SameExact(part.exact.Ref) {
			t.Fatalf("download %s = %v", part.key, err)
		}
		if _, err := f.service.ReadArtifact(ctx, "foreign", audit.AuditID, part.key, *part.exact.Ref.Revision); err == nil {
			t.Fatalf("foreign %s download", part.key)
		}
	}
}
