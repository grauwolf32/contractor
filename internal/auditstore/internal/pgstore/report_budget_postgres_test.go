package pgstore

import (
	"encoding/json"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/auditdomain"
	"github.com/grauwolf32/contractor/internal/auditstore"
	persistencepostgres "github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/jackc/pgx/v5"
)

func TestPostgresAuditReportCumulativeBudgetSurvivesRebuildsAndHandover(t *testing.T) {
	f := newReportFixture(t, 801)
	ctx := t.Context()
	for build := 0; build <= reportRebuilds; build++ {
		if err := f.claims.RenewClaim(ctx, f.claim, time.Minute); err != nil {
			t.Fatal(err)
		}
		if _, err := f.claims.FinalizeReport(ctx, f.claim, f.audit.Revision); err != nil {
			t.Fatal(err)
		}
		p := f.progress(t)
		var pages, bytes int
		if err := f.pool.QueryRow(ctx, `SELECT count(*),coalesce(sum(retained_bytes),0) FROM artifact_bindings WHERE scope_kind='project' AND scope_id=$1 AND namespace=$2 AND name LIKE 'report-%-page-%'`, f.audit.ProjectID, auditdomain.ArtifactNamespace(f.audit.AuditID)).Scan(&pages, &bytes); err != nil {
			t.Fatal(err)
		}
		if p.Rebuilds != build || p.TotalPages != pages || p.TotalBytes != bytes || p.Pages != 32 || p.TotalPages != (build+1)*32 {
			t.Fatalf("lost cumulative charge: %+v, bindings=%d/%d", p, pages, bytes)
		}
		if build == 1 {
			if err := f.claims.ReleaseClaim(ctx, f.claim); err != nil {
				t.Fatal(err)
			}
			f.claims = NewClaimStore(f.pool, artifactpgtest.NewStorage())
			held, err := f.claims.Claim(ctx, auditstore.ClaimParams{HolderID: "budget-successor", Lease: time.Minute, Limit: 1})
			if err != nil || len(held) != 1 {
				t.Fatalf("handover: %+v %v", held, err)
			}
			f.claim = held[0]
		}
		if err := persistencepostgres.InTx(ctx, f.pool, pgx.TxOptions{}, func(tx pgx.Tx) error {
			owner := NewFindingEventsTx(tx, artifactpgtest.NewStorage())
			if err := owner.LockFindingCorrelationFence(ctx, f.audit.ProjectID); err != nil {
				return err
			}
			return owner.AdvanceFindingHistory(ctx, f.audit.ProjectID)
		}); err != nil {
			t.Fatal(err)
		}
	}
	if changed, err := f.claims.FinalizeReport(ctx, f.claim, f.audit.Revision); err != nil || !changed {
		t.Fatalf("exhaustion: %v %v", changed, err)
	}
	assertReportBudgetFailure(t, f)
	churnPurge(t, f)
}

func TestPostgresAuditReportCumulativePageAndByteExhaustionWritesNothing(t *testing.T) {
	for _, kind := range []string{"pages", "bytes", "audit-rebuild"} {
		t.Run(kind, func(t *testing.T) {
			f := newReportFixture(t, 1)
			if _, _, err := f.claims.finalizeReportStep(t.Context(), f.claim, f.audit.Revision); err != nil {
				t.Fatal(err)
			}
			p := f.progress(t)
			switch kind {
			case "pages":
				p.TotalPages = reportPages
			case "bytes":
				p.TotalBytes = reportMachineBytes
			case "audit-rebuild":
				p.Rebuilds = reportRebuilds
				if err := NewRunDeletion(f.pool, artifactpgtest.NewStorage()).InvalidateDeletedRunProjections(t.Context(), []string{f.audit.AuditID}); err != nil {
					t.Fatal(err)
				}
				f.audit = mustReportAudit(t, f.commonTaskFixture)
			}
			raw, _ := json.Marshal(p)
			if _, err := f.pool.Exec(t.Context(), `UPDATE audits SET report_progress=$2 WHERE audit_id=$1`, f.audit.AuditID, raw); err != nil {
				t.Fatal(err)
			}
			if _, err := f.claims.FinalizeReport(t.Context(), f.claim, f.audit.Revision); err != nil {
				t.Fatal(err)
			}
			assertReportBudgetFailure(t, f)
			var pages int
			if err := f.pool.QueryRow(t.Context(), `SELECT count(*) FROM artifact_bindings WHERE scope_kind='project' AND scope_id=$1 AND namespace=$2 AND name LIKE 'report-%-page-%'`, f.audit.ProjectID, auditdomain.ArtifactNamespace(f.audit.AuditID)).Scan(&pages); err != nil || pages != 1 {
				t.Fatalf("exhaustion appended a page: %d %v", pages, err)
			}
			churnPurge(t, f)
		})
	}
}

func TestPostgresAuditReportCheckpointRollbackDoesNotCharge(t *testing.T) {
	f := newReportFixture(t, 1)
	if _, _, err := f.claims.finalizeReportStep(t.Context(), f.claim, f.audit.Revision); err != nil {
		t.Fatal(err)
	}
	before := f.progress(t)
	tx, err := f.pool.Begin(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = tx.Rollback(t.Context()) }()
	if _, _, err := NewClaimStore(tx, artifactpgtest.NewStorage()).finalizeReportStep(t.Context(), f.claim, f.audit.Revision); err != nil {
		t.Fatal(err)
	}
	if err := tx.Rollback(t.Context()); err != nil {
		t.Fatal(err)
	}
	if f.progress(t) != before {
		t.Fatal("rolled-back checkpoint changed its charge")
	}
	if _, _, err := NewClaimStore(f.pool, artifactpgtest.NewStorage()).finalizeReportStep(t.Context(), f.claim, f.audit.Revision); err != nil {
		t.Fatal(err)
	}
	after := f.progress(t)
	var pages, bytes int
	if err := f.pool.QueryRow(t.Context(), `SELECT count(*),sum(retained_bytes) FROM artifact_bindings WHERE scope_kind='project' AND scope_id=$1 AND namespace=$2 AND name LIKE 'report-%-page-%'`, f.audit.ProjectID, auditdomain.ArtifactNamespace(f.audit.AuditID)).Scan(&pages, &bytes); err != nil {
		t.Fatal(err)
	}
	if after.TotalPages != before.TotalPages+1 || after.TotalPages != pages || after.TotalBytes != bytes {
		t.Fatalf("retry charged rolled-back work: before=%+v after=%+v bindings=%d/%d", before, after, pages, bytes)
	}
}

func assertReportBudgetFailure(t *testing.T, f reportFixture) {
	t.Helper()
	a := mustReportAudit(t, f.commonTaskFixture)
	if a.State != auditstore.AuditFailed || a.StopReason == nil || a.StopReason.Code != "report-budget-exhausted" || f.linkCount(t) != 0 {
		t.Fatalf("budget outcome: %+v", a)
	}
	var cleared bool
	if err := f.pool.QueryRow(t.Context(), `SELECT report_progress IS NULL FROM audits WHERE audit_id=$1`, a.AuditID).Scan(&cleared); err != nil || !cleared {
		t.Fatalf("terminal budget cursor: %v %v", cleared, err)
	}
}
