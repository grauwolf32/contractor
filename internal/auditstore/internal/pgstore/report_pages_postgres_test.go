package pgstore

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"sync/atomic"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/auditdomain"
	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
	persistencepostgres "github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/grauwolf32/contractor/internal/persistence/postgrestest"
	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
)

type reportStorageTrace struct{ total, writes, reads atomic.Int64 }

func (s *reportStorageTrace) TraceQueryStart(ctx context.Context, _ *pgx.Conn, q pgx.TraceQueryStartData) context.Context {
	s.total.Add(1)
	switch q.SQL {
	case saveReportPageSQL:
		s.writes.Add(1)
	case reportPageBatchSQL:
		s.reads.Add(1)
	}
	return ctx
}
func (s *reportStorageTrace) TraceQueryEnd(context.Context, *pgx.Conn, pgx.TraceQueryEndData) {}

func (f reportFixture) exactPair(t *testing.T, db persistencepostgres.DBTX) [2][]byte {
	t.Helper()
	storage := artifactpgtest.NewStorage()
	reader := reportServiceReader{service: artifacts.NewService(storage.Repository(db)), projectID: f.audit.ProjectID, auditID: f.audit.AuditID}
	var result [2][]byte
	for index, key := range []string{auditstore.ReportMachineLogicalKey, auditstore.ReportSummaryLogicalKey} {
		link, err := NewQueryStore(db, storage).GetArtifactLink(t.Context(), f.audit.AuditID, key)
		if err != nil {
			t.Fatal(err)
		}
		id := f.audit.ProjectID
		if link.Scope == artifacts.ScopeAudit {
			id = f.audit.AuditID
		}
		read, err := reader.ReadExact(t.Context(), string(link.Scope), id, link.Artifact)
		if err != nil {
			t.Fatal(err)
		}
		result[index] = read.Payload.Data
	}
	return result
}

// Compare the same pinned inputs before and after a lost checkpoint reply,
// timeout and handover. Both paths use one pool connection.
func TestSharedPostgresAuditReportPageStorageWork(t *testing.T) {
	trace := &reportStorageTrace{}
	ctx := t.Context()
	pool := postgrestest.NewPool(t, ctx, "", postgrestest.Options{Configure: func(c *pgxpool.Config) { c.MaxConns = 1; c.ConnConfig.Tracer = trace }})
	f := newReportFixtureFrom(t, commonTaskFixtureOnPool(t, pool, "work"), 401)
	tx, err := pool.Begin(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = tx.Rollback(context.Background()) }()
	if _, err := NewClaimStore(tx, artifactpgtest.NewStorage()).FinalizeReport(ctx, f.claim, f.audit.Revision); err != nil {
		t.Fatal(err)
	}
	pair := f.exactPair(t, tx)
	if err := tx.Rollback(ctx); err != nil {
		t.Fatal(err)
	}

	trace.total.Store(0)
	trace.reads.Store(0)
	trace.writes.Store(0)
	if _, _, err := f.claims.finalizeReportStep(ctx, f.claim, f.audit.Revision); err != nil {
		t.Fatal(err)
	}
	expired, cancel := context.WithDeadline(ctx, time.Time{})
	defer cancel()
	if _, err := f.claims.FinalizeReport(expired, f.claim, f.audit.Revision); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("timeout: %v", err)
	}
	if err := f.claims.ReleaseClaim(ctx, f.claim); err != nil {
		t.Fatal(err)
	}
	f.claims = NewClaimStore(pool, artifactpgtest.NewStorage())
	held, err := f.claims.Claim(ctx, auditstore.ClaimParams{HolderID: "resume", Lease: time.Minute, Limit: 1})
	if err != nil || len(held) != 1 {
		t.Fatalf("takeover: %v %v", held, err)
	}
	f.claim = held[0]
	if _, err := f.claims.FinalizeReport(ctx, f.claim, f.audit.Revision); err != nil {
		t.Fatal(err)
	}
	queries := trace.total.Load()
	var bindings, logical, count int
	if err := pool.QueryRow(ctx, `SELECT count(*) FROM artifact_bindings WHERE name LIKE 'report-%-page-%'`).Scan(&bindings); err != nil {
		t.Fatal(err)
	}
	if err := pool.QueryRow(ctx, `SELECT count(*),sum(octet_length(payload)) FROM audit_report_pages WHERE audit_id=$1`, f.audit.AuditID).Scan(&count, &logical); err != nil {
		t.Fatal(err)
	}
	if count < 3 || trace.writes.Load() != int64(count) || trace.reads.Load() != 1 || bindings != 0 || f.linkCount(t) != 2 {
		t.Fatalf("queries=%d writes=%d reads=%d pages=%d bytes=%d bindings=%d", queries, trace.writes.Load(), trace.reads.Load(), count, logical, bindings)
	}
	recovered := f.exactPair(t, pool)
	for i := range pair {
		if !bytes.Equal(pair[i], recovered[i]) {
			t.Fatalf("recovered report part %d differs", i)
		}
	}
}

func TestSharedPostgresAuditReportPageIntegrity(t *testing.T) {
	for _, fault := range []string{"collision", "missing", "extra", "digest", "shape", "execution", "order"} {
		t.Run(fault, func(t *testing.T) {
			f := newReportFixture(t, 1)
			ctx := t.Context()
			exec := func(statement string, args ...any) {
				t.Helper()
				if _, err := f.pool.Exec(ctx, statement, args...); err != nil {
					t.Fatal(err)
				}
			}
			if fault == "collision" {
				exec(`INSERT INTO audit_report_pages SELECT $1,$2,revision,0,$4::bytea,octet_length($4::bytea),sha256($4::bytea)
				  FROM finding_correlation_fences WHERE project_id=$3`, f.audit.AuditID, f.audit.Revision, f.audit.ProjectID, []byte(`{"kind":"tasks","entries":[]}`))
			} else {
				p := f.prepared(t)
				if _, err := f.pool.Exec(ctx, `UPDATE audit_report_pages SET ordinal=ordinal`); err == nil {
					t.Fatal("checkpoint was mutable")
				}
				switch fault {
				case "missing":
					exec(`DELETE FROM audit_report_pages WHERE ordinal=1`)
				case "extra":
					exec(`INSERT INTO audit_report_pages SELECT audit_id,audit_revision,project_revision,$1,payload,size_bytes,sha256 FROM audit_report_pages WHERE ordinal=1`, p.Pages)
				case "digest":
					// Damage the digest below the SQL guards to exercise the reader.
					exec(`ALTER TABLE audit_report_pages DISABLE TRIGGER audit_report_pages_immutable`)
					exec(`ALTER TABLE audit_report_pages DROP CONSTRAINT audit_report_pages_payload_check`)
					exec(`UPDATE audit_report_pages SET sha256=sha256('wrong'::bytea) WHERE ordinal=1`)
				default:
					raw := []byte(map[string]string{
						"shape":     `{"kind":"executions","entries":[],"unknown":true}`,
						"execution": `{"kind":"executions","entries":[{}]}`,
						"order":     `{"kind":"findings","entries":[]}`,
					}[fault])
					exec(`WITH gone AS (DELETE FROM audit_report_pages WHERE ordinal=1 RETURNING *)
					 INSERT INTO audit_report_pages SELECT audit_id,audit_revision,project_revision,ordinal,$1::bytea,octet_length($1::bytea),sha256($1::bytea) FROM gone`, raw)
					exec(`UPDATE audits SET report_progress=report_progress||jsonb_build_object('bytes',total,'totalBytes',total) FROM (SELECT sum(size_bytes) total FROM audit_report_pages) q`)
				}
			}
			if _, err := f.claims.FinalizeReport(ctx, f.claim, f.audit.Revision); err != nil {
				t.Fatal(err)
			}
			a := mustReportAudit(t, f.commonTaskFixture)
			if a.State != auditstore.AuditFailed || a.StopReason == nil || a.StopReason.Code != "report-invalid" || f.linkCount(t) != 0 {
				t.Fatalf("invalid pages produced %v %v", a.State, a.StopReason)
			}
		})
	}
}

func TestSharedPostgresAuditReportPageStorageLimitsAndPurge(t *testing.T) {
	f := newReportFixture(t, 0)
	ctx := t.Context()
	// The prior generation leaves just enough room for a new build with
	// three empty phases. JSON padding charges the exact bytes before TOAST.
	page := []byte(`{"kind":"tasks","entries":[]}`)
	previous := reportProgress{
		AuditRevision: 1, ProjectRevision: 1, Phase: "tasks", Pages: reportPages - 3,
		Bytes: reportMachineBytes - len(page) - len(`{"kind":"executions","entries":[]}`) - len(`{"kind":"findings","entries":[]}`),
	}
	previous.TotalPages, previous.TotalBytes = previous.Pages, previous.Bytes
	raw, err := json.Marshal(previous)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := f.pool.Exec(ctx, `UPDATE audits SET report_progress=$2 WHERE audit_id=$1`, f.audit.AuditID, raw); err != nil {
		t.Fatal(err)
	}
	if _, err := f.pool.Exec(ctx, `
	 WITH sizes AS (
	  SELECT n, CASE WHEN n<7 THEN $3::int WHEN n=7 THEN $4::int-7*$3-($2-8)*octet_length($5::bytea)
	                    ELSE octet_length($5::bytea) END AS size FROM generate_series(0,$2::int-1) n
	 ), pages AS (
	  SELECT n, size, $5::bytea||convert_to(repeat(' ',size-octet_length($5::bytea)),'UTF8') AS payload FROM sizes
	 )
	 INSERT INTO audit_report_pages SELECT $1,1,1,n,payload,size,sha256(payload) FROM pages`,
		f.audit.AuditID, previous.Pages, reportPageBytes, previous.Bytes, page); err != nil {
		t.Fatal(err)
	}
	for _, over := range []struct{ ordinal, size int }{{reportPages, len(page)}, {0, reportPageBytes + 1}} {
		if _, err := f.pool.Exec(ctx, `INSERT INTO audit_report_pages SELECT $1,1,2,$2,raw,$3,sha256(raw) FROM (SELECT convert_to(repeat(' ',$3),'UTF8') raw) q`, f.audit.AuditID, over.ordinal, over.size); persistencepostgres.Classify(err) != persistencepostgres.ClassInvalid {
			t.Fatalf("accepted out-of-range page or unexpected rejection: %v", err)
		}
	}
	if _, err := f.claims.FinalizeReport(ctx, f.claim, f.audit.Revision); err != nil {
		t.Fatal(err)
	}
	a := mustReportAudit(t, f.commonTaskFixture)
	var total, charged int
	if err := f.pool.QueryRow(ctx, `SELECT count(*),sum(size_bytes) FROM audit_report_pages WHERE audit_id=$1`, a.AuditID).Scan(&total, &charged); err != nil {
		t.Fatal(err)
	}
	if total != reportPages || charged != reportMachineBytes || a.State != auditstore.AuditCompleted || f.linkCount(t) != 2 {
		t.Fatalf("at-limit build: %d pages, %d bytes, %s", total, charged, a.State)
	}
	if _, _, err := f.owners.RequestDelete(ctx, auditstore.DeleteParams{OwnerID: a.OwnerID, AuditID: a.AuditID, ExpectedRevision: a.Revision, IdempotencyKey: "purge", RequestDigest: contentdigest.Bytes([]byte("purge"))}); err != nil {
		t.Fatal(err)
	}
	store := newTestStore(f.pool)
	for left := reportPages; left > 0; {
		if err := store.PurgeClaimed(ctx, f.claim, auditdomain.ArtifactNamespace(a.AuditID)); err != nil {
			t.Fatal(err)
		}
		var remaining int
		if err := f.pool.QueryRow(ctx, `SELECT count(*) FROM audit_report_pages WHERE audit_id=$1`, a.AuditID).Scan(&remaining); err != nil {
			t.Fatal(err)
		}
		if remaining >= left || left-remaining > persistencepostgres.CleanupBatchRows {
			t.Fatalf("purge: %d -> %d", left, remaining)
		}
		left = remaining
	}
}
