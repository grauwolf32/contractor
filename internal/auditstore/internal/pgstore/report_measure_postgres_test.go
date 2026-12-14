package pgstore

import (
	"context"
	"flag"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/auditdomain"
	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
	"github.com/grauwolf32/contractor/internal/persistence/postgrestest"
	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
)

// Only an explicit overlay of this test on the pre-conversion source uses
// the previous schema. The default must fail if the new owner is absent.
var measureReportBaseline = flag.Bool("report-measure-baseline", false, "measure a pre-conversion Audit report fixture")

type reportQueryStarts struct{ count atomic.Int64 }

func (s *reportQueryStarts) TraceQueryStart(ctx context.Context, _ *pgx.Conn, _ pgx.TraceQueryStartData) context.Context {
	s.count.Add(1)
	return ctx
}

func (*reportQueryStarts) TraceQueryEnd(context.Context, *pgx.Conn, pgx.TraceQueryEndData) {}

// Generated revision tokens and the Audit timestamp appear in the report.
// Give both runs byte-identical inputs, including exact revision identities.
// Seed two fixed aliases of the fixture's real immutable source version before
// activation. Neither setup nor the later inspection counts toward finalization.
func fixedReportFixture(t *testing.T, pool *pgxpool.Pool) reportFixture {
	t.Helper()
	ctx := t.Context()
	f := setupCommonTaskFixture(t, pool, "work", false)
	pin := func(scope, id, old, name, token string) *string {
		t.Helper()
		revision := "rev_" + strings.Repeat(token, 32)
		tag, err := pool.Exec(ctx, `WITH input AS (
 INSERT INTO artifact_binding_revisions(scope_kind,scope_id,namespace,name,revision,version_id)
 SELECT scope_kind,scope_id,namespace,$4,$5,version_id FROM artifact_binding_revisions
 WHERE scope_kind=$1 AND scope_id=$2 AND namespace='inputs' AND name=$3
 RETURNING scope_kind,scope_id,namespace,name,revision)
 INSERT INTO artifact_bindings(scope_kind,scope_id,namespace,name,current_revision,frozen,retained_revisions,retained_bytes)
 SELECT scope_kind,scope_id,namespace,name,revision,true,1,$6 FROM input`, scope, id, old, name, revision, f.material.SizeBytes)
		if err != nil || tag.RowsAffected() != 1 {
			t.Fatalf("pin %s source: %s %v", scope, tag, err)
		}
		return &revision
	}
	f.source.Revision = pin("project", f.audit.ProjectID, f.source.Name, "pinned", "1")
	f.source.Name = "pinned"
	f.material.Ref.Revision = pin("audit", f.audit.AuditID, f.material.Ref.Name, "selected-pinned", "2")
	f.material.Ref.Name = "selected-pinned"
	var err error
	f.audit, _, err = f.owners.Activate(ctx, auditstore.ActivateParams{
		OwnerID: f.audit.OwnerID, AuditID: f.audit.AuditID, ExpectedRevision: f.audit.Revision,
		BaselineSnapshot: commonTaskBaseline(f.source, f.material.Digest, f.material.MediaType, f.material.SizeBytes),
		DeadlineAt:       time.Now().Add(time.Hour), IdempotencyKey: "start", RequestDigest: contentdigest.Bytes([]byte("start")),
	})
	if err != nil {
		t.Fatal(err)
	}
	report := newReportFixtureFrom(t, f, 401)
	if _, err = pool.Exec(ctx, `UPDATE audits SET updated_at='2026-12-14T00:00:00.123456Z' WHERE audit_id=$1`, f.audit.AuditID); err != nil {
		t.Fatal(err)
	}
	return report
}

// Count pgx query starts (including transaction control) only during a single
// uninterrupted FinalizeReport. Measure logical bytes per retained revision or
// private page, independent of physical compression and blob deduplication.
func TestSharedPostgresAuditReportStorageMeasurement(t *testing.T) {
	ctx := t.Context()
	trace := &reportQueryStarts{}
	pool := postgrestest.NewPool(t, ctx, "", postgrestest.Options{Configure: func(c *pgxpool.Config) { c.MaxConns = 1; c.ConnConfig.Tracer = trace }})
	f := fixedReportFixture(t, pool)
	type totals struct{ bindings, revisions, receipts, links, versions, blobs int }
	inspect := func() totals {
		t.Helper()
		var n totals
		if err := pool.QueryRow(ctx, `SELECT (SELECT count(*) FROM artifact_bindings),
 (SELECT count(*) FROM artifact_binding_revisions),
 (SELECT count(*) FROM mutation_receipts),
 (SELECT count(*) FROM audit_artifact_links),
 (SELECT count(*) FROM artifact_versions),
 (SELECT count(*) FROM artifact_blobs)`).Scan(&n.bindings, &n.revisions, &n.receipts, &n.links, &n.versions, &n.blobs); err != nil {
			t.Fatal(err)
		}
		return n
	}
	before := inspect()
	trace.count.Store(0)
	changed, err := f.claims.FinalizeReport(ctx, f.claim, f.audit.Revision)
	queries := trace.count.Load()
	if err != nil || !changed || queries < 1 || mustReportAudit(t, f.commonTaskFixture).State != auditstore.AuditCompleted {
		t.Fatalf("finalization changed=%t queries=%d err=%v", changed, queries, err)
	}
	after := inspect()
	delta := totals{
		bindings: after.bindings - before.bindings, revisions: after.revisions - before.revisions,
		receipts: after.receipts - before.receipts, links: after.links - before.links,
		versions: after.versions - before.versions, blobs: after.blobs - before.blobs,
	}
	scope, err := artifacts.AuditScope(f.audit.AuditID)
	if *measureReportBaseline {
		scope, err = artifacts.ProjectScope(f.audit.ProjectID)
	}
	if err != nil {
		t.Fatal(err)
	}
	reader, err := f.service.Scoped(scope)
	if err != nil {
		t.Fatal(err)
	}
	type footprint struct {
		Bindings, Revisions, Rows, Bytes, DistinctSHA int
		OrderedSHA                                    string
	}
	artifactsFor := func(pattern string) footprint {
		t.Helper()
		var m footprint
		err := pool.QueryRow(ctx, `SELECT count(DISTINCT b.name),count(*),coalesce(sum(octet_length(p.payload)),0),
 count(DISTINCT p.sha256),coalesce(encode(sha256(string_agg(p.sha256,''::bytea ORDER BY r.name)),'hex'),'')
 FROM artifact_binding_revisions r JOIN artifact_bindings b USING(scope_kind,scope_id,namespace,name)
 JOIN artifact_versions v USING(version_id) JOIN artifact_blobs p ON p.sha256=v.blob_sha256
 WHERE r.scope_kind=$1 AND r.scope_id=$2 AND r.namespace=$3 AND r.name LIKE $4
 AND b.frozen AND b.current_revision=r.revision AND sha256(p.payload)=p.sha256`, scope.Kind(), scope.ID(), auditdomain.ArtifactNamespace(f.audit.AuditID), pattern).Scan(&m.Bindings, &m.Revisions, &m.Bytes, &m.DistinctSHA, &m.OrderedSHA)
		if err != nil {
			t.Fatal(err)
		}
		return m
	}
	pages := artifactsFor("report-%-page-%")
	pair := artifactsFor("report-%-report.%")
	if *measureReportBaseline {
		if pages.Bindings != 22 || pages.Revisions != 22 {
			t.Fatalf("missing original page bindings: %+v", pages)
		}
	} else {
		if pages.Bindings != 0 || pages.Revisions != 0 {
			t.Fatalf("temporary page artifacts: %+v", pages)
		}
		if err := pool.QueryRow(ctx, `SELECT count(*),sum(octet_length(payload)),count(DISTINCT sha256),
 encode(sha256(string_agg(sha256,''::bytea ORDER BY ordinal)),'hex')
 FROM audit_report_pages WHERE audit_id=$1 AND sha256=sha256(payload)`, f.audit.AuditID).Scan(&pages.Rows, &pages.Bytes, &pages.DistinctSHA, &pages.OrderedSHA); err != nil {
			t.Fatal(err)
		}
	}
	t.Logf("tasks=401 query_starts=%d owner=%s new_bindings=%d new_revisions=%d mutation_receipts=%d->%d exact_links=%d->%d", queries, scope.Kind(), delta.bindings, delta.revisions, before.receipts, after.receipts, before.links, after.links)
	t.Logf("new_versions=%d new_blobs=%d logical_bytes=%d pages=%+v pair=%+v", delta.versions, delta.blobs, pages.Bytes+pair.Bytes, pages, pair)
	wantArtifacts := pages.Bindings + 2
	if pages.Rows+pages.Revisions != 22 || pages.Bytes != 294852 || pages.DistinctSHA != 22 ||
		pair.Bindings != 2 || pair.Revisions != 2 || pair.DistinctSHA != 2 || pair.Bytes <= 0 ||
		delta != (totals{bindings: wantArtifacts, revisions: wantArtifacts, links: 2, versions: wantArtifacts, blobs: wantArtifacts}) {
		t.Fatalf("unexpected report footprint: %+v", delta)
	}
	for _, key := range []string{auditstore.ReportMachineLogicalKey, auditstore.ReportSummaryLogicalKey} {
		link, err := f.reads.GetArtifactLink(ctx, f.audit.AuditID, key)
		if err != nil || link.Scope != scope.Kind() {
			t.Fatalf("exact link %s: %v %v", key, link, err)
		}
		if _, err = reader.ReadExact(ctx, link.Artifact); err != nil {
			t.Fatal(err)
		}
	}
}
