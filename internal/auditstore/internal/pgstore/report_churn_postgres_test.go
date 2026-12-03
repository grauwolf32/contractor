package pgstore

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/auditdomain"
	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
	persistencepostgres "github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/grauwolf32/contractor/internal/persistence/postgrestest"
	"github.com/grauwolf32/contractor/internal/projectstore"
	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgconn"
	"github.com/jackc/pgx/v5/pgxpool"
)

// Measure returned source rows at the production query boundary. This does not
// claim a count of physical heap visits or a storage-engine byte footprint.
type reportChurnTrace struct {
	sync.Mutex
	rows     int64
	failures []string
}

func (s *reportChurnTrace) TraceQueryStart(ctx context.Context, _ *pgx.Conn, q pgx.TraceQueryStartData) context.Context {
	selected := q.SQL == reportExecutionsSQL || q.SQL == reportFindingCandidatesSQL || q.SQL == fmt.Sprintf(taskPageSQL, "")
	return context.WithValue(ctx, reportChurnTraceKey{}, selected)
}

type reportChurnTraceKey struct{}

func (s *reportChurnTrace) TraceQueryEnd(ctx context.Context, _ *pgx.Conn, q pgx.TraceQueryEndData) {
	var failure *pgconn.PgError
	if errors.As(q.Err, &failure) {
		s.Lock()
		s.failures = append(s.failures, failure.Code+":"+failure.ConstraintName)
		s.Unlock()
	}
	if selected, _ := ctx.Value(reportChurnTraceKey{}).(bool); selected && q.Err == nil {
		s.Lock()
		s.rows += q.CommandTag.RowsAffected()
		s.Unlock()
	}
}

func (s *reportChurnTrace) count() int64 { s.Lock(); defer s.Unlock(); return s.rows }

func reportChurnAdvanced(before, after reportProgress) bool {
	return before.AuditRevision != after.AuditRevision || before.ProjectRevision != after.ProjectRevision || after.Pages > before.Pages
}

func TestPostgresAuditReportChurnOraclesRejectRepeatedCursorAndStalePublish(t *testing.T) {
	f := newReportFixture(t, 1)
	ctx := t.Context()
	if _, _, err := f.claims.finalizeReportStep(ctx, f.claim, f.audit.Revision); err != nil {
		t.Fatal(err)
	}
	first := f.progress(t)
	// Repeat a committed cursor through a test-owned stored-state mutation.
	// Frozen-page replay is valid, but the study must detect that no work advanced.
	repeated := reportProgress{AuditRevision: first.AuditRevision, ProjectRevision: first.ProjectRevision, Phase: "tasks"}
	raw, _ := json.Marshal(repeated)
	if _, err := f.pool.Exec(ctx, `UPDATE audits SET report_progress=$2 WHERE audit_id=$1`, f.audit.AuditID, raw); err != nil {
		t.Fatal(err)
	}
	if _, _, err := f.claims.finalizeReportStep(ctx, f.claim, f.audit.Revision); err != nil {
		t.Fatal(err)
	}
	if reportChurnAdvanced(first, f.progress(t)) {
		t.Fatal("repeated committed cursor escaped the progress oracle")
	}
	ready := f.prepared(t)
	if err := persistencepostgres.InTx(ctx, f.pool, pgx.TxOptions{}, func(tx pgx.Tx) error {
		owner := NewFindingEventsTx(tx, artifactpgtest.NewStorage())
		if err := owner.LockFindingCorrelationFence(ctx, f.audit.ProjectID); err != nil {
			return err
		}
		return owner.AdvanceFindingHistory(ctx, f.audit.ProjectID)
	}); err != nil {
		t.Fatal(err)
	}
	if _, done, err := f.claims.finalizeReportStep(ctx, f.claim, f.audit.Revision); err != nil || done || f.linkCount(t) != 0 {
		t.Fatalf("stale build published: %v %v", done, err)
	}
	if after := f.progress(t); after.ProjectRevision != ready.ProjectRevision+1 || after.Pages != 1 {
		t.Fatalf("stale build did not restart: %+v", after)
	}
}

func reportChurnSibling(t *testing.T, f commonTaskFixture, id string) commonTaskFixture {
	t.Helper()
	ctx := t.Context()
	a, _, err := f.owners.CreateDraft(ctx, auditstore.CreateDraftParams{
		AuditID: id, OwnerID: f.audit.OwnerID, ProjectID: f.audit.ProjectID,
		Profile: f.audit.Profile, ProfileSnapshot: f.audit.ProfileSnapshot,
		InputSelection: json.RawMessage(`{}`), Limits: f.audit.Limits,
		IdempotencyKey: id, RequestDigest: contentdigest.Bytes([]byte(id)),
	})
	if err != nil {
		t.Fatal(err)
	}
	projectScope, _ := artifacts.ProjectScope(a.ProjectID)
	auditScope, _ := artifacts.AuditScope(a.AuditID)
	retained, err := f.service.Fork(ctx, artifacts.Fork{Kind: artifacts.LineageAuditInput, Source: projectScope, SourceRef: f.source, Target: auditScope, TargetRef: contracts.ArtifactRef{Namespace: "inputs", Name: "selected-source"}, Frozen: true})
	if err != nil {
		t.Fatal(err)
	}
	f.material.ScopeID, f.material.Ref = a.AuditID, retained.TargetRef
	a, _, err = f.owners.Activate(ctx, auditstore.ActivateParams{OwnerID: a.OwnerID, AuditID: a.AuditID, ExpectedRevision: a.Revision, BaselineSnapshot: commonTaskBaseline(f.source, f.material.Digest, f.material.MediaType, f.material.SizeBytes), DeadlineAt: time.Now().Add(time.Hour), IdempotencyKey: id + "-start", RequestDigest: contentdigest.Bytes([]byte(id + "-start"))})
	if err != nil {
		t.Fatal(err)
	}
	f.audit = a
	return f
}

func reportChurnWriter(t *testing.T, common commonTaskFixture) collectingAuditFixture {
	t.Helper()
	ctx := t.Context()
	params := common.acceptance(1, common.audit.AuditID+"-task")
	params.Tasks[0].Document.TaskID = common.audit.AuditID + "-task"
	params.Tasks[0].Source.Key = params.Tasks[0].Document.TaskID
	params.RequestDigest, _ = contentdigest.CanonicalJSON(params.Tasks)
	accepted, _, err := common.owners.AcceptTasks(ctx, params)
	if err != nil {
		t.Fatal(err)
	}
	store := newTestStore(common.pool)
	held, err := store.Claim(ctx, auditstore.ClaimParams{HolderID: common.audit.AuditID + "-writer", Lease: time.Minute, Limit: 1})
	if err != nil || len(held) != 1 || held[0].AuditID != common.audit.AuditID {
		t.Fatalf("writer claim: %+v %v", held, err)
	}
	execution, _, err := store.SelectTasks(ctx, auditstore.SelectTasksParams{Claim: held[0], TaskIDs: accepted.TaskIDs})
	if err != nil {
		t.Fatal(err)
	}
	execution, err = insertAndBindTestRun(t, ctx, common.pool, held[0], execution, "run-"+common.audit.AuditID, common.audit.OwnerID, common.audit.ProjectID)
	if err != nil {
		t.Fatal(err)
	}
	return collectingAuditFixture{ctx: ctx, pool: common.pool, store: store, project: projectstore.Project{ProjectID: common.audit.ProjectID}, audit: common.audit, claim: held[0], execution: execution, itemID: accepted.TaskIDs[0]}
}

// Each schedule runs two report owners and two writer Audits in the same
// Project. Barriers are committed transactions, not scheduler timing.
func TestPostgresAuditReportChurnStudy(t *testing.T) {
	for _, tasks := range []int{1, 801} {
		for _, source := range []string{"relevant-edit", "unrelated-intake", "unrelated-history", "different-project"} {
			for _, changes := range []int{0, 1, 8, 32} {
				t.Run(fmt.Sprintf("tasks=%d/%s/changes=%d", tasks, source, changes), func(t *testing.T) {
					ctx := t.Context()
					trace := &reportChurnTrace{}
					t.Cleanup(func() {
						if t.Failed() {
							t.Logf("SQL constraints: %v", trace.failures)
						}
					})
					pool := postgrestest.NewPool(t, ctx, "", postgrestest.Options{Configure: func(c *pgxpool.Config) { c.ConnConfig.Tracer = trace }})
					base := commonTaskFixtureOnPool(t, pool, "churn")
					first := newReportFixtureFrom(t, base, tasks)
					second := newReportFixtureFrom(t, reportChurnSibling(t, base, "churn-second"), tasks)
					writers := []collectingAuditFixture{
						reportChurnWriter(t, reportChurnSibling(t, base, "churn-writer-one")),
						reportChurnWriter(t, reportChurnSibling(t, base, "churn-writer-two")),
					}
					other := reportChurnWriter(t, commonTaskFixtureOnPool(t, pool, "churn-other"))
					proposal := testExact("audit-findings", "churn-proposal", "churn-r1")
					proposal.MediaType, proposal.SizeBytes = "application/json", 128
					findingID := insertAuditChildFinding(t, writers[0], "churn-initial", proposal)
					if source == "relevant-edit" {
						if err := persistencepostgres.InTx(ctx, pool, pgx.TxOptions{}, func(tx pgx.Tx) error {
							for _, f := range []reportFixture{first, second} {
								if err := NewFindingEventsTx(tx, artifactpgtest.NewStorage()).linkFindingSourceAudit(ctx, "churn-initial", f.audit.AuditID); err != nil {
									return err
								}
							}
							return nil
						}); err != nil {
							t.Fatal(err)
						}
					}
					beforeRows := trace.count()
					var observations []map[string]any
					previous := map[string]reportProgress{}
					for round := 0; round <= changes; round++ {
						for _, f := range []*reportFixture{&first, &second} {
							if err := f.claims.RenewClaim(ctx, f.claim, time.Minute); err != nil {
								t.Fatal(err)
							}
							// With one Task a single checkpoint exposes the race;
							// with 801 Tasks a full 32-checkpoint controller pass does.
							if mustReportAudit(t, f.commonTaskFixture).State == auditstore.AuditCompleted {
								continue
							}
							if tasks == 1 {
								if _, _, err := f.claims.finalizeReportStep(ctx, f.claim, f.audit.Revision); err != nil {
									t.Fatal(err)
								}
							} else if _, err := f.claims.FinalizeReport(ctx, f.claim, f.audit.Revision); err != nil {
								t.Fatal(err)
							}
							if mustReportAudit(t, f.commonTaskFixture).State == auditstore.AuditCompleted {
								continue
							}
							p := f.progress(t)
							if before, ok := previous[f.audit.AuditID]; ok && !reportChurnAdvanced(before, p) {
								t.Fatalf("report made no progress: %+v", p)
							}
							previous[f.audit.AuditID] = p
							observations = append(observations, map[string]any{"audit": f.audit.AuditID, "round": round, "cursor": p})
							if round > 0 && source != "different-project" && p.Pages != map[bool]int{true: 1, false: 32}[tasks == 1] {
								t.Fatalf("did not restart: %+v", p)
							}
						}
						if round == changes {
							break
						}
						writer := writers[round%2]
						if err := persistencepostgres.InTx(ctx, pool, pgx.TxOptions{}, func(tx pgx.Tx) error {
							owner := NewFindingEventsTx(tx, artifactpgtest.NewStorage())
							if source == "relevant-edit" {
								_, err := NewOwnerTxStore(tx, artifactpgtest.NewStorage()).AssessProjectFinding(ctx, auditstore.ProjectFindingEdit{OwnerID: base.audit.OwnerID, ProjectID: base.audit.ProjectID, FindingID: findingID, ExpectedRevision: uint64(round + 1), Verdict: auditstore.VerdictNeedsEvidence, Rationale: fmt.Sprintf("Assessment %d", round)})
								return err
							}
							projectID := writer.audit.ProjectID
							if source == "different-project" {
								projectID = other.audit.ProjectID
							}
							if source == "unrelated-history" || source == "different-project" {
								if err := owner.LockFindingCorrelationFence(ctx, projectID); err != nil {
									return err
								}
								return owner.AdvanceFindingHistory(ctx, projectID)
							}
							return nil
						}); err != nil {
							t.Fatal(err)
						}
						if source == "unrelated-intake" {
							insertAuditChildFinding(t, writer, fmt.Sprintf("churn-new-%d", round), proposal)
						}
					}
					for _, f := range []*reportFixture{&first, &second} {
						if mustReportAudit(t, f.commonTaskFixture).State != auditstore.AuditCompleted {
							// Store replacement and a real claim handover retain all pages.
							if err := f.claims.ReleaseClaim(ctx, f.claim); err != nil {
								t.Fatal(err)
							}
							fresh := NewClaimStore(pool, artifactpgtest.NewStorage())
							held, err := fresh.Claim(ctx, auditstore.ClaimParams{HolderID: "churn-successor", Lease: time.Minute, Limit: 1})
							if err != nil || len(held) != 1 || held[0].AuditID != f.audit.AuditID {
								t.Fatalf("handover: %+v %v", held, err)
							}
							f.claim, f.claims = held[0], fresh
						}
						// In the worst case every source row needs a separate page,
						// plus empty phase probes and atomic publication.
						bound := tasks + changes + 8
						settle := 0
						for ; settle < bound; settle++ {
							_, done, err := f.claims.finalizeReportStep(ctx, f.claim, f.audit.Revision)
							if err != nil {
								t.Fatal(err)
							}
							if done {
								break
							}
						}
						if settle == bound || f.linkCount(t) != 2 {
							t.Fatal("did not complete after writes stopped")
						}
						var revision uint64
						if err := pool.QueryRow(ctx, `SELECT revision FROM finding_correlation_fences WHERE project_id=$1`, f.audit.ProjectID).Scan(&revision); err != nil {
							t.Fatal(err)
						}
						var report struct {
							GeneratedFrom struct {
								ProjectRevision uint64 `json:"projectFindingRevision"`
							} `json:"generatedFrom"`
							Tasks []json.RawMessage `json:"tasks"`
						}
						if json.Unmarshal(f.machine(t), &report) != nil || len(report.Tasks) != tasks || report.GeneratedFrom.ProjectRevision != revision {
							t.Fatalf("incoherent report: %+v", report.GeneratedFrom)
						}
						var pages, bytes int64
						if err := pool.QueryRow(ctx, `SELECT count(*),coalesce(sum(retained_bytes),0) FROM artifact_bindings WHERE scope_kind='project' AND scope_id=$1 AND namespace=$2 AND name LIKE 'report-%-page-%'`, f.audit.ProjectID, auditdomain.ArtifactNamespace(f.audit.AuditID)).Scan(&pages, &bytes); err != nil {
							t.Fatal(err)
						}
						var payloadBytes, uniquePayloads int64
						if err := pool.QueryRow(ctx, `SELECT count(*),coalesce(sum(size_bytes),0) FROM artifact_blobs WHERE sha256 IN (SELECT v.blob_sha256 FROM artifact_versions v JOIN artifact_binding_revisions r ON r.version_id=v.version_id WHERE r.scope_kind='project' AND r.scope_id=$1 AND r.namespace=$2 AND r.name LIKE 'report-%-page-%')`, f.audit.ProjectID, auditdomain.ArtifactNamespace(f.audit.AuditID)).Scan(&uniquePayloads, &payloadBytes); err != nil {
							t.Fatal(err)
						}
						observations = append(observations, map[string]any{"audit": f.audit.AuditID, "settleSteps": settle + 1, "retainedPages": pages, "retainedLogicalBytes": bytes, "uniquePagePayloads": uniquePayloads, "uniquePagePayloadBytes": payloadBytes, "projectRevision": revision})
						if source != "different-project" && pages < int64(changes+1) {
							t.Fatal("abandoned generations disappeared")
						}
						// Lost publication acknowledgement must be a no-op.
						if changed, err := f.claims.FinalizeReport(ctx, f.claim, f.audit.Revision); err != nil || changed {
							t.Fatalf("publication replay: %v %v", changed, err)
						}
						churnPurge(t, *f)
					}
					encoded, _ := json.Marshal(map[string]any{"tasks": tasks, "source": source, "invalidations": changes, "returnedSourceRows": trace.count() - beforeRows, "observations": observations})
					t.Logf("AUDIT_REPORT_CHURN %s", encoded)
				})
			}
		}
	}
}

func churnPurge(t *testing.T, f reportFixture) {
	t.Helper()
	a := mustReportAudit(t, f.commonTaskFixture)
	if _, _, err := f.owners.RequestDelete(t.Context(), auditstore.DeleteParams{OwnerID: a.OwnerID, AuditID: a.AuditID, ExpectedRevision: a.Revision, IdempotencyKey: "churn-purge", RequestDigest: contentdigest.Bytes([]byte("churn-purge"))}); err != nil {
		t.Fatal(err)
	}
	store := newTestStore(f.pool)
	for range 32 {
		if err := store.PurgeClaimed(t.Context(), f.claim, auditdomain.ArtifactNamespace(a.AuditID)); err != nil {
			t.Fatal(err)
		}
		if _, err := store.Get(t.Context(), a.OwnerID, a.AuditID); errors.Is(err, auditstore.ErrNotFound) {
			break
		}
	}
	var names []string
	rows, err := f.pool.Query(t.Context(), `SELECT name FROM artifact_bindings WHERE scope_kind='project' AND scope_id=$1 AND namespace=$2`, a.ProjectID, auditdomain.ArtifactNamespace(a.AuditID))
	if err != nil {
		t.Fatal(err)
	}
	defer rows.Close()
	for rows.Next() {
		var name string
		if err := rows.Scan(&name); err != nil {
			t.Fatal(err)
		}
		names = append(names, name)
	}
	if rows.Err() != nil || len(names) > 0 {
		t.Fatalf("purge retained report artifacts: %s %v", strings.Join(names, ","), rows.Err())
	}
}
