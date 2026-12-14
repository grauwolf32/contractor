package pgstore

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/auditdomain"
	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/auditcontract"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

type reportFixture struct {
	commonTaskFixture
	claim  auditstore.ControllerClaim
	claims *ClaimStore
}

func newReportFixture(t *testing.T, tasks int) reportFixture {
	t.Helper()
	return newReportFixtureFrom(t, newCommonTaskFixture(t, 8), tasks)
}

func newReportFixtureFrom(t *testing.T, f commonTaskFixture, tasks int) reportFixture {
	t.Helper()
	ctx := t.Context()
	if tasks > 0 {
		// Acceptance itself is bounded to 64. Use distinct Task identities across
		// batches, preserving the production admission path at a realistic size.
		for start := 0; start < tasks; start += 64 {
			f.audit = mustReportAudit(t, f)
			p := f.acceptance(min(64, tasks-start), fmt.Sprintf("report-%s-%d", f.audit.AuditID, start))
			for i := range p.Tasks {
				p.Tasks[i].Document.TaskID = fmt.Sprintf("report-%s-task-%05d", f.audit.AuditID, start+i)
				p.Tasks[i].Source.Key = p.Tasks[i].Document.TaskID
			}
			p.RequestDigest, _ = contentdigest.CanonicalJSON(p.Tasks)
			if _, _, err := f.owners.AcceptTasks(ctx, p); err != nil {
				t.Fatal(err)
			}
		}
	}
	claims := NewClaimStore(f.pool, artifactpgtest.NewStorage())
	held, err := claims.Claim(ctx, auditstore.ClaimParams{HolderID: "report-owner", Lease: time.Minute, Limit: 1})
	if err != nil || len(held) != 1 {
		t.Fatalf("claim: %v %v", held, err)
	}
	f.audit = mustReportAudit(t, f)
	f.audit, err = claims.TransitionClaimed(ctx, auditstore.ClaimedTransitionParams{Claim: held[0], ExpectedRevision: f.audit.Revision, ExpectedState: auditstore.AuditActive, TargetState: auditstore.AuditFinalizing})
	if err != nil {
		t.Fatal(err)
	}
	for {
		n, err := claims.SettleUndispatchedTasks(ctx, held[0], auditstore.MaxReconcileRows)
		if err != nil {
			t.Fatal(err)
		}
		if n == 0 {
			break
		}
	}
	if _, _, err := claims.ReleaseDispatchHold(ctx, held[0]); err != nil {
		t.Fatal(err)
	}
	f.audit = mustReportAudit(t, f)
	return reportFixture{f, held[0], claims}
}
func mustReportAudit(t *testing.T, f commonTaskFixture) auditstore.Audit {
	t.Helper()
	a, err := f.reads.Get(t.Context(), f.audit.OwnerID, f.audit.AuditID)
	if err != nil {
		t.Fatal(err)
	}
	return a
}
func (f reportFixture) progress(t *testing.T) reportProgress {
	t.Helper()
	var raw []byte
	if err := f.pool.QueryRow(t.Context(), `SELECT report_progress FROM audits WHERE audit_id=$1`, f.audit.AuditID).Scan(&raw); err != nil {
		t.Fatal(err)
	}
	var p reportProgress
	if strictjson.Decode(raw, &p) != nil {
		t.Fatalf("invalid progress %s", raw)
	}
	return p
}
func (f reportFixture) prepared(t *testing.T) reportProgress {
	t.Helper()
	for range 20 {
		if changed, done, err := f.claims.finalizeReportStep(t.Context(), f.claim, f.audit.Revision); err != nil || !changed || done {
			t.Fatalf("prepare: %v %v %v", changed, done, err)
		}
		p := f.progress(t)
		if p.Phase == "publish" {
			return p
		}
	}
	t.Fatal("preparation did not finish")
	return reportProgress{}
}
func (f reportFixture) linkCount(t *testing.T) int {
	t.Helper()
	var count int
	if err := f.pool.QueryRow(t.Context(), `SELECT count(*) FROM audit_artifact_links WHERE audit_id=$1 AND logical_key IN ('report/machine','report/summary')`, f.audit.AuditID).Scan(&count); err != nil {
		t.Fatal(err)
	}
	return count
}
func (f reportFixture) machine(t *testing.T) []byte {
	t.Helper()
	link, err := f.reads.GetArtifactLink(t.Context(), f.audit.AuditID, auditstore.ReportMachineLogicalKey)
	if err != nil {
		t.Fatal(err)
	}
	scope, _ := artifacts.AuditScope(f.audit.AuditID)
	reader, _ := f.service.Scoped(scope)
	read, err := reader.ReadExact(t.Context(), link.Artifact)
	if err != nil {
		t.Fatal(err)
	}
	return read.Payload.Data
}

func TestSharedPostgresAuditReportResumesPagesAndLostReply(t *testing.T) {
	f := newReportFixture(t, 801)
	changed, done, err := f.claims.finalizeReportStep(t.Context(), f.claim, f.audit.Revision)
	if err != nil || !changed || done {
		t.Fatalf("first checkpoint: %v %v %v", changed, done, err)
	}
	first := f.progress(t)
	if (first.AfterTask < 1 || first.AfterTask > reportPageEntries) || first.Pages != 1 || f.linkCount(t) != 0 {
		t.Fatalf("unbounded/published preparation: %+v", first)
	}
	// Recreate the store with only the committed PostgreSQL checkpoint.
	fresh := NewClaimStore(f.pool, artifactpgtest.NewStorage())
	if changed, err := fresh.FinalizeReport(t.Context(), f.claim, f.audit.Revision); err != nil || !changed {
		t.Fatalf("resume: %v %v", changed, err)
	}
	budget := f.progress(t)
	if budget.Pages != first.Pages+32 || f.linkCount(t) != 0 {
		t.Fatalf("pass did not stop at its page budget: %+v", budget)
	}
	if _, err := fresh.FinalizeReport(t.Context(), f.claim, f.audit.Revision); err != nil {
		t.Fatal(err)
	}
	before := f.machine(t)
	var report struct {
		Schema string            `json:"schema"`
		Tasks  []json.RawMessage `json:"tasks"`
	}
	if json.Unmarshal(before, &report) != nil || report.Schema != auditstore.ReportSchema || len(report.Tasks) != 801 || f.linkCount(t) != 2 {
		t.Fatalf("incomplete report: %d %s", len(report.Tasks), report.Schema)
	}
	completed := mustReportAudit(t, f.commonTaskFixture)
	if completed.State != auditstore.AuditCompleted {
		t.Fatal(completed.State)
	}
	if changed, err := fresh.FinalizeReport(t.Context(), f.claim, f.audit.Revision); err != nil || changed {
		t.Fatalf("lost response replay: %v %v", changed, err)
	}
	if !bytes.Equal(before, f.machine(t)) || mustReportAudit(t, f.commonTaskFixture).Revision != completed.Revision {
		t.Fatal("replay changed bytes/revision")
	}
	var cleared bool
	if err := f.pool.QueryRow(t.Context(), `SELECT report_progress IS NULL FROM audits WHERE audit_id=$1`, f.audit.AuditID).Scan(&cleared); err != nil || !cleared {
		t.Fatalf("terminal cursor retained: %v", err)
	}
}

func TestSharedPostgresAuditReportPublicationRollbackIsComplete(t *testing.T) {
	f := newReportFixture(t, 1)
	p := f.prepared(t)
	tx, err := f.pool.Begin(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = tx.Rollback(context.Background()) }()
	if _, done, err := NewClaimStore(tx, artifactpgtest.NewStorage()).finalizeReportStep(t.Context(), f.claim, f.audit.Revision); err != nil || !done {
		t.Fatalf("publish: %v %v", done, err)
	}
	if f.linkCount(t) != 0 || mustReportAudit(t, f.commonTaskFixture).State != auditstore.AuditFinalizing {
		t.Fatal("uncommitted publication visible")
	}
	if err := tx.Rollback(t.Context()); err != nil {
		t.Fatal(err)
	}
	if f.progress(t) != p || f.linkCount(t) != 0 {
		t.Fatal("rollback lost checkpoint or leaked link")
	}
	var outputs int
	if err := f.pool.QueryRow(t.Context(), `SELECT count(*) FROM artifact_bindings WHERE scope_kind='audit' AND scope_id=$1 AND namespace=$2 AND name LIKE '%-report.%'`, f.audit.AuditID, auditdomain.ArtifactNamespace(f.audit.AuditID)).Scan(&outputs); err != nil || outputs != 0 {
		t.Fatalf("rollback leaked output binding: %d %v", outputs, err)
	}
	if _, err := f.claims.FinalizeReport(t.Context(), f.claim, f.audit.Revision); err != nil {
		t.Fatal(err)
	}
	if f.linkCount(t) != 2 {
		t.Fatal("retry did not publish pair")
	}
}

func TestSharedPostgresAuditReportInvalidCheckpointFailsWithoutPair(t *testing.T) {
	f := newReportFixture(t, 1)
	p := reportProgress{AuditRevision: f.audit.Revision, ProjectRevision: 1, Phase: "tasks", Pages: reportPages, Bytes: reportMachineBytes}
	raw, _ := json.Marshal(p)
	if _, err := f.pool.Exec(t.Context(), `UPDATE audits SET report_progress=$2 WHERE audit_id=$1`, f.audit.AuditID, raw); err != nil {
		t.Fatal(err)
	}
	if _, err := f.claims.FinalizeReport(t.Context(), f.claim, f.audit.Revision); err != nil {
		t.Fatal(err)
	}
	audit := mustReportAudit(t, f.commonTaskFixture)
	if audit.State != auditstore.AuditFailed || audit.StopReason == nil || audit.StopReason.Code != "report-invalid" || f.linkCount(t) != 0 {
		t.Fatalf("permanent report failure: %+v", audit)
	}
}

func TestSharedPostgresAuditReportCancelDeleteDiscardProgress(t *testing.T) {
	for _, deletion := range []bool{false, true} {
		t.Run(fmt.Sprintf("delete=%v", deletion), func(t *testing.T) {
			f := newReportFixture(t, 1)
			f.prepared(t)
			var err error
			if deletion {
				_, _, err = f.owners.RequestDelete(t.Context(), auditstore.DeleteParams{OwnerID: f.audit.OwnerID, AuditID: f.audit.AuditID, ExpectedRevision: f.audit.Revision, IdempotencyKey: "delete", RequestDigest: contentdigest.Bytes([]byte("delete"))})
			} else {
				_, _, err = f.owners.Transition(t.Context(), auditstore.TransitionParams{OwnerID: f.audit.OwnerID, AuditID: f.audit.AuditID, ExpectedRevision: f.audit.Revision, ExpectedState: auditstore.AuditFinalizing, TargetState: auditstore.AuditCancelling, IdempotencyKey: "cancel", RequestDigest: contentdigest.Bytes([]byte("cancel"))})
			}
			if err != nil {
				t.Fatal(err)
			}
			if _, err = f.claims.FinalizeReport(t.Context(), f.claim, f.audit.Revision); !errors.Is(err, auditstore.ErrPrecondition) {
				t.Fatalf("late publication: %v", err)
			}
			var cleared bool
			if err = f.pool.QueryRow(t.Context(), `SELECT report_progress IS NULL FROM audits WHERE audit_id=$1`, f.audit.AuditID).Scan(&cleared); err != nil || !cleared || f.linkCount(t) != 0 {
				t.Fatal("cancel/delete retained cursor or report")
			}
		})
	}
}

func TestSharedPostgresAuditReportClaimHandoverAndRevisionRebuild(t *testing.T) {
	f := newReportFixture(t, 1)
	before := f.prepared(t)
	if err := f.claims.ReleaseClaim(t.Context(), f.claim); err != nil {
		t.Fatal(err)
	}
	held, err := f.claims.Claim(t.Context(), auditstore.ClaimParams{HolderID: "replacement", Lease: time.Minute, Limit: 1})
	if err != nil || len(held) != 1 {
		t.Fatalf("takeover: %v %v", held, err)
	}
	if _, err = f.claims.FinalizeReport(t.Context(), f.claim, f.audit.Revision); !errors.Is(err, auditstore.ErrClaimLost) {
		t.Fatalf("stale writer: %v", err)
	}
	f.claim = held[0]
	if _, err = f.pool.Exec(t.Context(), `SELECT contractor_advance_finding_correlation(ARRAY[$1::text])`, f.audit.ProjectID); err != nil {
		t.Fatal(err)
	}
	if _, done, err := f.claims.finalizeReportStep(t.Context(), f.claim, f.audit.Revision); err != nil || done {
		t.Fatalf("rebuild: %v %v", done, err)
	}
	after := f.progress(t)
	if after.ProjectRevision <= before.ProjectRevision || after.Pages != 1 || f.linkCount(t) != 0 {
		t.Fatalf("mixed build: before=%+v after=%+v", before, after)
	}
	if _, err = f.claims.FinalizeReport(t.Context(), f.claim, f.audit.Revision); err != nil {
		t.Fatal(err)
	}
}

func TestSharedPostgresAuditReportUsesFirstReceiptProjection(t *testing.T) {
	f := newCollectingAuditFixture(t, "report-finding", 1<<20)
	proposal := testExact("audit-findings", "proposal-never-read", "proposal-r1")
	proposal.MediaType, proposal.SizeBytes = "application/json", 128
	findingID := insertAuditChildFinding(t, f, "report-receipt", proposal)
	gap := "missing-output"
	if _, _, err := f.store.Collect(f.ctx, auditstore.CollectParams{Claim: f.claim, ExecutionID: f.execution.ExecutionID, ReceiptID: "report-collection", Disposition: auditstore.CollectionMissingOutput, RequestDigest: contentdigest.Bytes([]byte("report-collect")), Retained: []auditstore.ArtifactLink{}, Tasks: []auditstore.TaskCollection{{ExecutionItemID: f.memberID, TaskID: f.itemID, GapCode: &gap}}}); err != nil {
		t.Fatal(err)
	}
	a, err := f.store.Get(f.ctx, f.audit.OwnerID, f.audit.AuditID)
	if err != nil {
		t.Fatal(err)
	}
	a, err = f.store.TransitionClaimed(f.ctx, auditstore.ClaimedTransitionParams{Claim: f.claim, ExpectedRevision: a.Revision, ExpectedState: a.State, TargetState: auditstore.AuditFinalizing})
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err = f.store.ReleaseDispatchHold(f.ctx, f.claim); err != nil {
		t.Fatal(err)
	}
	a, err = f.store.Get(f.ctx, a.OwnerID, a.AuditID)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = f.store.FinalizeReport(f.ctx, f.claim, a.Revision); err != nil {
		t.Fatal(err)
	}
	link, err := f.store.GetArtifactLink(f.ctx, a.AuditID, auditstore.ReportMachineLogicalKey)
	if err != nil {
		t.Fatal(err)
	}
	service := artifacts.NewService(artifactpgtest.NewStorage().Repository(f.pool))
	scope, _ := artifacts.AuditScope(a.AuditID)
	reader, _ := service.Scoped(scope)
	read, err := reader.ReadExact(f.ctx, link.Artifact)
	if err != nil {
		t.Fatal(err)
	}
	// Compare an actual finalized export including its finding and execution.
	if _, _, err := auditstore.CompareReports(f.ctx, read.Payload.Data, read.Payload.Data); err != nil {
		t.Fatalf("finalized report cannot be compared: %v", err)
	}
	var report struct {
		Findings   map[string][]auditstore.ProjectFinding `json:"findings"`
		Executions []json.RawMessage                      `json:"executions"`
	}
	if json.Unmarshal(read.Payload.Data, &report) != nil {
		t.Fatal("invalid report")
	}
	entries := []auditstore.ProjectFinding{}
	for _, part := range report.Findings {
		entries = append(entries, part...)
	}
	if len(entries) != 1 || entries[0].FindingID != findingID || entries[0].Claim == nil || entries[0].Claim.Preconditions == nil || entries[0].Claim.Title != "Test finding." || len(report.Executions) != 1 {
		t.Fatalf("lost receipt projection/provenance: %+v", report)
	}
	summaryLink, err := f.store.GetArtifactLink(f.ctx, a.AuditID, auditstore.ReportSummaryLogicalKey)
	if err != nil {
		t.Fatal(err)
	}
	summary, err := reader.ReadExact(f.ctx, summaryLink.Artifact)
	if err != nil {
		t.Fatal(err)
	}
	for _, text := range []string{"## Analytics", "Test finding.", "```python", "def retained_evidence():"} {
		if !strings.Contains(string(summary.Payload.Data), text) {
			t.Errorf("published Markdown is missing %q:\n%s", text, summary.Payload.Data)
		}
	}
}

func TestPostgresAuditReportSummaryReadsAuditScopedHypothesisEvidence(t *testing.T) {
	f := newCommonTaskFixture(t, 1)
	scope, _ := artifacts.AuditScope(f.audit.AuditID)
	sourceData := []byte("def audit_scoped_evidence():\n    return owner == actor\n")
	source, err := f.service.CreateFrozen(t.Context(), scope, contracts.ArtifactRef{Namespace: auditdomain.ArtifactNamespace(f.audit.AuditID), Name: "report-hypothesis-source.py"}, artifacts.Payload{MediaType: "text/x-python", Data: sourceData})
	if err != nil {
		t.Fatal(err)
	}
	sourceExact := contracts.ExactContent(source.Ref, source.MediaType, sourceData)
	task, _ := reportTestTask(newFakeReportArtifactReader(), 1, "supported", "The exact scoped source supports the assertion.")
	task.Task.AuditID = f.audit.AuditID
	task.Hypothesis.Origin.AuditID = f.audit.AuditID
	evidence := auditcontract.Material{ScopeKind: "audit", ScopeID: f.audit.AuditID, Ref: sourceExact.Ref, Digest: sourceExact.Digest, MediaType: sourceExact.MediaType, SizeBytes: sourceExact.SizeBytes}
	verdict := "supported"
	document := auditcontract.ResultDocument{Schema: "contractor.audit.result.v1", Items: []auditcontract.ResultItem{{
		Conclusion: auditcontract.Conclusion{ItemKey: "item-1", Verdict: &verdict, Rationale: "The exact scoped source supports the assertion.", TestedConditions: []string{"owner matches actor"}, Limitations: []string{}, Evidence: []auditcontract.Material{evidence}},
		Author:     "model", Origin: auditcontract.ResultOrigin{AuditID: f.audit.AuditID, RunID: "run-report", TaskID: task.Task.TaskID, Hypothesis: task.Task.Hypothesis},
	}}}
	resultData, _ := json.Marshal(document)
	result, err := f.service.CreateFrozen(t.Context(), scope, contracts.ArtifactRef{Namespace: auditdomain.ArtifactNamespace(f.audit.AuditID), Name: "report-hypothesis-result.json"}, artifacts.Payload{MediaType: "application/json", Data: resultData})
	if err != nil {
		t.Fatal(err)
	}
	resultExact := contracts.ExactContent(result.Ref, result.MediaType, resultData)
	task.Result = &auditcontract.Material{ScopeKind: "audit", ScopeID: f.audit.AuditID, Ref: resultExact.Ref, Digest: resultExact.Digest, MediaType: resultExact.MediaType, SizeBytes: resultExact.SizeBytes}
	task.Gap = reportStringPointer("execution-failed")
	summary, err := renderReportSummary(t.Context(), f.audit, reportProgress{AuditRevision: 1, ProjectRevision: 1}, []json.RawMessage{reportRaw(t, task)}, map[string][]json.RawMessage{}, reportAnalytics{Tasks: 1, Attempts: 1, Hypotheses: 1, Gaps: 1, States: map[string]int{}, AnalystSeverity: map[string]int{}, SuggestedSeverity: map[string]int{}}, reportServiceReader{service: f.service, projectID: f.audit.ProjectID, auditID: f.audit.AuditID})
	if err != nil {
		t.Fatal(err)
	}
	for _, text := range []string{"- Verdict: `supported`", "- Technical gap:\n\n> execution-failed", "owner matches actor", "```python", "def audit_scoped_evidence():"} {
		if !strings.Contains(string(summary), text) {
			t.Errorf("Audit-scoped Markdown is missing %q:\n%s", text, summary)
		}
	}
}

func TestSharedPostgresAuditReportAuditRevisionInvalidatesPreparedBuild(t *testing.T) {
	f := newReportFixture(t, 1)
	before := f.prepared(t)
	// The real Run deletion projection port advances only the Audit fence.
	if err := NewRunDeletion(f.pool, artifactpgtest.NewStorage()).InvalidateDeletedRunProjections(t.Context(), []string{f.audit.AuditID}); err != nil {
		t.Fatal(err)
	}
	if _, err := f.claims.FinalizeReport(t.Context(), f.claim, f.audit.Revision); !errors.Is(err, auditstore.ErrPrecondition) {
		t.Fatalf("stale Audit revision: %v", err)
	}
	f.audit = mustReportAudit(t, f.commonTaskFixture)
	if _, done, err := f.claims.finalizeReportStep(t.Context(), f.claim, f.audit.Revision); err != nil || done {
		t.Fatalf("new build: %v %v", done, err)
	}
	after := f.progress(t)
	if after.AuditRevision != before.AuditRevision+1 || after.ProjectRevision != before.ProjectRevision || after.Pages != 1 {
		t.Fatalf("wrong rebuild: %+v", after)
	}
	if _, err := f.claims.FinalizeReport(t.Context(), f.claim, f.audit.Revision); err != nil {
		t.Fatal(err)
	}
}

func TestSharedPostgresAuditReportPurgeRemovesCompletedAndAbandonedArtifacts(t *testing.T) {
	for _, published := range []bool{false, true} {
		t.Run(fmt.Sprintf("published=%v", published), func(t *testing.T) {
			f := newReportFixture(t, 1)
			f.prepared(t)
			if published {
				if _, err := f.claims.FinalizeReport(t.Context(), f.claim, f.audit.Revision); err != nil {
					t.Fatal(err)
				}
			}
			a := mustReportAudit(t, f.commonTaskFixture)
			deleted, _, err := f.owners.RequestDelete(t.Context(), auditstore.DeleteParams{OwnerID: a.OwnerID, AuditID: a.AuditID, ExpectedRevision: a.Revision, IdempotencyKey: "purge-report", RequestDigest: contentdigest.Bytes([]byte("purge-report"))})
			if err != nil {
				t.Fatal(err)
			}
			if deleted.State == auditstore.AuditCancelling {
				if _, err := f.claims.TransitionClaimed(t.Context(), auditstore.ClaimedTransitionParams{Claim: f.claim, ExpectedRevision: deleted.Revision, ExpectedState: deleted.State, TargetState: auditstore.AuditDeleting}); err != nil {
					t.Fatal(err)
				}
			}
			store := newTestStore(f.pool)
			for range 20 {
				if err := store.PurgeClaimed(t.Context(), f.claim); err != nil {
					t.Fatal(err)
				}
				_, err = store.Get(t.Context(), a.OwnerID, a.AuditID)
				if errors.Is(err, auditstore.ErrNotFound) {
					break
				}
				if err != nil {
					t.Fatal(err)
				}
			}
			if _, err = store.Get(t.Context(), a.OwnerID, a.AuditID); !errors.Is(err, auditstore.ErrNotFound) {
				t.Fatalf("Audit survived purge: %v", err)
			}
			var remaining int
			if err := f.pool.QueryRow(t.Context(), `SELECT count(*) FROM artifact_bindings WHERE (scope_kind='project' AND scope_id=$1 AND namespace=$2) OR (scope_kind='audit' AND scope_id=$3)`, a.ProjectID, auditdomain.ArtifactNamespace(a.AuditID), a.AuditID).Scan(&remaining); err != nil || remaining != 0 {
				t.Fatalf("owned bytes survived purge: %d %v", remaining, err)
			}
			if err := f.pool.QueryRow(t.Context(), `SELECT count(*) FROM audit_report_pages WHERE audit_id=$1`, a.AuditID).Scan(&remaining); err != nil || remaining != 0 {
				t.Fatalf("private pages survived purge: %d %v", remaining, err)
			}
			if _, err := f.claims.FinalizeReport(t.Context(), f.claim, a.Revision); !errors.Is(err, auditstore.ErrClaimLost) {
				t.Fatalf("purged Audit resurrected: %v", err)
			}
		})
	}
}
