//go:build integration

package findingintake

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	artifactpg "github.com/grauwolf32/contractor/internal/artifacts/postgres"
	"strings"
	"testing"

	pb "github.com/grauwolf32/contractor/api/v1alpha1/runtimepb"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/auditstore/ownerstore"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/controlplane"
	"github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/grauwolf32/contractor/internal/projectstore"
	"github.com/grauwolf32/contractor/internal/runtimewire"
	"github.com/jackc/pgx/v5"
)

func TestReviewSummaryAllocationVisibility(t *testing.T) {
	ctx := t.Context()
	pool := isolatedFindingPool(t, ctx)
	storage := artifactpgtest.NewStorage()
	publisher, err := NewCollectionPublisher(pool, projectCollectionReads{}, storage)
	if err != nil {
		t.Fatal(err)
	}
	intake, err := New(pool, storage)
	if err != nil {
		t.Fatal(err)
	}
	const owner = "summary-owner"
	var first string
	for _, fixture := range []struct {
		owner, id string
		count     int
	}{
		{owner, "selected", 101}, {owner, "sibling", 1}, {"somebody", "foreign", 2},
	} {
		createInboxProject(t, ctx, pool, fixture.owner, fixture.id)
		createInboxAudit(t, ctx, pool, fixture.owner, fixture.id, "audit-"+fixture.id)
		if _, err := pool.Exec(ctx, `UPDATE audits SET hypothesis_count=7,hypothesis_revision_count=9 WHERE audit_id=$1`, "audit-"+fixture.id); err != nil {
			t.Fatal(err)
		}
		writer := quotaSubmissionGrant(t, ctx, pool, fixture.owner, fixture.id, "producer-"+fixture.id)
		evidence := fixtureEvidence(t, ctx, pool, writer)
		for i := range fixture.count {
			sub := testSubmission("invocation-"+fixture.id, fmt.Sprintf("case-%d", i), evidence)
			if i == 0 {
				sub.Proposal.SeveritySuggestion = "informational"
			}
			receipt, _, err := intake.Submit(ctx, writer, sub)
			if err != nil || receipt.FindingID == nil {
				t.Fatalf("fixture %s #%d: %v", fixture.id, i, err)
			}
			if fixture.id == "selected" && i == 0 {
				first = *receipt.FindingID
			}
		}
	}
	createInboxAudit(t, ctx, pool, owner, "selected", "eval-audit")
	if _, err := pool.Exec(ctx, `UPDATE audits SET hypothesis_count=20,hypothesis_revision_count=20,input_selection='{"labels":{"purpose":"eval"}}' WHERE audit_id='eval-audit'`); err != nil {
		t.Fatal(err)
	}
	reader := func(project string) controlplane.AllocationGrant {
		g := quotaSubmissionGrant(t, ctx, pool, owner, project, "consumer-"+project+"chat")
		g.ReadPolicy = controlplane.ReadCurrentRun
		g.ReviewSummaryTools = []string{contracts.HypothesesSummaryTool, contracts.FindingsSummaryTool, contracts.FactsSummaryTool}
		return g
	}
	project, global := reader("selected"), reader("")
	check := func(g controlplane.AllocationGrant) ReviewSummary {
		t.Helper()
		s, err := publisher.ReadReviewSummary(ctx, g)
		if err != nil || s.AsOf.IsZero() {
			t.Fatalf("read: %+v %v", s, err)
		}
		var response pb.ReviewSummaryResponse
		if err := runtimewire.EncodeDomain(s, &response, 4096, 5120); err != nil {
			t.Fatal(err)
		}
		raw, _ := json.Marshal(s)
		if strings.Contains(string(raw), "Candidate") || strings.Contains(string(raw), owner) || strings.Contains(string(raw), first) {
			t.Fatal("individual data leaked")
		}
		return s
	}
	createInboxProject(t, ctx, pool, owner, "empty")
	empty := check(reader("empty"))
	if *empty.Hypotheses != (hypothesisCounts{}) || *empty.Findings != (reviewCounts{}) ||
		*empty.Facts != (reviewCounts{}) || *empty.Severity != (severityCounts{}) {
		t.Fatal("empty Project did not return zero counts")
	}
	s := check(project)
	if s.Scope != "project" || *s.Hypotheses != (hypothesisCounts{Total: 7, Revisions: 9, ChecksWithHypotheses: 1}) ||
		*s.Findings != (reviewCounts{Total: 101, NeedsReview: 100, UnassessedInfo: 1}) || *s.Facts != (reviewCounts{Total: 1, UnassessedInfo: 1}) ||
		*s.Severity != (severityCounts{Unknown: 100, Informational: 1}) {
		t.Fatalf("project: %+v %+v %+v %+v", s.Hypotheses, s.Findings, s.Facts, s.Severity)
	}
	s = check(global)
	if s.Scope != "allProjects" || s.Hypotheses.Total != 14 || s.Facts.Total != 2 || s.Findings.Total != 102 {
		t.Fatalf("global: %+v %+v %+v", s.Hypotheses, s.Facts, s.Findings)
	}
	severity := auditstore.SeverityHigh
	if err := postgres.InTx(ctx, pool, pgx.TxOptions{}, func(tx pgx.Tx) error {
		_, err := ownerstore.NewTx(tx, storage).AssessProjectFinding(ctx, auditstore.ProjectFindingEdit{OwnerID: owner, ProjectID: "selected", FindingID: first, ExpectedRevision: 1, Verdict: auditstore.VerdictTruePositive, Severity: &severity, Rationale: "Test assessment"})
		return err
	}); err != nil {
		t.Fatal(err)
	}
	s = check(project)
	if s.Findings.Confirmed != 1 || s.Findings.AnalystRated != 1 || s.Severity.High != 1 || s.Facts.Total != 0 || s.Findings.Total != 101 {
		t.Fatal("analyst severity was not applied")
	}
	limited := global
	limited.ReviewSummaryTools = []string{contracts.FactsSummaryTool}
	s = check(limited)
	if s.Facts.Total != 1 || s.Hypotheses != nil || s.Severity != nil || s.Findings != nil {
		t.Fatal("unexpected sections")
	}
	for _, alter := range []func(*controlplane.AllocationGrant){
		func(g *controlplane.AllocationGrant) { g.Lost = true },
		func(g *controlplane.AllocationGrant) { g.WriteFenced = true },
		func(g *controlplane.AllocationGrant) { g.RuntimeInstanceID = "wrong" },
		func(g *controlplane.AllocationGrant) { g.RunID = global.RunID },
		func(g *controlplane.AllocationGrant) {
			g.ReviewSummaryTools = nil
			g.FindingTools = []string{"list_project_findings"}
		},
	} {
		g := project
		alter(&g)
		if _, err := publisher.ReadReviewSummary(ctx, g); !errors.Is(err, ErrAccessDenied) {
			t.Fatalf("mismatched allocation: %v", err)
		}
	}
	project.AssistantTools = []string{contracts.AssistantRuns}
	calls := 0
	read := func(ctx context.Context, s AssistantScope, db postgres.DBTX, _ *artifactpg.Storage) error {
		calls++
		if s.Owner != owner || s.Project == nil || *s.Project != "selected" || s.AsOf.IsZero() {
			t.Fatal("unbound project")
		}
		var mode string
		if err := db.QueryRow(ctx, "SHOW transaction_read_only").Scan(&mode); err != nil || mode != "on" {
			t.Fatal("writable read")
		}
		return nil
	}
	if err := publisher.WithAssistantScope(ctx, project, contracts.AssistantRuns, read); err != nil {
		t.Fatal(err)
	}
	stale := project
	stale.RuntimeInstanceID = "wrong"
	for _, g := range []controlplane.AllocationGrant{stale, global} {
		if err := publisher.WithAssistantScope(ctx, g, contracts.AssistantRuns, read); !errors.Is(err, ErrAccessDenied) {
			t.Fatal("invalid grant accepted")
		}
	}
	if err := publisher.WithAssistantScope(ctx, project, contracts.AssistantProjects, read); !errors.Is(err, ErrAccessDenied) {
		t.Fatal("unselected tool")
	}
	projects := projectstore.NewPostgresStore(pool)
	current, err := projects.Get(ctx, owner, "selected")
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := projects.BeginDeletion(ctx, projectstore.BeginDeletionParams{
		ProjectID: current.ProjectID, OwnerID: owner, ExpectedRevision: current.Revision,
	}); err != nil {
		t.Fatal(err)
	}
	if err := publisher.WithAssistantScope(ctx, project, contracts.AssistantRuns, read); !errors.Is(err, ErrAccessDenied) || calls != 1 {
		t.Fatal("deleting scope widened")
	}
	if _, err := publisher.ReadReviewSummary(ctx, project); !errors.Is(err, ErrAccessDenied) {
		t.Fatalf("inactive project must never widen to all projects: %v", err)
	}
	s = check(global)
	if s.Facts.Total != 1 || s.Findings.Total != 1 || s.Hypotheses.Total != 7 {
		t.Fatal("deleting project counted as active")
	}
}

func TestAssistantRecordPages(t *testing.T) {
	ctx := t.Context()
	pool := isolatedFindingPool(t, ctx)
	intake, err := New(pool, artifactpgtest.NewStorage())
	if err != nil {
		t.Fatal(err)
	}
	for _, fixture := range []struct {
		owner, project string
		count          int
	}{{"owner", "one", 129}, {"owner", "two", 1}, {"other", "outside", 1}} {
		owner, id := fixture.owner, fixture.project
		createInboxProject(t, ctx, pool, owner, id)
		createInboxAudit(t, ctx, pool, owner, id, "audit-"+id)
		writer := quotaSubmissionGrant(t, ctx, pool, owner, id, "writer-"+id)
		evidence := fixtureEvidence(t, ctx, pool, writer)
		for i := range fixture.count {
			sub := testSubmission("fixture-"+id, fmt.Sprintf("case-%d", i), evidence)
			if i == 0 {
				sub.Proposal.SeveritySuggestion = "informational"
			}
			if _, _, err := intake.Submit(ctx, writer, sub); err != nil {
				t.Fatal(err)
			}
		}
		if _, err := pool.Exec(ctx, `INSERT INTO audit_hypotheses(hypothesis_id,audit_id,source_key,fixed,ordinal,current_bytes,current_revision)
   VALUES($1,$2,'test',true,1,100,1)`, "h-"+id, "audit-"+id); err != nil {
			t.Fatal(err)
		}
		if _, err := pool.Exec(ctx, `INSERT INTO audit_hypothesis_revisions(hypothesis_id,audit_id,revision,document)
   VALUES($1,$2,1,json_build_object('id',$1::text,'revision',1,'statement','Quarterly statement','grounds','hidden','origin',json_build_object('audit_id',$2::text)))`, "h-"+id, "audit-"+id); err != nil {
			t.Fatal(err)
		}
		if _, err := pool.Exec(ctx, `UPDATE audits SET hypothesis_count=1,hypothesis_revision_count=1 WHERE audit_id=$1`, "audit-"+id); err != nil {
			t.Fatal(err)
		}
	}
	scope := AssistantScope{Owner: "owner"}
	for _, local := range []bool{false, true} {
		project := "one"
		n := 2
		if local {
			scope.Project = &project
			n = 1
		}
		for _, tool := range []string{contracts.AssistantFacts, contracts.AssistantFindings, contracts.AssistantHypotheses, contracts.AssistantBreakdown} {
			p, err := scope.ReviewPage(ctx, pool, tool, 1, "")
			if err != nil {
				t.Fatal(err)
			}
			b, _ := json.Marshal(p)
			if strings.Contains(string(b), "outside") || strings.Contains(string(b), "hidden") {
				t.Fatal("foreign or private data")
			}
			if tool == contracts.AssistantFindings {
				if len(p.Rows) != 128 || !p.More {
					t.Fatal("missing lookahead")
				}
				tail, err := scope.ReviewPage(ctx, pool, tool, 2, p.Revision)
				if err != nil || len(tail.Rows) != n || tail.More {
					t.Fatalf("invalid tail %v %v", tail, err)
				}
				if _, err := scope.ReviewPage(ctx, pool, tool, 2, "bad"); !errors.Is(err, ErrAccessDenied) {
					t.Fatal("stale continuation accepted")
				}
			} else if len(p.Rows) != n || p.More {
				t.Fatalf("invalid page %v", p)
			}
			if tool == contracts.AssistantBreakdown && strings.Join(p.Rows[0][2:], ",") != "1,129,1,0" {
				t.Fatal(p.Rows[0])
			}
			if tool == contracts.AssistantHypotheses && p.Rows[0][3] != "Quarterly statement" {
				t.Fatal(p.Rows[0])
			}
		}
	}
}
