package auditservice

import (
	"context"
	"errors"
	"fmt"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/auditdomain"
	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/findingintake"
)

func TestFindingDuplicateReviewAndAtomicConfirmationPostgres(t *testing.T) {
	url := os.Getenv("CONTRACTOR_TEST_DATABASE_URL")
	if url == "" {
		t.Skip("CONTRACTOR_TEST_DATABASE_URL is not set")
	}
	ctx, cancel := context.WithTimeout(t.Context(), 90*time.Second)
	defer cancel()
	pool := isolatedAuditServicePool(t, ctx, url)
	const owner, project, audit = "duplicate-owner", "duplicate-project", "duplicate-audit"
	createCorrelationAudit(t, ctx, pool, owner, project, audit)
	intake, err := findingintake.New(pool, artifactpgtest.NewStorage())
	if err != nil {
		t.Fatal(err)
	}
	service := &Service{pool: pool, findings: intake, storage: artifactpgtest.NewStorage(), now: time.Now}
	selection := []DuplicateFindingSelection{}
	for i := range 64 {
		suffix := fmt.Sprintf("duplicate-%02d", i)
		doc := auditFindingDocument(suffix)
		doc.Title = "Open redirect through destination parameter"
		doc.Subject = nil
		if i == 0 {
			doc.Description = strings.Repeat(" ", 1100) + "A retained observation beyond the preview window."
		}
		doc.Locations = []auditdomain.FindingLocation{{URL: fmt.Sprintf("https://app.test/return?to=https://probe-%d.test", i), Method: "GET"}}
		id := seedAuditFindingDocument(t, ctx, pool, project, owner, audit, suffix, doc)
		selection = append(selection, DuplicateFindingSelection{FindingID: id, Revision: 1})
	}
	if _, err := service.ReviewFindingDuplicates(ctx, owner, project, append(selection, selection[0])); !errors.Is(err, auditstore.ErrInvalid) {
		t.Fatalf("oversized selection: %v", err)
	}
	if _, err := service.ReviewFindingDuplicates(ctx, owner, project, []DuplicateFindingSelection{selection[0], selection[0]}); !errors.Is(err, auditstore.ErrInvalid) {
		t.Fatalf("duplicate selection: %v", err)
	}
	review, err := service.ReviewFindingDuplicates(ctx, owner, project, selection)
	if err != nil || len(review.Groups) != 1 || len(review.Groups[0].Members) != 64 {
		t.Fatalf("review: %+v %v", review, err)
	}
	if _, err := service.ReviewFindingDuplicates(ctx, "foreign", project, selection); !errors.Is(err, auditstore.ErrNotFound) {
		t.Fatalf("foreign owner: %v", err)
	}
	stale := append([]DuplicateFindingSelection{}, selection...)
	stale[63].Revision = 2
	if _, err := service.ReviewFindingDuplicates(ctx, owner, project, stale); !errors.Is(err, auditstore.ErrConflict) {
		t.Fatalf("stale selection: %v", err)
	}
	params := ConfirmFindingDuplicatesParams{OwnerID: owner, ProjectID: project, Target: selection[0], Members: stale[1:], Rationale: "Same redirect destination validation gap.", IdempotencyKey: "atomic-duplicate-group"}
	if _, err := service.ConfirmFindingDuplicates(ctx, params); !errors.Is(err, auditstore.ErrPrecondition) {
		t.Fatalf("stale last member: %v", err)
	}
	first, err := service.reads().GetProjectFinding(ctx, owner, project, selection[1].FindingID)
	if err != nil || first.Revision != 1 || first.DuplicateTargetID != nil {
		t.Fatalf("partial group committed: %+v %v", first, err)
	}
	params.Members = append([]DuplicateFindingSelection{}, selection[1:]...)
	params.Members[len(params.Members)-1].FindingID = "finding-foreign"
	if _, err := service.ConfirmFindingDuplicates(ctx, params); !errors.Is(err, auditstore.ErrNotFound) {
		t.Fatalf("foreign last member: %v", err)
	}
	untouched, err := service.reads().GetProjectFinding(ctx, owner, project, selection[1].FindingID)
	if err != nil || untouched.Revision != 1 {
		t.Fatalf("foreign selection partially committed: %+v %v", untouched, err)
	}
	params.Members = selection[1:]
	saved, err := service.ConfirmFindingDuplicates(ctx, params)
	if err != nil || len(saved.Members) != 63 || saved.Replayed {
		t.Fatalf("confirm: %+v %v", saved, err)
	}
	replay, err := service.ConfirmFindingDuplicates(ctx, params)
	if err != nil || !replay.Replayed || len(replay.Members) != 63 {
		t.Fatalf("replay: %+v %v", replay, err)
	}
	cyclic := ConfirmFindingDuplicatesParams{OwnerID: owner, ProjectID: project, Target: DuplicateFindingSelection{FindingID: selection[2].FindingID, Revision: 2}, Members: []DuplicateFindingSelection{selection[0]}, Rationale: "Would create a cycle", IdempotencyKey: "cyclic-group"}
	if _, err := service.ConfirmFindingDuplicates(ctx, cyclic); !errors.Is(err, auditstore.ErrInvalid) {
		t.Fatalf("duplicate target/cycle: %v", err)
	}
	edit := ProjectFindingEditParams{ProjectFindingEdit: auditstore.ProjectFindingEdit{OwnerID: owner, ProjectID: project, FindingID: selection[1].FindingID, ExpectedRevision: 2, Verdict: auditstore.VerdictReopen, Rationale: "Review the duplicate decision again."}, IdempotencyKey: "reopen-duplicate"}
	edit.RequestDigest, err = ProjectFindingEditRequestDigest(edit)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := service.EditProjectFinding(ctx, edit); err != nil {
		t.Fatal(err)
	}
	old, err := service.ConfirmFindingDuplicates(ctx, params)
	if err != nil || !old.Replayed || old.Members[0].Revision != 2 {
		t.Fatalf("replay after reopen: %+v %v", old, err)
	}
	params.Rationale = "Changed decision"
	if _, err := service.ConfirmFindingDuplicates(ctx, params); !errors.Is(err, contracts.ErrIdempotencyConflict) {
		t.Fatalf("changed replay: %v", err)
	}
	for i, member := range selection[1:] {
		finding, err := service.GetProjectFinding(ctx, owner, project, member.FindingID)
		if i == 0 {
			if err != nil || finding.Revision != 3 || finding.DuplicateTargetID != nil {
				t.Fatalf("reopen: %+v %v", finding, err)
			}
			continue
		}
		if err != nil || finding.Revision != 2 || finding.DuplicateTargetID == nil || *finding.DuplicateTargetID != selection[0].FindingID || finding.Claim.Subject != nil {
			t.Fatalf("retained finding: %+v %v", finding, err)
		}
	}
	// New observations and original proposal artifacts are not changed by review.
	var sources int
	if err := pool.QueryRow(ctx, `SELECT count(*) FROM project_finding_sources WHERE project_id=$1`, project).Scan(&sources); err != nil || sources != 64 {
		t.Fatalf("source count %d: %v", sources, err)
	}
}
