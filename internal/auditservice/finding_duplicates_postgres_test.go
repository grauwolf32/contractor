package auditservice

import (
	"context"
	"encoding/json"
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
	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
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

func TestFindingDuplicateConfirmationBindsProjectRequestPostgres(t *testing.T) {
	url := os.Getenv("CONTRACTOR_TEST_DATABASE_URL")
	if url == "" {
		t.Skip("CONTRACTOR_TEST_DATABASE_URL is not set")
	}
	ctx, cancel := context.WithTimeout(t.Context(), 90*time.Second)
	defer cancel()
	pool := isolatedAuditServicePool(t, ctx, url)
	const owner, project, audit = "duplicate-key-owner", "duplicate-key-project", "duplicate-key-audit"
	createCorrelationAudit(t, ctx, pool, owner, project, audit)
	service := &Service{pool: pool, storage: artifactpgtest.NewStorage(), now: time.Now}
	selection := make([]DuplicateFindingSelection, 4)
	for i := range selection {
		suffix := fmt.Sprintf("duplicate-key-%d", i)
		id := seedAuditFindingDocument(t, ctx, pool, project, owner, audit, suffix, auditFindingDocument(suffix))
		selection[i] = DuplicateFindingSelection{FindingID: id, Revision: 1}
	}
	request := ConfirmFindingDuplicatesParams{OwnerID: owner, ProjectID: project,
		Target: selection[0], Members: []DuplicateFindingSelection{selection[1]},
		Rationale: "Same underlying rule.", IdempotencyKey: "one-project-request"}
	if _, err := service.ConfirmFindingDuplicates(ctx, request); err != nil {
		t.Fatal(err)
	}
	for _, change := range []struct {
		name  string
		apply func(*ConfirmFindingDuplicatesParams)
	}{
		{"target", func(p *ConfirmFindingDuplicatesParams) { p.Target = selection[2] }},
		{"members", func(p *ConfirmFindingDuplicatesParams) { p.Members = []DuplicateFindingSelection{selection[3]} }},
		{"rationale", func(p *ConfirmFindingDuplicatesParams) { p.Rationale = "Changed rule." }},
		{"entire group", func(p *ConfirmFindingDuplicatesParams) {
			p.Target = selection[2]
			p.Members = []DuplicateFindingSelection{selection[3]}
		}},
	} {
		t.Run(change.name, func(t *testing.T) {
			changed := request
			change.apply(&changed)
			if _, err := service.ConfirmFindingDuplicates(ctx, changed); !errors.Is(err, contracts.ErrIdempotencyConflict) {
				t.Fatalf("changed request must conflict before live-state validation: %v", err)
			}
		})
	}
	untouched, err := service.reads().GetProjectFinding(ctx, owner, project, selection[3].FindingID)
	if err != nil || untouched.Revision != 1 || untouched.DuplicateTargetID != nil {
		t.Fatalf("changed-key request applied a second decision: %+v %v", untouched, err)
	}
	other := request
	other.Target, other.Members, other.IdempotencyKey = selection[2], []DuplicateFindingSelection{selection[3]}, "another-project-request"
	if result, err := service.ConfirmFindingDuplicates(ctx, other); err != nil || result.Replayed || result.Members[0].Revision != 2 {
		t.Fatalf("fresh key: %+v %v", result, err)
	}
	if replay, err := service.ConfirmFindingDuplicates(ctx, request); err != nil || !replay.Replayed || replay.Target != request.Target {
		t.Fatalf("original request replay: %+v %v", replay, err)
	}
}

func TestSharedFindingDuplicateWeaknessContextPostgres(t *testing.T) {
	databaseURL := os.Getenv("CONTRACTOR_TEST_DATABASE_URL")
	if databaseURL == "" {
		t.Skip("CONTRACTOR_TEST_DATABASE_URL is not set")
	}
	ctx, cancel := context.WithTimeout(t.Context(), 90*time.Second)
	defer cancel()
	pool := isolatedAuditServicePool(t, ctx, databaseURL)
	const owner, project, audit = "weakness-owner", "weakness-project", "weakness-audit"
	createCorrelationAudit(t, ctx, pool, owner, project, audit)
	service := &Service{pool: pool, storage: artifactpgtest.NewStorage(), now: time.Now}
	var cases []struct {
		Name                    string
		Left, Right             auditdomain.DuplicateReviewInput
		Candidate, Corroborated bool
	}
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "public", "finding-duplicate-review-cases.json"), &cases); err != nil {
		t.Fatal(err)
	}
	if len(cases) < 26 {
		t.Fatalf("missing regression cases: %d", len(cases))
	}
	for i, tc := range cases {
		t.Run(tc.Name, func(t *testing.T) {
			selection := []DuplicateFindingSelection{}
			for j, input := range []auditdomain.DuplicateReviewInput{tc.Left, tc.Right} {
				suffix := fmt.Sprintf("weakness-%d-%d", i, j)
				doc := auditFindingDocument(suffix)
				doc.Title, doc.Subject, doc.Locations = input.Title, nil, input.Locations
				if input.Description != "" {
					doc.Description = input.Description
				}
				doc.StandardRefs = input.StandardRefs
				if doc.StandardRefs == nil {
					// A complete large source is omitted by the real bounded read, not by intake.
					doc.StandardRefs = []auditdomain.StandardReference{{Scheme: "custom", Version: strings.Repeat("v", 4096), RequirementID: "rule"}}
				}
				id := seedAuditFindingDocument(t, ctx, pool, project, owner, audit, suffix, doc)
				selection = append(selection, DuplicateFindingSelection{FindingID: id, Revision: 1})
			}
			review, err := service.ReviewFindingDuplicates(ctx, owner, project, selection)
			if err != nil || (len(review.Groups) > 0) != tc.Candidate {
				t.Fatalf("review: %+v %v; candidate=%v", review, err, tc.Candidate)
			}
			if tc.Corroborated {
				pairs := review.Groups[0].Pairs
				if len(pairs) != 1 || !strings.Contains(strings.Join(pairs[0].Reasons, " "), "description") {
					t.Fatalf("missing explanation for corroborated titles: %+v", pairs)
				}
				for _, item := range selection {
					finding, err := service.reads().GetProjectFinding(ctx, owner, project, item.FindingID)
					if err != nil || finding.Revision != item.Revision || finding.DuplicateTargetID != nil {
						t.Fatalf("review changed finding: %+v %v", finding, err)
					}
				}
			}
			for _, group := range review.Groups {
				for _, member := range group.Members {
					if member.StandardRefs == nil || member.Revision != 1 || member.Subject != nil {
						t.Fatalf("lost claim context: %+v", member)
					}
				}
			}
		})
	}
	// Exercise the entry and byte boundaries through the same PostgreSQL projection.
	selection := []auditdomain.DuplicateReviewInput{}
	for i, count := range []int{32, 33, 1} {
		suffix := fmt.Sprintf("weakness-bound-%d", i)
		doc := auditFindingDocument(suffix)
		doc.StandardRefs = make([]auditdomain.StandardReference, count)
		for j := range doc.StandardRefs {
			doc.StandardRefs[j] = auditdomain.StandardReference{Scheme: "custom", Version: "1", RequirementID: fmt.Sprintf("rule-%d", j)}
		}
		if i == 2 {
			doc.StandardRefs[0].Version = strings.Repeat("v", 4096)
		}
		id := seedAuditFindingDocument(t, ctx, pool, project, owner, audit, suffix, doc)
		selection = append(selection, auditdomain.DuplicateReviewInput{FindingID: id, Revision: 1})
	}
	inputs, err := service.reads().DuplicateReviewInputs(ctx, owner, project, selection)
	if err != nil || len(inputs) != 3 {
		t.Fatalf("bounded read: %+v %v", inputs, err)
	}
	for _, input := range inputs {
		if input.FindingID == selection[0].FindingID {
			if len(input.StandardRefs) != 32 || input.Truncated {
				t.Fatalf("boundary was truncated: %+v", input)
			}
		} else if input.StandardRefs != nil || !input.Truncated {
			t.Fatalf("oversized references not omitted: %+v", input)
		}
	}
}
