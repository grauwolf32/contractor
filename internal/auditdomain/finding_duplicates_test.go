package auditdomain

import (
	"encoding/json"
	"fmt"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
)

func TestSharedFindingDuplicateReviewCases(t *testing.T) {
	var limits []struct{ MaximumSelection int }
	data := contractstest.ReadFile(t, "api", "testdata", "public", "finding-duplicate-review-cases.json")
	if err := json.Unmarshal(data, &limits); err != nil || len(limits) == 0 || limits[0].MaximumSelection != MaximumDuplicateReviewFindings {
		t.Fatalf("shared selection limit: %+v %v", limits, err)
	}

	var cases []struct {
		Name        string
		Left, Right DuplicateReviewInput
		Candidate   bool
	}
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "public", "finding-duplicate-review-cases.json"), &cases); err != nil {
		t.Fatal(err)
	}
	for _, tc := range cases {
		t.Run(tc.Name, func(t *testing.T) {
			tc.Left.FindingID = "finding-a"
			tc.Right.FindingID = "finding-b"
			groups := ReviewDuplicateFindings([]DuplicateReviewInput{tc.Left, tc.Right})
			if (len(groups) > 0) != tc.Candidate {
				t.Fatalf("candidate = %v, want %v", groups, tc.Candidate)
			}
		})
	}
}

func TestDuplicateReviewCompleteLinkAndMaximumSelection(t *testing.T) {
	// A shares a coordinate with B, B with C. A and C must never bridge.
	a := DuplicateReviewInput{FindingID: "finding-a", Title: "Authorization check failure", StandardRefs: []StandardReference{}, Locations: []FindingLocation{{File: "a.py"}}}
	b := DuplicateReviewInput{FindingID: "finding-b", Title: a.Title, StandardRefs: []StandardReference{}, Locations: []FindingLocation{{File: "a.py"}, {File: "b.py"}}}
	c := DuplicateReviewInput{FindingID: "finding-c", Title: a.Title, StandardRefs: []StandardReference{}, Locations: []FindingLocation{{File: "b.py"}}}
	groups := ReviewDuplicateFindings([]DuplicateReviewInput{c, b, a})
	if len(groups) != 1 || len(groups[0].Members) != 2 || groups[0].Members[0].FindingID != "finding-a" {
		t.Fatalf("bridged group: %+v", groups)
	}
	inputs := make([]DuplicateReviewInput, MaximumDuplicateReviewFindings)
	for i := range inputs {
		inputs[i] = a
		inputs[i].FindingID = fmt.Sprintf("finding-%02d", i)
	}
	groups = ReviewDuplicateFindings(inputs)
	if len(groups) != 1 || len(groups[0].Members) != 64 || len(groups[0].Pairs) != 63 {
		t.Fatalf("maximum group is incomplete: %+v", groups)
	}
}

func TestDuplicateWeaknessSetsAndOmission(t *testing.T) {
	ref := func(id string) StandardReference {
		return StandardReference{Scheme: "CWE", Version: "4.20", RequirementID: id}
	}
	a := DuplicateReviewInput{FindingID: "finding-a", Revision: 1, Title: "Stored HTML injection in note response", Description: "Claim", Locations: []FindingLocation{}, StandardRefs: []StandardReference{ref("CWE-79")}}
	b, c := a, a
	b.FindingID, c.FindingID = "finding-b", "finding-c"
	b.StandardRefs = []StandardReference{ref("CWE-79"), ref("CWE-1021")}
	c.StandardRefs = []StandardReference{ref("CWE-1021")}
	if groups := ReviewDuplicateFindings([]DuplicateReviewInput{c, b, a}); len(groups) != 0 {
		t.Fatalf("compound classification bridged groups: %+v", groups)
	}
	b.StandardRefs = []StandardReference{ref("CWE-79"), ref("CWE-79"), {Scheme: "WSTG", Version: "4.2", RequirementID: "CLNT-01"}}
	if groups := ReviewDuplicateFindings([]DuplicateReviewInput{a, b}); len(groups) != 1 {
		t.Fatalf("duplicate/other-scheme refs changed classification: %+v", groups)
	}
	if err := a.Validate(); err != nil {
		t.Fatal(err)
	}
	a.StandardRefs = nil
	if err := a.Validate(); err == nil {
		t.Fatal("unmarked omission accepted")
	}
	a.Truncated = true
	if err := a.Validate(); err != nil {
		t.Fatal(err)
	}
	a.StandardRefs = make([]StandardReference, 33)
	if err := a.Validate(); err == nil {
		t.Fatal("oversized references accepted")
	}
}
