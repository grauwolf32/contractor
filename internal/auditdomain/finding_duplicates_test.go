package auditdomain

import (
	"encoding/json"
	"fmt"
	"reflect"
	"slices"
	"strings"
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

// Each title has two shared terms and one more in the opposite description,
// exactly half its terms. The titles alone score below the ordinary cutoff.
func corroboratedClaims() (DuplicateReviewInput, DuplicateReviewInput) {
	claim := func(id, title, description string) DuplicateReviewInput {
		return DuplicateReviewInput{
			FindingID: id, Revision: 1, Title: title, Description: description,
			Locations:    []FindingLocation{{URL: "https://app.test/report?view=" + id, Method: "GET"}},
			StandardRefs: []StandardReference{{Scheme: "CWE", Version: "4.20", RequirementID: "CWE-200"}},
		}
	}
	return claim("finding-a", "Invoice customer preview includes private details", "Monthly export."),
		claim("finding-b", "Invoice customer export shows billing records", "Weekly preview.")
}

func TestDuplicateReviewCorroboration(t *testing.T) {
	a, b := corroboratedClaims()
	groups := ReviewDuplicateFindings([]DuplicateReviewInput{a, b})
	want := []string{
		"Same reported classification: CWE-200",
		"Same reported location: GET https://app.test/report",
		"Shared title terms: customer, invoice",
		"Each description contains at least one extra term from the other title",
	}
	if len(groups) != 1 || len(groups[0].Pairs) != 1 || !slices.Equal(groups[0].Pairs[0].Reasons, want) {
		t.Fatalf("unexpected reasons: %+v", groups)
	}
	for name, change := range map[string]func(a, b *DuplicateReviewInput){
		"below half":               func(a, b *DuplicateReviewInput) { a.Title += " monthly" },
		"only one shared term":     func(a, b *DuplicateReviewInput) { a.Title = "Customer preview data" },
		"no classification":        func(a, b *DuplicateReviewInput) { a.StandardRefs = []StandardReference{} },
		"omitted classification":   func(a, b *DuplicateReviewInput) { a.StandardRefs = nil; a.Truncated = true },
		"different classification": func(a, b *DuplicateReviewInput) { a.StandardRefs[0].RequirementID = "CWE-209" },
		"compound classification": func(a, b *DuplicateReviewInput) {
			a.StandardRefs = append(a.StandardRefs, StandardReference{Scheme: "CWE", Version: "4.20", RequirementID: "CWE-209"})
			b.StandardRefs = a.StandardRefs
		},
		"file family different queries": func(a, b *DuplicateReviewInput) {
			a.StandardRefs[0].RequirementID = "CWE-530"
			b.StandardRefs[0].RequirementID = "CWE-538"
		},
		"different subjects": func(a, b *DuplicateReviewInput) {
			a.Subject = &FindingSubject{Kind: "component", Key: "reports"}
			b.Subject = &FindingSubject{Kind: "component", Key: "orders"}
		},
		"unknown methods":    func(a, b *DuplicateReviewInput) { a.Locations[0].Method = ""; b.Locations[0].Method = "" },
		"other origin":       func(a, b *DuplicateReviewInput) { a.Locations[0].URL = "https://other.test/report" },
		"different path":     func(a, b *DuplicateReviewInput) { a.Locations[0].URL = "https://app.test/Report" },
		"multiple locations": func(a, b *DuplicateReviewInput) { a.Locations = append(a.Locations, FindingLocation{File: "a.go"}) },
		"file without lines": func(a, b *DuplicateReviewInput) {
			a.Locations = []FindingLocation{{File: "a.go"}}
			b.Locations = a.Locations
		},
	} {
		t.Run(name, func(t *testing.T) {
			a, b := corroboratedClaims()
			change(&a, &b)
			if groups := ReviewDuplicateFindings([]DuplicateReviewInput{a, b}); len(groups) != 0 {
				t.Fatalf("unexpected group: %+v", groups)
			}
		})
	}
}

func TestDuplicateReviewPreservesStrongerGroups(t *testing.T) {
	a, b := corroboratedClaims()
	c := b
	c.FindingID = "finding-c"
	// A matches B via descriptions. B and C have identical titles. A must
	// neither take B away from C nor join the pair via the bridge through B.
	c.Description = "Monthly report."
	got := ReviewDuplicateFindings([]DuplicateReviewInput{a, b, c})
	want := ReviewDuplicateFindings([]DuplicateReviewInput{b, c})
	if len(want) != 1 || !reflect.DeepEqual(got, want) {
		t.Fatalf("disturbed the original group: %+v", got)
	}
	c.Description = b.Description
	got = ReviewDuplicateFindings([]DuplicateReviewInput{b, c, a})
	if len(got) != 1 || len(got[0].Members) != 3 || len(got[0].Pairs) != 2 ||
		got[0].Members[0].FindingID != a.FindingID || got[0].Pairs[1].LeftID != a.FindingID ||
		got[0].Pairs[1].RightID != c.FindingID {
		t.Fatalf("wrong anchor after adding earlier singleton: %+v", got)
	}
}

func TestDuplicateReviewCorroborationMaximumSelection(t *testing.T) {
	// All pairs need the second pass. Every title has three unique terms,
	// so no two can match on title Dice alone.
	inputs := make([]DuplicateReviewInput, MaximumDuplicateReviewFindings)
	var description strings.Builder
	for i := range inputs {
		words := fmt.Sprintf("u%02d v%02d w%02d", i, i, i)
		description.WriteString(words + " ")
		inputs[i], _ = corroboratedClaims()
		inputs[i].FindingID = fmt.Sprintf("finding-%02d", i)
		inputs[i].Title = "Invoice customer " + words
	}
	for i := range inputs {
		inputs[i].Description = strings.TrimSpace(description.String())
		if err := inputs[i].Validate(); err != nil {
			t.Fatal(err)
		}
	}
	got := ReviewDuplicateFindings(inputs)
	if len(got) != 1 || len(got[0].Members) != len(inputs) || len(got[0].Pairs) != len(inputs)-1 {
		t.Fatal("incomplete maximum selection")
	}
	slices.Reverse(inputs)
	if !reflect.DeepEqual(got, ReviewDuplicateFindings(inputs)) || inputs[0].FindingID != "finding-63" {
		t.Fatal("review depended on order or mutated the selection")
	}
}

func TestDuplicateReviewHostCaseFolding(t *testing.T) {
	// Greek final sigma and sigma fold together. Dotted capital I and ASCII i
	// are distinct under the host comparison, even though ToLower conflates them.
	for _, tc := range []struct {
		left, right string
		match       bool
	}{
		{"ς.test", "σ.test", true},
		{"İ.test", "i.test", false},
	} {
		a, b := corroboratedClaims()
		a.Locations[0].URL = "https://" + tc.left + "/report"
		b.Locations[0].URL = "https://" + tc.right + "/report"
		for _, location := range []FindingLocation{a.Locations[0], b.Locations[0]} {
			if err := validateFindingLocation(location); err != nil {
				t.Fatal(err)
			}
		}
		if got := ReviewDuplicateFindings([]DuplicateReviewInput{a, b}); (len(got) > 0) != tc.match {
			t.Errorf("description match for %q and %q = %v", tc.left, tc.right, len(got) > 0)
		}
		a.Title, b.Title = "Customer invoice", "Customer invoice"
		if got := ReviewDuplicateFindings([]DuplicateReviewInput{a, b}); (len(got) > 0) != tc.match {
			t.Errorf("title match for %q and %q = %v", tc.left, tc.right, len(got) > 0)
		}
	}
}
