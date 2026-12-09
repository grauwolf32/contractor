package auditdomain

import (
	"github.com/grauwolf32/contractor/internal/contracts"
	"net/url"
	"slices"
	"strings"
	"unicode"
	"unicode/utf8"
)

const MaximumDuplicateReviewFindings = 64

// DuplicateReviewInput is a bounded excerpt of an immutable first-source claim.
// Hints are advisory and never supply a subject or an automatic identity key.
type DuplicateReviewInput struct {
	FindingID   string            `json:"findingId"`
	Revision    uint64            `json:"revision"`
	Title       string            `json:"title"`
	Description string            `json:"description"`
	Truncated   bool              `json:"truncated"`
	Subject     *FindingSubject   `json:"subject"`
	Locations   []FindingLocation `json:"locations"`
}

type DuplicateReviewPair struct {
	LeftID  string   `json:"leftId"`
	RightID string   `json:"rightId"`
	Reasons []string `json:"reasons"`
}

type DuplicateReviewGroup struct {
	Members []DuplicateReviewInput `json:"members"`
	Pairs   []DuplicateReviewPair  `json:"pairs"`
}

// ReviewDuplicateFindings forms deterministic, disjoint complete-link groups.
// Every pair must match directly, so a broad observation cannot bridge groups.
func ReviewDuplicateFindings(inputs []DuplicateReviewInput) []DuplicateReviewGroup {
	inputs = slices.Clone(inputs)
	slices.SortFunc(inputs, func(a, b DuplicateReviewInput) int { return strings.Compare(a.FindingID, b.FindingID) })
	groups := []DuplicateReviewGroup{}
	for _, input := range inputs {
		placed := false
		for i := range groups {
			pairs := []DuplicateReviewPair{}
			for _, member := range groups[i].Members {
				reasons := duplicateReviewReasons(member, input)
				if len(reasons) == 0 {
					break
				}
				pairs = append(pairs, DuplicateReviewPair{LeftID: member.FindingID, RightID: input.FindingID, Reasons: reasons})
			}
			if len(pairs) == len(groups[i].Members) {
				groups[i].Members = append(groups[i].Members, input)
				groups[i].Pairs = append(groups[i].Pairs, pairs[0])
				placed = true
				break
			}
		}
		if !placed {
			groups = append(groups, DuplicateReviewGroup{Members: []DuplicateReviewInput{input}, Pairs: []DuplicateReviewPair{}})
		}
	}
	return slices.DeleteFunc(groups, func(g DuplicateReviewGroup) bool { return len(g.Members) < 2 })
}

func duplicateReviewReasons(a, b DuplicateReviewInput) []string {
	reasons := []string{}
	if a.Subject != nil && b.Subject != nil && *a.Subject == *b.Subject {
		reasons = append(reasons, "Same reported subject")
	}
	for _, left := range a.Locations {
		for _, right := range b.Locations {
			if left.File != "" && left.File == right.File {
				reasons = append(reasons, "Same source file: "+left.File)
			}
			if left.URL != "" && right.URL != "" {
				l, le := url.Parse(left.URL)
				r, re := url.Parse(right.URL)
				if le == nil && re == nil && l.Scheme == r.Scheme && strings.EqualFold(l.Host, r.Host) && l.EscapedPath() == r.EscapedPath() {
					reasons = append(reasons, "Same HTTP path: "+l.Scheme+"://"+l.Host+l.EscapedPath())
				}
			}
		}
	}
	shared, similar := sharedDuplicateWords(a.Title, b.Title)
	// A coordinate alone frequently covers different security rules. Text must
	// independently support a candidate, even when coordinates agree.
	if !similar {
		return nil
	}
	if len(reasons) == 0 && len(shared) < 4 {
		return nil
	}
	slices.Sort(reasons)
	reasons = slices.Compact(reasons)
	if len(reasons) > 3 {
		reasons = reasons[:3]
	}
	return append(reasons, "Shared title terms: "+strings.Join(shared, ", "))
}

func sharedDuplicateWords(a, b string) ([]string, bool) {
	left, right := duplicateWords(a), duplicateWords(b)
	shared := []string{}
	for word := range left {
		if right[word] {
			shared = append(shared, word)
		}
	}
	slices.Sort(shared)
	similar := len(shared) >= 2 && 2*len(shared)*100 >= 45*(len(left)+len(right))
	if len(shared) > 8 {
		shared = shared[:8]
	}
	return shared, similar
}

func duplicateWords(text string) map[string]bool {
	words := map[string]bool{}
	for _, word := range strings.FieldsFunc(strings.ToLower(text), func(r rune) bool { return !unicode.IsLetter(r) && !unicode.IsNumber(r) }) {
		if len(word) < 3 || strings.Contains(" the and for with without from into via allows accepts using returned return rendered unescaped unvalidated endpoint response request ", " "+word+" ") {
			continue
		}
		if len(word) > 4 {
			word = strings.TrimSuffix(word, "s")
		}
		words[word] = true
	}
	return words
}

// Validate checks the bounded stored excerpt independently of its producer.
func (input DuplicateReviewInput) Validate() error {
	if !contracts.ValidResourceID(input.FindingID) || input.Revision < 1 || input.Revision > contracts.MaxExactInteger {
		return invalid(CodeInvalid, "duplicate_review.identity")
	}
	if validateText(input.Title, "title", !input.Truncated) != nil || utf8.RuneCountInString(input.Title) > 256 || validateText(input.Description, "description", !input.Truncated) != nil || utf8.RuneCountInString(input.Description) > 1024 {
		return invalid(CodeInvalid, "duplicate_review.text")
	}
	if input.Subject != nil && (validateIdentifier(input.Subject.Kind, "subject.kind") != nil || validateIdentifier(input.Subject.Key, "subject.key") != nil) {
		return invalid(CodeInvalid, "duplicate_review.subject")
	}
	if input.Locations == nil || len(input.Locations) > 32 {
		return invalid(CodeInvalid, "duplicate_review.locations")
	}
	for _, location := range input.Locations {
		if err := validateFindingLocation(location); err != nil {
			return err
		}
	}
	return nil
}
