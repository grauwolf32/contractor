package auditdomain

import (
	"fmt"
	"net/url"
	"slices"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/grauwolf32/contractor/internal/contracts"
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
	// Null means the complete list exceeded the excerpt budget. An empty list
	// means the original claim supplied no standard references.
	StandardRefs []StandardReference `json:"standardRefs"`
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
// A weaker match must never take a member out of an established group.
func ReviewDuplicateFindings(inputs []DuplicateReviewInput) []DuplicateReviewGroup {
	inputs = slices.Clone(inputs)
	slices.SortFunc(inputs, func(a, b DuplicateReviewInput) int { return strings.Compare(a.FindingID, b.FindingID) })

	// Compute each unordered pair once, including when a later singleton
	// needs to be checked against a group it failed to join on the first pass.
	claims := make([]duplicateClaim, len(inputs))
	matches := make([][]duplicateMatch, len(inputs))
	for i, input := range inputs {
		claims[i] = prepareDuplicateClaim(input)
		matches[i] = make([]duplicateMatch, len(inputs))
		for j := range i {
			match := compareDuplicateClaims(claims[j], claims[i])
			matches[i][j], matches[j][i] = match, match
		}
	}

	var groups [][]int
	for i := range inputs {
		groups = placeDuplicate(groups, matches, i, false)
	}
	var singles []int
	for _, group := range groups {
		if len(group) == 1 {
			singles = append(singles, group[0])
		}
	}
	groups = slices.DeleteFunc(groups, func(group []int) bool { return len(group) == 1 })
	for _, i := range singles {
		groups = placeDuplicate(groups, matches, i, true)
	}

	result := []DuplicateReviewGroup{}
	for _, group := range groups {
		if len(group) < 2 {
			continue
		}
		slices.Sort(group)
		anchor := group[0]
		out := DuplicateReviewGroup{Members: []DuplicateReviewInput{inputs[anchor]}}
		for _, member := range group[1:] {
			out.Members = append(out.Members, inputs[member])
			out.Pairs = append(out.Pairs, DuplicateReviewPair{
				LeftID: inputs[anchor].FindingID, RightID: inputs[member].FindingID,
				Reasons: matches[anchor][member].reasons,
			})
		}
		result = append(result, out)
	}
	slices.SortFunc(result, func(a, b DuplicateReviewGroup) int {
		return strings.Compare(a.Members[0].FindingID, b.Members[0].FindingID)
	})
	return result
}

type duplicateMatch struct {
	reasons          []string
	needsDescription bool
}

func placeDuplicate(groups [][]int, matches [][]duplicateMatch, candidate int, allowDescription bool) [][]int {
nextGroup:
	for i, group := range groups {
		for _, member := range group {
			match := matches[candidate][member]
			if len(match.reasons) == 0 || (match.needsDescription && !allowDescription) {
				continue nextGroup
			}
		}
		groups[i] = append(group, candidate)
		return groups
	}
	return append(groups, []int{candidate})
}

// All signals are local to the bounded first-source excerpt. Locations and
// title terms are reused across pairs; original report fields stay untouched.
type duplicateClaim struct {
	DuplicateReviewInput
	kinds            []string
	titleWords       map[string]bool
	sites            []duplicateSite
	resource         string
	resourceReason   string
	preciseReason    string
	coordinateWords  map[string]bool
	descriptionWords map[string]bool
}

// Keep hosts separate for EqualFold. Lowercasing the entire URL would also
// make case-sensitive paths equivalent and loses Unicode host distinctions.
type duplicateSite struct {
	file, scheme, host, path string
	detail                   string // explicit HTTP method or inclusive source span
	reason                   string
}

func (s duplicateSite) sameSite(other duplicateSite) bool {
	return s.file == other.file && s.scheme == other.scheme && s.path == other.path &&
		strings.EqualFold(s.host, other.host)
}

func prepareDuplicateClaim(input DuplicateReviewInput) duplicateClaim {
	claim := duplicateClaim{
		DuplicateReviewInput: input,
		kinds:                duplicateWeaknessKinds(input),
		titleWords:           duplicateWords(input.Title),
	}
	if slices.Equal(claim.kinds, []string{"file-exposure"}) {
		claim.resource = duplicateExposedResource(input)
		claim.resourceReason = "Same HTTP resource: " + claim.resource
	}
	for _, location := range input.Locations {
		var site duplicateSite
		if location.File != "" {
			site.file = location.File
			site.reason = "Same source file: " + site.file
			if location.Line != nil {
				site.detail = fmt.Sprintf("%d-%d", *location.Line, *location.Line)
			} else if r := location.Range; r != nil {
				site.detail = fmt.Sprintf("%d-%d", r.StartLine, r.EndLine)
			}
		} else {
			u, err := url.Parse(location.URL)
			if err != nil || u.Host == "" || u.User != nil {
				continue
			}
			site.scheme, site.host, site.path = u.Scheme, u.Host, u.EscapedPath()
			site.detail = location.Method
			site.reason = "Same HTTP path: " + site.scheme + "://" + site.host + site.path
		}
		claim.sites = append(claim.sites, site)
	}
	if claim.canCorroborate() {
		site := claim.sites[0]
		coordinate := site.file + ":" + site.detail
		if site.file == "" {
			coordinate = site.detail + " " + site.scheme + "://" + site.host + site.path
		}
		claim.preciseReason = "Same reported location: " + coordinate
		claim.descriptionWords = duplicateWords(input.Description)
		claim.coordinateWords = duplicateWords(coordinate)
	}
	return claim
}

func (c duplicateClaim) canCorroborate() bool {
	return len(c.kinds) == 1 && c.kinds[0] != "file-exposure" &&
		len(c.Locations) == 1 && len(c.sites) == 1 && c.sites[0].detail != ""
}

func compareDuplicateClaims(a, b duplicateClaim) duplicateMatch {
	if a.StandardRefs == nil || b.StandardRefs == nil {
		return duplicateMatch{}
	}
	if len(a.kinds) > 0 && len(b.kinds) > 0 && !slices.Equal(a.kinds, b.kinds) {
		return duplicateMatch{}
	}
	if slices.Equal(a.kinds, []string{"file-exposure"}) && slices.Equal(a.kinds, b.kinds) {
		if a.resource == "" || a.resource != b.resource {
			return duplicateMatch{}
		}
		return duplicateMatch{reasons: []string{"Same reported file-exposure family (CWE-530/538/552)", a.resourceReason}}
	}

	shared := sharedDuplicateWords(a.titleWords, b.titleWords)
	if len(shared) < 2 {
		return duplicateMatch{}
	}
	if 2*len(shared)*100 < 45*(len(a.titleWords)+len(b.titleWords)) {
		return corroboratedDuplicate(a, b, shared)
	}
	reasons := []string{}
	if a.Subject != nil && b.Subject != nil && *a.Subject == *b.Subject {
		reasons = append(reasons, "Same reported subject")
	}
	for _, site := range a.sites {
		if slices.ContainsFunc(b.sites, site.sameSite) {
			reasons = append(reasons, site.reason)
		}
	}
	if len(reasons) == 0 && len(shared) < 4 {
		return duplicateMatch{}
	}
	slices.Sort(reasons)
	reasons = slices.Compact(reasons)
	return duplicateMatch{reasons: append(reasons[:min(3, len(reasons))], sharedTitleReason(shared))}
}

func corroboratedDuplicate(a, b duplicateClaim, shared []string) duplicateMatch {
	if !a.canCorroborate() || !b.canCorroborate() ||
		!a.sites[0].sameSite(b.sites[0]) || a.sites[0].detail != b.sites[0].detail ||
		(a.Subject != nil && b.Subject != nil && *a.Subject != *b.Subject) {
		return duplicateMatch{}
	}
	if !supportsTitle(a, b) || !supportsTitle(b, a) {
		return duplicateMatch{}
	}
	return duplicateMatch{needsDescription: true, reasons: []string{
		"Same reported classification: " + a.kinds[0],
		a.preciseReason,
		sharedTitleReason(shared),
		"Each description contains at least one extra term from the other title",
	}}
}

// Do not count the location again as independent support. At least one
// shared term and one term supported only by the opposite description must
// remain, together covering at least half the non-location title terms.
func supportsTitle(claim, other duplicateClaim) bool {
	total, shared, extra := 0, 0, 0
	for word := range claim.titleWords {
		if claim.coordinateWords[word] {
			continue
		}
		total++
		if other.titleWords[word] {
			shared++
		} else if other.descriptionWords[word] {
			extra++
		}
	}
	return shared > 0 && extra > 0 && 2*(shared+extra) >= total
}

func sharedTitleReason(shared []string) string {
	slices.Sort(shared)
	return "Shared title terms: " + strings.Join(shared[:min(8, len(shared))], ", ")
}

// Classification is a conservative guard, not a taxonomy or an identity key.
// Equality of the complete sets prevents a compound claim from bridging kinds.
func duplicateWeaknessKinds(input DuplicateReviewInput) []string {
	kinds := []string{}
	for _, ref := range input.StandardRefs {
		if ref.Scheme != "CWE" {
			continue
		}
		kind := ref.RequirementID
		switch kind {
		case "CWE-530", "CWE-538", "CWE-552":
			kind = "file-exposure"
		}
		kinds = append(kinds, kind)
	}
	slices.Sort(kinds)
	return slices.Compact(kinds)
}

func duplicateExposedResource(input DuplicateReviewInput) string {
	// One retrieval coordinate is required. Multiple locations may describe
	// different files; query values can select a file and must not be discarded.
	if len(input.Locations) != 1 {
		return ""
	}
	location := input.Locations[0]
	if location.Method != "GET" && location.Method != "HEAD" {
		return ""
	}
	u, err := url.Parse(location.URL)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" || u.User != nil {
		return ""
	}
	u.Host = strings.ToLower(u.Host)
	u.Fragment, u.RawFragment = "", ""
	return u.String()
}

func sharedDuplicateWords(left, right map[string]bool) []string {
	shared := []string{}
	for word := range left {
		if right[word] {
			shared = append(shared, word)
		}
	}
	return shared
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
	if (input.StandardRefs == nil && !input.Truncated) || len(input.StandardRefs) > 32 {
		return invalid(CodeInvalid, "duplicate_review.standardRefs")
	}
	for _, ref := range input.StandardRefs {
		if validateIdentifier(ref.Scheme, "standard_refs") != nil || validateText(ref.Version, "standard_refs", true) != nil || validateIdentifier(ref.RequirementID, "standard_refs") != nil {
			return invalid(CodeInvalid, "duplicate_review.standardRefs")
		}
	}
	return nil
}
