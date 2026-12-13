package artifactops

import (
	"encoding/json"
	"errors"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/grauwolf32/contractor/internal/contracts"
)

func TestDocumentReviewConflicts(t *testing.T) {
	md := func(s string) Input { return doc("text/plain", s) }
	review := func(base, l, r string) documentReview {
		t.Helper()
		got, raw, err := ReviewDocument(t.Context(), md(base), md(l), md(r), "")
		var conflict *DocumentConflict
		if got != nil || !errors.As(err, &conflict) {
			t.Fatalf("expected conflict %v", err)
		}
		var report documentReview
		if err := json.Unmarshal(raw, &report); err != nil || report.Status != "conflict" || len(report.Conflicts) == 0 || len(raw) > 2<<20 {
			t.Fatalf("bad conflict report: %v", err)
		}
		return report
	}
	r := review("a\nb\nc\nd\n", "a\nd\n", "a\nB\nC\nd\n")
	if r.ConflictCount != 2 || r.Conflicts[0].Left.DeleteLines != 2 || r.Conflicts[1].Right.StartLine != 3 || r.Conflicts[1].Right.Text != "C\n" {
		t.Fatal(r)
	}
	r = review("x\nx\n", "x\n", "x\nnew\nx\n")
	if r.Conflicts[0].Reason != "ambiguous_alignment" || r.Conflicts[0].Right.Text != "x\nnew\nx\n" {
		t.Fatal(r)
	}
	r = review("x\nx\n", "x\n", "X\nx\n")
	if r.Conflicts[0].Left.StartLine != 1 || r.Conflicts[0].Right.Text != "X\n" {
		t.Fatal(r)
	}
	r = review("x\n", "x", "x\nend\n")
	if r.Conflicts[0].Reason != "unterminated_line" {
		t.Fatal(r)
	}
	r = review("a\n", "a\ninsert\n", "a\nother\n")
	if r.Conflicts[0].Left.DeleteLines != 0 || r.Conflicts[0].Right.StartLine != 2 {
		t.Fatal(r)
	}
	n := maxConflicts + 1
	r = review(strings.Repeat("x\n", n), strings.Repeat(strings.Repeat("Я", 900)+"\n", n), strings.Repeat(strings.Repeat("€", 700)+"\n", n))
	if r.ConflictCount != n || len(r.Conflicts) != maxConflicts {
		t.Fatal("missing bounded count")
	}
	for _, item := range r.Conflicts {
		if !item.Right.Truncated || len(item.Right.Text) > maxPreviewBytes || !utf8.ValidString(item.Right.Text) || strings.ContainsRune(item.Right.Text, utf8.RuneError) {
			t.Fatal("invalid preview")
		}
	}
	if _, report, err := ReviewDocument(t.Context(), md("a"), md("bad\x00"), md("a"), ""); !errors.Is(err, contracts.ErrValidation) || report != nil {
		t.Fatal("invalid input produced a report")
	}
}
