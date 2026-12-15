package artifactops

import (
	"context"
	"errors"
	"slices"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts"
)

func TestDocumentMerge(t *testing.T) {
	for _, tc := range []struct {
		name, base, left, right, want string
		conflict                      int
	}{
		{"unchanged", "a", "a", "a", "a", 0},
		{"one side", "a", "b", "a", "b", 0},
		{"identical", "a", "b", "b", "b", 0},
		{"empty base", "", "first\n", "first\n", "first\n", 0},
		{"delete all", "a\n", "", "a\n", "", 0},
		{"unicode", "A\r\nB\r\nC", "Я\r\nB\r\nC", "A\r\nB\r\n🌍", "Я\r\nB\r\n🌍", 0},
		{"adjacent", "a\nb\n", "A\nb\n", "a\nB\n", "A\nB\n", 0},
		{"shared and adjacent", "a\nb\nc\n", "A\nB\nc\n", "a\nB\nC\n", "A\nB\nC\n", 0},
		{"overlapping spans with gaps", "a\nb\nc\nd\ne\n", "A\nb\nc\nd\nE\n", "a\nb\nC\nd\ne\n", "A\nb\nC\nd\nE\n", 0},
		{"delete and insert", "a\nb\nc\n", "a\nc\n", "top\na\nb\nc\n", "top\na\nc\n", 0},
		{"add on both ends", "x\n", "top\nx\n", "x\nend\n", "top\nx\nend\n", 0},
		{"same insertion once", "a\nb\nc\n", "A\nb\nnew\nc\n", "a\nb\nnew\nc\n", "A\nb\nnew\nc\n", 0},
		{"no final newline", "a\nb\n", "a\nb", "A\nb\n", "A\nb", 0},
		{"two replacements", "a\nb\nc\n", "a\nleft\nc\n", "a\nright\nc\n", "", 2},
		{"delete versus edit", "a\nb\nc\n", "a\nc\n", "a\nB\nc\n", "", 2},
		{"competing inserts", "a\nb\n", "a\nL\nb\n", "a\nR\nb\n", "", 2},
		{"competing additions", "", "one", "two", "", 1},
		{"insert inside deletion", "a\nb\nc\nd\n", "a\nd\n", "a\nb\nnew\nc\nd\n", "", 3},
		{"ambiguous duplicate", "x\nx\n", "x\n", "X\nx\n", "", 1},
		{"cannot concatenate last line", "a\n", "a", "a\nnew\n", "", 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			for _, media := range contracts.DocumentMergeMediaTypes() {
				base, l, r := doc(media, tc.base), doc(media, tc.left), doc(media, tc.right)
				for range 2 {
					got, _, err := ReviewDocument(t.Context(), base, l, r, "")
					if tc.conflict != 0 {
						var conflict *DocumentConflict
						if !errors.As(err, &conflict) || conflict.Line != tc.conflict || got != nil {
							t.Fatalf("want conflict near %d, got %q, %v", tc.conflict, got, err)
						}
					} else if err != nil || string(got) != tc.want {
						t.Fatalf("want %q got %q, %v", tc.want, got, err)
					}
					l, r = r, l
				}
			}
		})
	}
}

func TestDocumentMergeAmbiguousPosition(t *testing.T) {
	// Either copy of the repeated line could have been removed. Inserting
	// between them would place the surviving line on opposite sides.
	md := func(s string) Input { return doc("text/markdown", s) }
	left, right := md("x\n"), md("x\nnew\nx\n")
	for range 2 {
		got, _, err := ReviewDocument(t.Context(), md("x\nx\n"), left, right, "")
		var conflict *DocumentConflict
		if got != nil || !errors.As(err, &conflict) || conflict.Line != 0 || !strings.Contains(err.Error(), "ambiguous") {
			t.Fatalf("expected ambiguity without a guessed base position, got %q, %v", got, err)
		}
		left, right = right, left
	}
}

func TestDocumentMergeLimits(t *testing.T) {
	md := func(s string) Input { return doc("text/markdown", s) }
	base := md("body\n")
	for _, bad := range []Input{doc("text/plain", "body"), md("a\x00b"), md("\xff"), md(strings.Repeat("x", MaxDocumentBytes+1)), md(strings.Repeat("\n", maxDocumentLines+1))} {
		if _, _, err := ReviewDocument(t.Context(), base, base, bad, ""); !errors.Is(err, contracts.ErrValidation) {
			t.Fatal("fast path accepted invalid input", err)
		}
	}
	unsupported := doc("text/x-diff", "body")
	if _, _, err := ReviewDocument(t.Context(), unsupported, unsupported, unsupported, ""); !errors.Is(err, contracts.ErrValidation) {
		t.Fatal("unsupported media", err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, _, err := ReviewDocument(ctx, base, base, base, ""); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	largest := strings.Repeat("x\n", maxDocumentLines)
	if got, _, err := ReviewDocument(t.Context(), md(largest), md("y"+largest[1:]), md(largest[:len(largest)-2]+"z\n"), ""); err != nil || len(got) != len(largest) || got[0] != 'y' || got[len(got)-2] != 'z' {
		t.Fatal("line limit", err)
	}
	body := strings.Repeat("x\n", maxDocumentLines-1)
	if _, _, err := ReviewDocument(t.Context(), md(body), md("top\n"+body), md(body+"end\n"), ""); !errors.Is(err, contracts.ErrValidation) {
		t.Fatal("merged lines", err)
	}
	almost := strings.Repeat("x", MaxDocumentBytes-3) + "\n"
	if _, _, err := ReviewDocument(t.Context(), md(almost), md("a\n"+almost), md(almost+"b\n"), ""); !errors.Is(err, contracts.ErrValidation) {
		t.Fatal("oversized merge", err)
	}
	if _, _, err := ReviewDocument(t.Context(), base, md(strings.Repeat("a\n", maxEditDistance+1)), md("other"), ""); !errors.Is(err, contracts.ErrValidation) {
		t.Fatal("edit budget", err)
	}
}

// Exercise all short sequences including repeated lines. A shortest script
// must reconstruct the exact branch and never move the base cursor backwards.
func TestDocumentEditsRoundTrip(t *testing.T) {
	var sequences [][]int
	for i := 1; i < 128; i++ {
		var seq []int
		for n := i; n > 1; n >>= 1 {
			seq = append(seq, n&1)
		}
		sequences = append(sequences, seq)
	}
	for _, a := range sequences {
		for _, b := range sequences {
			edits, err := changes(t.Context(), a, b)
			if err != nil {
				t.Fatal(err)
			}
			var got []int
			pos := 0
			for _, e := range edits {
				got = append(got, a[pos:e.start]...)
				got = append(got, e.replacement...)
				pos = e.end
			}
			got = append(got, a[pos:]...)
			if !slices.Equal(got, b) {
				t.Fatalf("%v -> %v: edits %+v produced %v", a, b, edits, got)
			}
		}
	}
}
