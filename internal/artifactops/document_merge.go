package artifactops

import (
	"bytes"
	"context"
	"fmt"
	"slices"
	"strings"

	"github.com/grauwolf32/contractor/internal/contracts"
)

const (
	// MaxDocumentBytes also bounds descriptor admission before fetching any blobs.
	MaxDocumentBytes   = 4 << 20
	maxDocumentLines   = 65536
	maxEditDistance    = 1024
	maxLineComparisons = 4 << 20
)

// DocumentConflict contains a one-based base location, or zero when
// alternative line alignments give different results without a unique location.
type DocumentConflict struct{ Line int }

func (e *DocumentConflict) Error() string {
	if e.Line == 0 {
		return "Document changes conflict because line alignment is ambiguous"
	}
	return fmt.Sprintf("Document changes conflict near base line %d", e.Line)
}

// MergeDocument uses the caller-selected common ancestor. It merges text only:
// neither the MIME label nor a clean merge certifies a schema or provenance.
func MergeDocument(ctx context.Context, base, left, right Input) ([]byte, error) {
	return mergeDocument(ctx, base, left, right, nil)
}

// ValidateDocument enforces the same byte, text and line rules before direct
// adoption of an existing document as before a three-way merge.
func ValidateDocument(in Input) error {
	if !slices.Contains(contracts.DocumentMergeMediaTypes(), in.Exact.MediaType) || len(in.Data) > MaxDocumentBytes || !text(in) || lineCount(in.Data) > maxDocumentLines {
		return contracts.Invalidf("invalid document")
	}
	return nil
}

func mergeDocument(ctx context.Context, base, left, right Input, review *documentReview) ([]byte, error) {
	for _, in := range []Input{base, left, right} {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if in.Exact.MediaType != base.Exact.MediaType || ValidateDocument(in) != nil {
			return nil, contracts.Invalidf("invalid document merge input")
		}
	}
	if bytes.Equal(left.Data, right.Data) || bytes.Equal(base.Data, right.Data) {
		return left.Data, nil
	}
	if bytes.Equal(base.Data, left.Data) {
		return right.Data, nil
	}

	// Intern complete lines so repeated comparisons have constant cost, even
	// when a single line accounts for most of the document. Preserve CRLF
	// and an unterminated final line as part of the corresponding token.
	ids := make(map[string]int)
	var lines []string
	split := func(data []byte) []int {
		tokens := make([]int, 0, lineCount(data))
		for line := range strings.SplitAfterSeq(string(data), "\n") {
			if line == "" {
				continue
			}
			id, known := ids[line]
			if !known {
				id = len(lines)
				ids[line] = id
				lines = append(lines, line)
			}
			tokens = append(tokens, id)
		}
		return tokens
	}
	a, b, c := split(base.Data), split(left.Data), split(right.Data)
	merged, err := mergeLines(ctx, a, b, c, lines, review, false)
	if err != nil {
		return nil, err
	}
	// Repeated lines can admit different minimal alignments. Refuse an
	// ordering-dependent result instead of silently choosing one end.
	slices.Reverse(a)
	slices.Reverse(b)
	slices.Reverse(c)
	reverse, err := mergeLines(ctx, a, b, c, lines, review, true)
	if conflict, ok := err.(*DocumentConflict); ok {
		return nil, &DocumentConflict{max(1, len(a)-conflict.Line+1)}
	}
	if err != nil {
		return nil, err
	}
	slices.Reverse(reverse)
	if !slices.Equal(merged, reverse) {
		review.record("ambiguous_alignment", edit{0, len(a), b}, edit{0, len(a), c}, lines, len(a), true)
		return nil, &DocumentConflict{}
	}
	if len(merged) > maxDocumentLines {
		return nil, contracts.Invalidf("merged document exceeds line limit")
	}
	var out bytes.Buffer
	for i, id := range merged {
		line := lines[id]
		if i+1 < len(merged) && !strings.HasSuffix(line, "\n") {
			review.record("unterminated_line", edit{0, len(a), b}, edit{0, len(a), c}, lines, len(a), true)
			return nil, &DocumentConflict{max(1, len(a))}
		}
		if len(line) > MaxDocumentBytes-out.Len() {
			return nil, contracts.Invalidf("merged document exceeds byte limit")
		}
		out.WriteString(line)
	}
	return out.Bytes(), ctx.Err()
}

func lineCount(data []byte) int {
	n := bytes.Count(data, []byte{'\n'})
	if len(data) > 0 && data[len(data)-1] != '\n' {
		n++
	}
	return n
}

func commonPrefix(a, b []int) int {
	i := 0
	for i < len(a) && i < len(b) && a[i] == b[i] {
		i++
	}
	return i
}

// edit replaces base[start:end]. Empty intervals are insertions at a boundary.
type edit struct {
	start, end  int
	replacement []int
}

func (x edit) before(y edit) bool {
	return x.end <= y.start && !(x.start == y.start && y.start == y.end)
}

func mergeLines(ctx context.Context, base, left, right []int, lines []string, review *documentReview, reverse bool) ([]int, error) {
	a, err := changes(ctx, base, left)
	if err != nil {
		return nil, err
	}
	b, err := changes(ctx, base, right)
	if err != nil {
		return nil, err
	}
	out := make([]int, 0, len(base))
	pos := 0
	var conflict *DocumentConflict
	emit := func(x edit) {
		if conflict == nil {
			out = append(out, base[pos:x.start]...)
			out = append(out, x.replacement...)
			pos = x.end
		}
	}
	for len(a) > 0 || len(b) > 0 {
		// Adjacent edits and insertions at replacement boundaries compose.
		// Keep branch identities stable for the conflict report.
		switch {
		case len(b) == 0 || len(a) > 0 && a[0].before(b[0]):
			emit(a[0])
			a = a[1:]
		case len(a) == 0 || b[0].before(a[0]):
			emit(b[0])
			b = b[1:]
		default:
			x, y := a[0], b[0]
			if x.start == y.start && x.end == y.end && slices.Equal(x.replacement, y.replacement) {
				emit(x)
			} else {
				if conflict == nil {
					conflict = &DocumentConflict{max(x.start, y.start) + 1}
				}
				review.record("overlap", x, y, lines, len(base), reverse)
			}
			// A broad deletion can overlap multiple edits on the other side.
			if x.end <= y.end {
				a = a[1:]
			}
			if y.end <= x.end {
				b = b[1:]
			}
		}
	}
	if conflict != nil {
		return nil, conflict
	}
	return append(out, base[pos:]...), nil
}

// changes finds a shortest edit script (Myers). At distance d, column i
// represents i deletions and d-i insertions, hence diagonal 2*i-d. Store
// only the reachable diagonals, not a document-sized matrix. Both trace
// storage and work extending equal runs have independent ceilings.
func changes(ctx context.Context, base, next []int) ([]edit, error) {
	// Anchor the unchanged suffix after the leading match. Otherwise the
	// search can align repeated unchanged lines with a distant replacement.
	prefix := commonPrefix(base, next)
	for len(base) > prefix && len(next) > prefix && base[len(base)-1] == next[len(next)-1] {
		base = base[:len(base)-1]
		next = next[:len(next)-1]
	}
	var trace [][]int
	remaining := maxLineComparisons
	for d := 0; d <= maxEditDistance; d++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		row := make([]int, d+1)
		for i := range row {
			x := 0
			if d > 0 {
				prior := trace[d-1]
				if deletion(prior, i) {
					x = prior[i-1] + 1
				} else {
					x = prior[i]
				}
			}
			y := x - 2*i + d
			for x < len(base) && y < len(next) {
				if remaining == 0 {
					return nil, contracts.Invalidf("document merge comparison budget exceeded")
				}
				remaining--
				if base[x] != next[y] {
					break
				}
				x++
				y++
			}
			row[i] = x
			if x == len(base) && y == len(next) {
				return reconstruct(trace, i, base, next), nil
			}
		}
		trace = append(trace, row)
	}
	return nil, contracts.Invalidf("document changes exceed edit distance limit")
}

func deletion(prior []int, i int) bool {
	return i == len(prior) || i > 0 && prior[i-1] >= prior[i]
}

// Walk the same frontier backwards. Adjacent equal-length replacements are
// split per line so an identical edit beside a different edit stays shared.
func reconstruct(trace [][]int, i int, base, next []int) []edit {
	var edits []edit
	end, stop := len(base), len(next)
	add := func(x, y int) {
		if end-x == stop-y {
			for j := end - x - 1; j >= 0; j-- {
				edits = append(edits, edit{x + j, x + j + 1, next[y+j : y+j+1]})
			}
		} else {
			edits = append(edits, edit{x, end, next[y:stop]})
		}
	}
	cursorX, cursorY := end, stop
	for d := len(trace); d > 0; d-- {
		prior := trace[d-1]
		del := deletion(prior, i)
		if del {
			i--
		}
		x := prior[i]
		y := x - 2*i + d - 1
		afterX, afterY := x, y
		if del {
			afterX++
		} else {
			afterY++
		}
		if afterX < cursorX {
			add(cursorX, cursorY)
			end, stop = afterX, afterY
		}
		cursorX, cursorY = x, y
	}
	add(cursorX, cursorY)
	slices.Reverse(edits)
	return edits
}
