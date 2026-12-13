package artifactops

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"unicode/utf8"

	"github.com/grauwolf32/contractor/internal/contracts"
)

const (
	maxConflicts    = 128
	maxPreviewBytes = 1024
)

type editPreview struct {
	StartLine   int    `json:"startLine"`
	DeleteLines int    `json:"deleteLines"`
	InsertLines int    `json:"insertLines"`
	Text        string `json:"text"`
	Truncated   bool   `json:"truncated"`
}
type conflictDetail struct {
	Reason string      `json:"reason"`
	Left   editPreview `json:"left"`
	Right  editPreview `json:"right"`
}
type documentReview struct {
	Schema        string                  `json:"schema"`
	Status        string                  `json:"status"`
	SourceRun     string                  `json:"sourceRun,omitempty"`
	Base          contracts.ExactArtifact `json:"base"`
	Left          contracts.ExactArtifact `json:"left"`
	Right         contracts.ExactArtifact `json:"right"`
	ConflictCount int                     `json:"conflictCount"`
	Conflicts     []conflictDetail        `json:"conflicts"`
}

// ReviewDocument returns a report even on a content conflict. Only the Run
// artifact may contain excerpts. Errors and Stage summaries stay text-free.
func ReviewDocument(ctx context.Context, base, left, right Input, sourceRun string) ([]byte, []byte, error) {
	r := documentReview{Schema: "contractor.document-review.v1", Status: "clean", SourceRun: sourceRun,
		Base: base.Exact, Left: left.Exact, Right: right.Exact, Conflicts: []conflictDetail{}}
	doc, err := mergeDocument(ctx, base, left, right, &r)
	if err != nil {
		var conflict *DocumentConflict
		if !errors.As(err, &conflict) {
			return nil, nil, err
		}
		r.Status = "conflict"
	}
	raw, encodeErr := json.Marshal(r)
	if encodeErr != nil {
		return nil, nil, encodeErr
	}
	return doc, raw, err
}

// Intervals refer to the original base. The reversed pass must not exchange
// the two branches or reverse the text presented to reviewers.
func (r *documentReview) record(reason string, a, b edit, lines []string, n int, reverse bool) {
	if r == nil {
		return
	}
	r.ConflictCount++
	if len(r.Conflicts) >= maxConflicts {
		return
	}
	preview := func(e edit) editPreview {
		start := e.start
		if reverse {
			start = n - e.end
		}
		p := editPreview{StartLine: start + 1, DeleteLines: e.end - e.start, InsertLines: len(e.replacement)}
		var text strings.Builder
		for i := range e.replacement {
			if reverse {
				i = len(e.replacement) - 1 - i
			}
			line := lines[e.replacement[i]]
			if len(line) > maxPreviewBytes-text.Len() {
				line = line[:maxPreviewBytes-text.Len()]
				for !utf8.ValidString(line) {
					line = line[:len(line)-1]
				}
				text.WriteString(line)
				p.Truncated = true
				break
			}
			text.WriteString(line)
		}
		p.Text = text.String()
		return p
	}
	r.Conflicts = append(r.Conflicts, conflictDetail{reason, preview(a), preview(b)})
}
