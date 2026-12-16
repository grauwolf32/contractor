package findingintake

import (
	"context"
	"strings"
	"unicode/utf8"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/persistence/postgres"
)

const reviewPageSize = 128

// AssistantPage is a directory of existing review records for the current
// allocation. It carries no evidence or model-selected project identifier.
type AssistantPage struct {
	Columns        []string
	Rows           [][]string
	Revision, Note string
	Shortened      int
	More           bool
}

// ReviewPage runs inside WithAssistantScope's read-only transaction. Check
// the previous page's snapshot before exposing any additional rows.
func (s AssistantScope) ReviewPage(ctx context.Context, db postgres.DBTX, tool string, page int, expected string) (AssistantPage, error) {
	var p AssistantPage
	if page < 1 || page > 64 || (page == 1) != (expected == "") {
		return p, ErrAccessDenied
	}
	args := []any{s.Owner, s.Project, reviewPageSize + 1, (page - 1) * reviewPageSize}
	var sql string
	switch tool {
	case contracts.AssistantFindings, contracts.AssistantFacts:
		sql = assistantFindingPageSQL
		args = append(args, tool == contracts.AssistantFacts)
		p.Columns = []string{"ID", "Project ID", "Project", "Title", "Review", "Severity"}
		p.Note = "Current records. Facts are included in findings. Decisions are unchanged."
	case contracts.AssistantHypotheses:
		sql = assistantHypothesesPageSQL
		p.Columns = []string{"ID", "Project ID", "Project", "Statement", "Check", "Revision"}
		p.Note = "Current hypotheses by check. Longer statements are shortened."
	case contracts.AssistantBreakdown:
		sql = assistantBreakdownSQL
		p.Columns = []string{"Project ID", "Project", "Hypotheses", "Findings", "Facts", "Duplicates"}
		p.Note = "Current records by project. Facts and marked duplicates are included in findings."
	default:
		return p, ErrAccessDenied
	}
	if err := db.QueryRow(ctx, assistantSnapshotSQL, s.Owner, s.Project, tool == contracts.AssistantHypotheses || tool == contracts.AssistantBreakdown).Scan(&p.Revision); err != nil {
		return AssistantPage{}, err
	}
	if expected != "" && p.Revision != expected {
		return AssistantPage{}, ErrAccessDenied
	}
	rows, err := db.Query(ctx, sql, args...)
	if err != nil {
		return AssistantPage{}, err
	}
	defer rows.Close()
	for rows.Next() {
		if len(p.Rows) == reviewPageSize {
			p.More = true
			break
		}
		row := make([]string, 6)
		if err := rows.Scan(&row[0], &row[1], &row[2], &row[3], &row[4], &row[5]); err != nil {
			return AssistantPage{}, err
		}
		if tool != contracts.AssistantBreakdown {
			if utf8.RuneCountInString(row[3]) > 200 {
				row[3] = string([]rune(row[3])[:199]) + "…"
				p.Shortened++
			}
			row[3] = strings.Join(strings.Fields(row[3]), " ")
		}
		p.Rows = append(p.Rows, row)
	}
	return p, rows.Err()
}
