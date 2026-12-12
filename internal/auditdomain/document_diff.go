package auditdomain

import (
	"context"
	"encoding/json"
	"fmt"
	"html"
	"maps"
	"slices"
	"strings"

	"github.com/grauwolf32/contractor/internal/contracts"

	"github.com/grauwolf32/contractor/internal/scanplan"
)

type documentComparison struct {
	Baseline   bool     `json:"baselineAvailable"`
	BeforeGaps []string `json:"beforeGaps"`
	AfterGaps  []string `json:"afterGaps"`
	Added      []string `json:"added"`
	Removed    []string `json:"removed"`
	Changed    []string `json:"changed"`
	Unchanged  int      `json:"unchanged"`
}

// Document keys intentionally omit the inventory digest. A change to one
// operation must not invalidate every other operation's comparison key.
func documentOperations(ctx context.Context, data []byte, media string) (map[string]string, []string, error) {
	if len(data) > scanplan.MaxSourceBytes {
		return nil, nil, contracts.Invalidf("OpenAPI document too large")
	}
	root, err := parseOpenAPIDocument(data, media)
	if err != nil {
		return nil, nil, err
	}
	source := openAPISource{entryPoint: "source/openapi", documents: map[string]map[string]any{"source/openapi": root}}
	basis, subjects, err := openAPISubjects(source, MaximumItems)
	if err != nil {
		return nil, nil, err
	}
	result := map[string]string{}
	for _, s := range subjects {
		if err := ctx.Err(); err != nil {
			return nil, nil, err
		}
		op := s.operation
		encoded, err := canonicalOpenAPIJSON(op)
		if err != nil {
			return nil, nil, err
		}
		result[strings.ToUpper(op.Method)+" "+op.Path] = DigestBytes(encoded)
	}
	return result, arrayStrings(basis.Gaps), nil
}

func CompareOpenAPI(ctx context.Context, before []byte, beforeMedia string, after []byte, afterMedia string) ([]byte, []byte, error) {
	current, gaps, err := documentOperations(ctx, after, afterMedia)
	if err != nil {
		return nil, nil, err
	}
	d := documentComparison{Baseline: beforeMedia != "", AfterGaps: gaps, BeforeGaps: []string{}, Added: []string{}, Removed: []string{}, Changed: []string{}}
	var report strings.Builder
	report.WriteString("# OpenAPI operation changes\n\n")
	if !d.Baseline {
		report.WriteString("No baseline selected. Changes were not evaluated.\n")
	} else {
		previous, priorGaps, err := documentOperations(ctx, before, beforeMedia)
		if err != nil {
			return nil, nil, err
		}
		d.BeforeGaps = priorGaps
		for _, key := range slices.Sorted(maps.Keys(current)) {
			switch prev, ok := previous[key]; {
			case !ok:
				d.Added = append(d.Added, key)
			case prev != current[key]:
				d.Changed = append(d.Changed, key)
			default:
				d.Unchanged++
			}
		}
		for _, key := range slices.Sorted(maps.Keys(previous)) {
			if _, ok := current[key]; !ok {
				d.Removed = append(d.Removed, key)
			}
		}
		fmt.Fprintf(&report, "Added %d · removed %d · changed %d · unchanged %d\n", len(d.Added), len(d.Removed), len(d.Changed), d.Unchanged)
	}
	for _, part := range []struct {
		name string
		rows []string
	}{{"Added", d.Added}, {"Removed", d.Removed}, {"Changed", d.Changed}, {"Earlier limitations", d.BeforeGaps}, {"Current limitations", d.AfterGaps}} {
		if len(part.rows) == 0 {
			continue
		}
		fmt.Fprintf(&report, "\n## %s\n\n", part.name)
		for _, row := range part.rows {
			fmt.Fprintf(&report, "    %s\n", html.EscapeString(strings.ReplaceAll(strings.ReplaceAll(row, "\n", " "), "\r", " ")))
		}
	}
	data, err := json.Marshal(d)
	return data, []byte(report.String()), err
}
