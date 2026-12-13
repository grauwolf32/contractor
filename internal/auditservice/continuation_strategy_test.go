package auditservice

import (
	"fmt"
	"reflect"
	"slices"
	"testing"

	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
)

// The pre-extraction PostgreSQL fixture admits 31 results alongside a
// required document. The next selection consumes 32 and 33 and keeps 3..31.
func TestContinuationStrategyFrozenPrefix(t *testing.T) {
	var base contracts.MaterialBudget
	source := func(i int) auditstore.ContinuationSource {
		rev := "opaque"
		id := fmt.Sprintf("table-%02d", i)
		return auditstore.ContinuationSource{Ordinal: i, TaskID: id, Result: &contracts.MaterialDescriptor{
			ScopeKind: "audit", ScopeID: "review", Ref: contracts.ArtifactRef{Namespace: "sheet", Name: id, Revision: &rev},
			MediaType: "text/plain", Digest: contentdigest.Bytes([]byte("equal")), SizeBytes: 5,
		}}
	}
	if err := base.Add(*source(0).Result); err != nil {
		t.Fatal(err)
	}
	var rows []auditstore.ContinuationSource
	for i := 1; i <= 33; i++ {
		rows = append(rows, source(i))
	}
	for _, tc := range []struct {
		name               string
		start, first, last int
		results            bool
	}{
		{"first", 0, 1, 31, true}, {"recent", 31, 3, 33, true}, {"without-results", 31, 32, 33, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			sources := auditstore.ContinuationSources{Previous: rows[:tc.start], New: rows[tc.start:min(tc.start+32, len(rows))]}
			before := base.Materials()
			got, err := selectContinuation(sources, tc.results, &base)
			if err != nil {
				t.Fatal(err)
			}
			var ids []string
			for _, r := range rows[tc.first-1 : tc.last] {
				ids = append(ids, r.TaskID)
			}
			if got.through != tc.last || !slices.Equal(got.ids, ids) {
				t.Fatalf("through %d, IDs %v", got.through, got.ids)
			}
			if tc.results {
				if len(got.results) != len(ids) {
					t.Fatal("material count", len(got.results))
				}
				for i, m := range got.results {
					index := tc.start + i
					if index >= tc.last {
						index = tc.start - 1 - (index - tc.last)
					}
					if !reflect.DeepEqual(m, *rows[index].Result) {
						t.Fatalf("material %d changed", i)
					}
				}
			} else if len(got.results) > 0 {
				t.Fatal("unexpected inputs")
			}
			again, err := selectContinuation(sources, tc.results, &base)
			if err != nil || !reflect.DeepEqual(again, got) || !reflect.DeepEqual(base.Materials(), before) {
				t.Fatal("selection mutated inputs")
			}
		})
	}
	duplicate := source(2)
	duplicate.Result = rows[0].Result
	gap := source(3)
	gap.Result = nil
	got, err := selectContinuation(auditstore.ContinuationSources{New: []auditstore.ContinuationSource{rows[0], duplicate, gap}}, true, &base)
	if err != nil || len(got.ids) != 3 || len(got.results) != 1 || got.through != 3 {
		t.Fatal(got, err)
	}
	if err := base.AddSetDocument(*source(0).Result, contracts.MaxMaterialDescriptorBytes); err != nil {
		t.Fatal(err)
	}
	got, err = selectContinuation(auditstore.ContinuationSources{New: rows[:1]}, true, &base)
	if err != nil || got.through != 0 || len(got.ids) != 0 {
		t.Fatal("advanced past overflow", got, err)
	}
}

func TestContinuationStopPreservesReason(t *testing.T) {
	a := auditstore.Audit{Limits: auditstore.Limits{MaxItemsTotal: 1, MaxItemsPerRound: 1, MaxRounds: 1, MaxSubmittedRuns: 1}}
	rows := auditstore.ContinuationSources{New: []auditstore.ContinuationSource{{Ordinal: 2}}}
	if continuationStop(a, rows) != nil {
		t.Fatal("new work and capacity")
	}
	a.ReservedRunCount = 1
	if got := continuationStop(a, rows); got == nil || !got.Complete || got.GapCode != "task-budget-exhausted" {
		t.Fatal(got)
	}
	a.ReservedRunCount = 0
	a.TaskCount = 1
	if got := continuationStop(a, rows); got == nil || !got.Complete || got.GapCode != "task-budget-exhausted" {
		t.Fatal(got)
	}
	rows.Previous, rows.New = rows.New, nil
	if got := continuationStop(a, rows); got == nil || !got.Complete || got.GapCode != "" {
		t.Fatal(got)
	}
}
