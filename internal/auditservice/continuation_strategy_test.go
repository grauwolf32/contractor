package auditservice

import (
	"fmt"
	"os"
	"reflect"
	"slices"
	"testing"

	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/auditstrategy"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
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
	data, err := os.ReadFile("../auditstrategy/testdata/table.json")
	if err != nil {
		t.Fatal(err)
	}
	var cases []struct {
		Name           string `json:"name"`
		Start          int    `json:"start"`
		First          int    `json:"first"`
		Last           int    `json:"last"`
		Results        bool   `json:"wantsResults"`
		RequestDigest  string `json:"requestDigest"`
		DecisionDigest string `json:"decisionDigest"`
	}
	if err := strictjson.DecodeNonNull(data, &cases); err != nil || len(cases) != 3 {
		t.Fatal("invalid replay fixtures", err)
	}
	audit := auditstore.Audit{Limits: auditstore.Limits{MaxItemsTotal: 2, MaxItemsPerRound: 2, MaxRounds: 1, MaxSubmittedRuns: 2}}
	for _, tc := range cases {
		t.Run(tc.Name, func(t *testing.T) {
			sources := auditstore.ContinuationSources{Previous: rows[:tc.Start], New: rows[tc.Start:min(tc.Start+32, len(rows))]}
			before := base.Materials()
			request := continuationSelection(continuationHeader(audit, sources), sources, tc.Results, &base, []contracts.MaterialDescriptor{})
			if digest, err := contentdigest.CanonicalJSON(request); err != nil || digest != tc.RequestDigest {
				t.Fatal("adapter snapshot changed", digest, err)
			}
			got, err := auditstrategy.Decide(request)
			if err != nil {
				t.Fatal(err)
			}
			var ids []string
			for _, r := range rows[tc.First-1 : tc.Last] {
				ids = append(ids, r.TaskID)
			}
			if got.Through != tc.Last || !slices.Equal(got.IDs, ids) {
				t.Fatalf("through %d, IDs %v", got.Through, got.IDs)
			}
			if tc.Results {
				if len(got.Results) != len(ids) {
					t.Fatal("material count", len(got.Results))
				}
				for i, m := range got.Results {
					index := tc.Start + i
					if index >= tc.Last {
						index = tc.Start - 1 - (index - tc.Last)
					}
					if !reflect.DeepEqual(m, *rows[index].Result) {
						t.Fatalf("material %d changed", i)
					}
				}
			} else if len(got.Results) > 0 {
				t.Fatal("unexpected inputs")
			}
			if digest, err := contentdigest.CanonicalJSON(got); err != nil || digest != tc.DecisionDigest {
				t.Fatal("full decision changed", digest, err)
			}
			again, err := auditstrategy.Decide(request)
			if err != nil || !reflect.DeepEqual(again, got) || !reflect.DeepEqual(base.Materials(), before) {
				t.Fatal("selection mutated inputs")
			}
		})
	}
	duplicate := source(2)
	duplicate.Result = rows[0].Result
	gap := source(3)
	gap.Result = nil
	gap.GapCode = new("missing")
	sources := auditstore.ContinuationSources{New: []auditstore.ContinuationSource{rows[0], duplicate, gap}}
	header := continuationHeader(audit, sources)
	got, err := auditstrategy.Decide(continuationSelection(header, sources, true, &base, []contracts.MaterialDescriptor{}))
	if err != nil || len(got.IDs) != 3 || len(got.Results) != 1 || got.Through != 3 {
		t.Fatal(got, err)
	}
	doc := *source(0).Result
	doc.MediaType, doc.SizeBytes = "application/json", contracts.MaxMaterialDescriptorBytes
	got, err = auditstrategy.Decide(continuationSelection(header, sources, true, &base, []contracts.MaterialDescriptor{doc}))
	if err != nil || got.Reason != "material-budget-exhausted" || got.Through != 0 || len(got.IDs) != 0 {
		t.Fatal("advanced past overflow", got, err)
	}
}

func TestContinuationStopPreservesReason(t *testing.T) {
	a := auditstore.Audit{Limits: auditstore.Limits{MaxItemsTotal: 1, MaxItemsPerRound: 1, MaxRounds: 1, MaxSubmittedRuns: 1}}
	rows := auditstore.ContinuationSources{New: []auditstore.ContinuationSource{{Ordinal: 2}}}
	check := func(kind, gap string) {
		t.Helper()
		h := continuationHeader(a, rows)
		d, err := auditstrategy.Decide(auditstrategy.NewRequest(auditstrategy.Snapshot{Gate: &h}))
		if err != nil || d.Kind != kind {
			t.Fatal("gate", d, err)
		}
		if d.Kind == "stop" {
			if got := continuationStop(d); !got.Complete || got.GapCode != gap {
				t.Fatal("unexpected completion", got)
			}
		}
	}
	check("prepare", "")
	a.ReservedRunCount = 1
	check("stop", "task-budget-exhausted")
	a.ReservedRunCount = 0
	a.TaskCount = 1
	check("stop", "task-budget-exhausted")
	rows.Previous, rows.New = rows.New, nil
	check("stop", "")
}
