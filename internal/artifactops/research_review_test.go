package artifactops

import (
	"encoding/json"
	"fmt"
	"reflect"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
)

func TestSharedResearchReviewEvidence(t *testing.T) {
	fixture := func(name string) []byte { return contractstest.ReadFile(t, "api", "testdata", "research-cycle", name) }
	revision := "revision-1"
	raw := fixture("review-state.json")
	in := Input{Exact: contracts.ExactContent(contracts.ArtifactRef{Namespace: "inputs", Name: "state", Revision: &revision}, "application/json", raw), Data: raw}
	out, err := ReviewEvidence(in)
	var got, want reviewEvidence
	if err != nil || json.Unmarshal(out, &got) != nil || json.Unmarshal(fixture("review-comparison.json"), &want) != nil || !reflect.DeepEqual(got, want) {
		t.Fatalf("wrong comparison %s %v", out, err)
	}
	in.Exact.Digest = contentdigest.Bytes(nil)
	if b, err := ReviewEvidence(in); err == nil || b != nil {
		t.Fatal("stale pin")
	}
	var s cycleState
	if json.Unmarshal(raw, &s) != nil {
		t.Fatal("fixture")
	}
	checkInvalid := func() {
		if b, err := ReviewEvidence(doc("application/json", string(tableJSON(t, s)))); err == nil || b != nil {
			t.Fatal("invalid join accepted")
		}
	}
	s.Candidates[0].Key = "a@1"
	checkInvalid()
	s.Candidates[0].Key = "a@2"
	s.Observations = append(s.Observations, s.Observations[0])
	checkInvalid()
	s.Observations = s.Observations[:4]
	s.Observations[0].TreeDigest = contentdigest.Bytes(nil)
	checkInvalid()
}

func TestResearchReviewReadingRevision(t *testing.T) {
	f := nextCase(t)
	f.actions["again"] = contracts.ResearchAction{Kind: "reread"}
	f.state.Menu = []cycleChoice{{Action: "second", Target: "boundary@1"}, {Action: "again", Target: "boundary@1"}}
	applyTurn(t, &f, `"kind":"reading","observed":1`)
	latest := applyTurn(t, &f, `"kind":"reading","observed":0`)
	input := doc("application/json", string(tableJSON(t, f.state)))
	b, err := ReviewEvidence(input)
	var got reviewEvidence
	if err != nil || json.Unmarshal(b, &got) != nil || len(got.Rows) != 1 || !reflect.DeepEqual(got.Rows[0].Source, &latest.Trace.Result) || got.Rows[0].Cells[0] != "match" {
		t.Fatalf("lost current reading: %s %v", b, err)
	}
}

func TestResearchReviewMaximumTable(t *testing.T) {
	s := nextCase(t).state
	var table researchTable
	if json.Unmarshal(s.Table, &table) != nil {
		t.Fatal("table")
	}
	c := s.Candidates[0]
	table.Versions = nil
	s.Candidates = nil
	for i := range MaxRegistryVersions {
		key := fmt.Sprintf("v%d", i)
		table.Versions = append(table.Versions, tableVersion{Key: key, ID: "hypothesis_" + key, Revision: 1})
		c.Key = key + "@1"
		s.Candidates = append(s.Candidates, c)
	}
	q := table.Checks[0]
	table.Checks = nil
	q.Predictions = map[string]prediction{}
	for _, v := range table.Versions {
		q.Predictions[v.Key] = prediction{Value: json.RawMessage("0")}
	}
	for i := range MaxTreeQuestions {
		q.ID = fmt.Sprintf("q%d", i)
		table.Checks = append(table.Checks, q)
	}
	s.Table = tableJSON(t, table)
	for _, row := range table.Checks {
		s.Observations = append(s.Observations, tableAnswer{"contractor.research.answer.v1", contentdigest.Bytes(s.Table), row.ID, json.RawMessage("0")})
	}
	b, err := ReviewEvidence(doc("application/json", string(tableJSON(t, s))))
	var view reviewEvidence
	if err != nil || len(b) > MaxResearchBytes || json.Unmarshal(b, &view) != nil || len(view.Rows) != 24 || len(view.Versions) != 16 {
		t.Fatal("wrong dimensions", err)
	}
	for _, r := range view.Rows {
		if len(r.Cells) != 16 || r.Source != nil || !r.Measured {
			t.Fatal("incorrect row")
		}
	}
}
