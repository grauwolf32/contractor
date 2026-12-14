package artifactops

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
)

// Replay complete measurements, independent of the action selector. The
// generator in tools/researchcycle/test_coverage_projection.py checks every
// published outcome against the frozen experiment. The final field is visible
// only to this assertion, never to the selection or evidence projection.
func TestSharedResearchCoverageProjection(t *testing.T) {
	raw := contractstest.ReadFile(t, "api", "testdata", "research-coverage.txt")
	lines := strings.Split(strings.TrimSpace(string(raw)), "\n")
	if len(lines) != 3*256 {
		t.Fatal("incomplete projection")
	}
	for n, line := range lines {
		fields := strings.Fields(line)
		if len(fields) != 8 {
			t.Fatalf("invalid case %d", n)
		}
		for _, field := range fields[1:7] {
			if len(field) != 8 {
				t.Fatalf("incomplete case %d", n)
			}
		}
		f := coverageFixture(t, nil)
		var table researchTable
		if err := json.Unmarshal(f.state.Table, &table); err != nil {
			t.Fatal(err)
		}
		var origins []string
		for i, q := range table.Checks {
			group := "g" + fields[1][i:i+1]
			table.Checks[i].Group = group
			origins = append(origins, q.ID+"="+group)
			if fields[0] == "3" {
				table.Checks[i].Outcomes = append(q.Outcomes, json.RawMessage("2"))
			}
			for h, v := range table.Versions {
				q.Predictions[v.Key] = prediction{Value: json.RawMessage(fields[2+h][i : i+1])}
			}
		}
		f.state.Table = tableJSON(t, table)
		f.policy.Origins = strings.Join(origins, ",")
		for i, q := range table.Checks {
			d := nextDecision{Target: q.ID + "@1", Predictions: predictionTable{}}
			for j, v := range table.Versions {
				d.Predictions[f.state.Candidates[j].Key] = q.Predictions[v.Key]
			}
			delta := cycleDelta{Observed: json.RawMessage(fields[6][i : i+1])}
			input := doc("application/json", string(tableJSON(t, f.state)))
			result := doc("application/json", string(tableJSON(t, delta)))
			tr := &cycleTrace{Target: d.Target, Kind: "reading", State: input.Exact, Result: result.Exact, Balance: f.balance}
			if ok, err := f.state.measure(table, d, delta, "observe", tr); !ok || err != nil {
				t.Fatalf("measurement %d/%d: %v", n, i, err)
			}
			f.state.Turn++
			f.state.History = append(f.state.History, cycleRecord{Productive: true, Trace: tr, Decision: input.Exact.Digest, Attempt: result.Exact.Digest})
		}
		f.policy.Mode = "finish"
		decision := f.run(t, "finish")
		actual := "-"
		if decision.Outcome == "accept" {
			actual = "unknown"
			for j, c := range f.state.Candidates {
				if decision.Evidence.Candidate != nil && decision.Evidence.Candidate.Key == c.Key {
					actual = fmt.Sprint(j)
				}
			}
		}
		if actual != fields[7] {
			t.Fatalf("project %d got %q want %q", n, actual, fields[7])
		}
	}
}
