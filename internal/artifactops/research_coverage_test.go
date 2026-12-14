package artifactops

import (
	"encoding/json"
	"fmt"
	"os"
	"reflect"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts"
)

func coverageFixture(t *testing.T, mutate func(*researchTable)) nextFixture {
	t.Helper()
	read := func(name string) []byte {
		b, err := os.ReadFile("../config/testdata/workflow-call/" + name + ".json")
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	f := nextFixture{source: doc("application/json", string(read("editor"))), balance: nextCase(t).balance,
		actions: map[string]contracts.ResearchAction{"second": {Kind: "observe"}},
		policy: contracts.ResearchPolicy{Strategy: "greedy@1", Mode: "choose", Evidence: "coverage@1",
			Calibration: "sha256:1618ed54f1a170bee19c5f0224b7ed36f3abd3a6fee9ebff502592d87c34d730",
			Origins:     "q0=g0,q1=g0,q2=g1,q3=g1,q4=g2,q5=g2,q6=g3,q7=g3"}}
	if err := json.Unmarshal(read("editor-state"), &f.state); err != nil {
		t.Fatal(err)
	}
	if mutate != nil {
		var table researchTable
		if err := json.Unmarshal(f.state.Table, &table); err != nil {
			t.Fatal(err)
		}
		mutate(&table)
		f.state.Table = tableJSON(t, table)
	}
	return f
}

const positiveReading = `"kind":"reading","observed":1`

func TestResearchCoverageExits(t *testing.T) {
	f := coverageFixture(t, func(table *researchTable) {
		for _, id := range []string{"noisy", "exception", "unanswered"} {
			q := table.Checks[0]
			q.ID = id
			q.Channel = "evidence"
			q.Question = id
			if id == "exception" {
				q.Predictions = map[string]prediction{}
				for k, p := range table.Checks[0].Predictions {
					q.Predictions[k] = p
				}
				reason := "different settings"
				q.Predictions["keep"] = prediction{Outside: &reason}
			}
			table.Checks = append(table.Checks, q)
		}
	})
	f.state.Menu = append([]cycleChoice{{Action: "second", Target: "noisy@1"}}, f.state.Menu...)
	applyTurn(t, &f, `"kind":"reading","observed":0`)
	for i := range 8 {
		r := applyTurn(t, &f, positiveReading)
		if r.Trace.Target != fmt.Sprintf("q%d@1", i) {
			t.Fatal(r.Trace.Target)
		}
		f.policy.Mode = "finish"
		d := f.run(t, "finish")
		if i < 7 && (d.Evidence.Candidate != nil || d.Outcome != "abstain") {
			t.Fatal("premature decision")
		}
		f.policy.Mode = "choose"
	}
	f.state.Menu = append(f.state.Menu, cycleChoice{Action: "second", Target: "unanswered@1"})
	d := f.run(t, "evidence")
	e := d.Evidence
	if d.Kind != "stop" || d.Outcome != "accept" || d.Action != "" || d.Reserve != 0 || e.Verdict != "supported" || e.Candidate == nil || e.Candidate.Key != "keep@1" || e.Checks[7].Turn != 9 ||
		e.Checks[8].Status != "conflict" || e.Checks[9].Status != "outside" || e.Checks[10].Status != "open" || len(e.Limitations) == 0 {
		t.Fatal(d, e)
	}
	for _, strategy := range []string{"explore-verify@1", "adaptive@1", "round-robin@1"} {
		f.policy.Strategy = strategy
		f.policy.Mode = "finish"
		final := f.run(t, "finish")
		if !reflect.DeepEqual(final.Evidence, e) || final.Outcome != "accept" {
			t.Fatal("changed on exhaustion")
		}
	}
	// An externally provided copy of even a real state is not a receipt.
	if raw, err := NextResearch(doc("application/json", string(tableJSON(t, f.state))), f.source, f.policy, f.actions, f.balance); err == nil || raw != nil {
		t.Fatal("forged history")
	}
	f.state.History[1].Trace.Assessment["keep@1"] = "conflict"
	f.run(t, "invalid")
}

func TestResearchCoverageIndependence(t *testing.T) {
	for _, n := range []int{0, 1, 2} {
		// q0 and q1 share one origin. A copy cannot supply the second confirmation.
		f := coverageFixture(t, func(table *researchTable) {
			for i, q := range table.Checks {
				if i >= n*2 {
					q.Predictions["drop"] = q.Predictions["keep"]
				}
			}
		})
		for range 8 {
			applyTurn(t, &f, positiveReading)
		}
		f.policy.Mode = "finish"
		d := f.run(t, "finish")
		if d.Evidence.Verdict != []string{"tie", "insufficient_evidence", "supported"}[n] || (d.Evidence.Candidate != nil) != (n == 2) {
			t.Fatal(d.Evidence)
		}
	}
	f := coverageFixture(t, nil)
	applyTurn(t, &f, positiveReading)
	applyTurn(t, &f, positiveReading)
	applyTurn(t, &f, `"kind":"reading","observed":0`)
	f.policy.Mode = "finish"
	if d := f.run(t, "finish"); d.Evidence.Verdict != "no_fit" || d.Outcome != "abstain" {
		t.Fatal(d)
	}
	f = coverageFixture(t, nil)
	f.actions["second"] = contracts.ResearchAction{Kind: "falsify"}
	f.policy.Strategy = "adaptive@1"
	if f.run(t, "no_discriminator").Evidence.Verdict != "tie" {
		t.Fatal("tied leader can not be falsified")
	}
}

func TestResearchCoverageGuards(t *testing.T) {
	f := coverageFixture(t, func(table *researchTable) { table.Checks[0].Group = "forged" })
	f.run(t, "invalid")
	f = coverageFixture(t, nil)
	f.policy.Calibration = ""
	f.run(t, "invalid")
	f = coverageFixture(t, nil)
	f.policy.Origins = "q0=g0"
	f.run(t, "invalid")
	f = coverageFixture(t, nil)
	applyTurn(t, &f, positiveReading)
	f.state.Candidates[0].Introduced = 1
	f.policy.Mode = "finish"
	if f.run(t, "finish").Evidence.Verdict != "not_prospective" {
		t.Fatal("retroactive credit")
	}
	f.state.History[0].Trace = nil
	f.run(t, "invalid")
	f = coverageFixture(t, nil)
	f.state.Menu = []cycleChoice{}
	d := f.run(t, "exhausted")
	if d.Outcome != "abstain" || d.Evidence.Verdict != "tie" {
		t.Fatal(d)
	}
}
