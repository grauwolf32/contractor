package artifactops

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/reporting"
)

type nextFixture struct {
	state   cycleState
	source  Input
	actions map[string]contracts.ResearchAction
	balance reporting.RunTokenBalance
	policy  contracts.ResearchPolicy
}

func nextCase(t *testing.T) nextFixture {
	t.Helper()
	read := func(file string) []byte {
		b, err := os.ReadFile("../config/testdata/workflow-call/" + file + ".json")
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	f := nextFixture{
		source:  doc("application/json", string(read("orders"))),
		actions: map[string]contracts.ResearchAction{"first": {Kind: "explore"}, "second": {Kind: "falsify"}},
		balance: reporting.RunTokenBalance{Version: 1, Spent: "0"},
		policy:  contracts.ResearchPolicy{Strategy: "adaptive@1", Mode: "choose", Cutoff: 2},
	}
	if err := json.Unmarshal(read("state"), &f.state); err != nil {
		t.Fatal(err)
	}
	return f
}
func (f nextFixture) run(t *testing.T, reason string) nextDecision {
	t.Helper()
	b, err := json.Marshal(f.state)
	if err != nil {
		t.Fatal(err)
	}
	state := doc("application/json", string(b))
	raw, err := NextResearch(state, f.source, f.policy, f.actions, f.balance)
	if reason == "invalid" {
		if err == nil || raw != nil {
			t.Fatalf("invalid decision: %s", raw)
		}
		return nextDecision{}
	}
	if err != nil {
		t.Fatal(err)
	}
	again, err := NextResearch(state, f.source, f.policy, f.actions, f.balance)
	if err != nil || !bytes.Equal(again, raw) {
		t.Fatal("unstable decision", err)
	}
	var d nextDecision
	if json.Unmarshal(raw, &d) != nil || d.Reason != reason || d.State.Digest != state.Exact.Digest || d.Source.Digest != f.source.Exact.Digest {
		t.Fatalf("want %q got %s", reason, raw)
	}
	return d
}
func TestResearchNextPolicies(t *testing.T) {
	for _, tc := range []struct {
		strategy, reason string
		epsilon          int
	}{
		{"adaptive@1", "challenge_leader", 0}, {"greedy@1", "leader", 0}, {"explore-verify@1", "phase_cutoff", 0},
		{"round-robin@1", "declared_order", 0}, {"epsilon-greedy@1", "leader", 0}, {"epsilon-greedy@1", "seeded_exploration", 1000000},
	} {
		f := nextCase(t)
		f.policy.Strategy, f.policy.Epsilon = tc.strategy, tc.epsilon
		d := f.run(t, tc.reason)
		if d.Kind != "execute" || d.Ranking[0].Action != d.Action || d.Action == "first" && d.Phase != "search" || d.Action == "second" && d.Phase != "verification" {
			t.Fatal(d)
		}
		f.policy.Mode = "finish"
		if d = f.run(t, "finish"); d.Kind != "stop" || d.Action != "" || d.Phase != "abstain" {
			t.Fatal(d)
		}
	}
	f := nextCase(t)
	f.policy.Strategy = "round-robin@1"
	first := f.run(t, "declared_order")
	f.state.Turn = 1
	f.state.History = []cycleRecord{{Decision: first.State.Digest, Attempt: first.Attempt, Productive: true}}
	if f.run(t, "declared_order").Action != "second" {
		t.Fatal("did not rotate")
	}
	f.policy.Strategy = "explore-verify@1"
	f.policy.Cutoff = 0
	if f.run(t, "phase_cutoff").Action != "second" {
		t.Fatal("missed verification phase")
	}
	f.state.Menu = nil
	f.run(t, "invalid")
	f.state.Menu = []cycleChoice{}
	f.run(t, "exhausted")
	f.state.Candidates = []cycleCandidate{}
	f.run(t, "empty_pool")
}
func TestResearchNextFrozenCells(t *testing.T) {
	f := nextCase(t)
	s := &f.state
	for _, key := range []string{"member@1", "coupons@1"} {
		a := s.Candidates[0]
		a.Key = key
		s.Candidates = append(s.Candidates, a)
	}
	f.actions["probe"] = contracts.ResearchAction{Kind: "discriminate"}
	zero, one := 0, 1
	z, u, o := forecastCell{Kind: "value", Value: &zero}, forecastCell{Kind: "unknown", Reason: "ambiguous"}, forecastCell{Kind: "outside", Reason: "currency"}
	row := func(id string, b, c forecastCell) cycleChoice {
		return cycleChoice{"probe", id, predictionTable{"amount@1": z, "member@1": b, "coupons@1": c}}
	}
	s.Menu = []cycleChoice{row("a@1", u, o), row("b@1", z, u)}
	if d := f.run(t, "insufficient_evidence"); d.Kind != "stop" || d.Ranking[0].Reason != "no_split" {
		t.Fatal(d)
	}
	s.Menu = append(s.Menu, row("c@1", forecastCell{Kind: "value", Value: &one}, u))
	d := f.run(t, "split_classes")
	if d.Target != "c@1" || len(d.Predictions) != 3 || d.Ranking[1].Reason != "no_split" || d.Ranking[2].Reason != "no_split" {
		t.Fatal(d)
	}
	s.Menu[0].Predictions["coupons@1"] = forecastCell{Kind: "unknown"}
	f.run(t, "invalid")
	delete(s.Menu[0].Predictions, "coupons@1")
	f.run(t, "invalid")
	s.Menu[0].Predictions = predictionTable{}
	f.run(t, "invalid")
}
func TestResearchNextRecovery(t *testing.T) {
	f := nextCase(t)
	s := &f.state
	d := f.run(t, "challenge_leader")
	s.Turn++
	s.History = []cycleRecord{{Decision: d.State.Digest, Attempt: d.Attempt, Productive: false}}
	s.Menu[1].Action = "another-check"
	f.actions["another-check"] = contracts.ResearchAction{Kind: "falsify", Tokens: 1}
	f.balance.MaxTotalTokens, f.balance.Available, f.balance.AvailableForGeneration = 1, 1, 1
	s.Menu[0], s.Menu[1] = s.Menu[1], s.Menu[0]
	if d = f.run(t, "seek_alternative"); d.Ranking[1].Reason != "no_progress" {
		t.Fatal(d)
	}
	s.Observations = []cycleReading{{ID: "reading", Revision: 1, Group: "orders", Value: 1, Predictions: s.Menu[0].Predictions}}
	f.run(t, "challenge_leader")
	s.Observations[0].Fact = true
	f.run(t, "open_pool")
	s.Candidates = append(s.Candidates, cycleCandidate{Key: "backup@1", Rule: "backup", Scope: "all", Producer: "generator", Reserve: true})
	s.Menu[0].Predictions["backup@1"] = forecastCell{Kind: "unknown", Reason: "pending"}
	s.Menu = append(s.Menu, cycleChoice{"reopen", "backup@1", predictionTable{}})
	f.actions["reopen"] = contracts.ResearchAction{Kind: "expand"}
	if d = f.run(t, "restore_reserve"); d.Target != "backup@1" {
		t.Fatal(d)
	}
	f.policy.Strategy = "explore-verify@1"
	if f.run(t, "phase_cutoff").Action != "first" {
		t.Fatal("cutoff did not preserve order")
	}
}
func TestResearchNextEnvelope(t *testing.T) {
	f := nextCase(t)
	f.actions["first"] = contracts.ResearchAction{Kind: "explore", Tokens: 20000}
	f.actions["second"] = contracts.ResearchAction{Kind: "falsify", Tokens: 8000}
	f.balance = reporting.RunTokenBalance{Version: 1, Spent: "0", MaxTotalTokens: 22000, Available: 22000, VerificationReserve: 6000, AvailableForGeneration: 16000}
	f.policy.Strategy = "round-robin@1"
	d := f.run(t, "declared_order")
	if d.Reserve != 8000 || d.Ranking[1].Reason != "budget" || d.Action != "second" {
		t.Fatal(d)
	}
	f.balance.Spent, f.balance.Available, f.balance.AvailableForGeneration = "14001", 7999, 1999
	if f.run(t, "budget").Kind != "stop" {
		t.Fatal("unaffordable action")
	}
	f.state.Menu = []cycleChoice{}
	f.actions = map[string]contracts.ResearchAction{}
	for i := range 64 {
		key := fmt.Sprintf("a%d", i%8)
		f.actions[key] = contracts.ResearchAction{Kind: "explore"}
		f.state.Menu = append(f.state.Menu, cycleChoice{key, fmt.Sprintf("q%d@1", i), predictionTable{}})
	}
	if d = f.run(t, "declared_order"); len(d.Ranking) != 64 || d.Target != "q0@1" {
		t.Fatal(d)
	}
	f.state.Menu = append(f.state.Menu, cycleChoice{"a0", "q64@1", predictionTable{}})
	f.run(t, "invalid")
}
func TestResearchNextClosedInput(t *testing.T) {
	f := nextCase(t)
	data, _ := json.Marshal(f.state)
	for _, raw := range []string{
		strings.Replace(string(data), "{", `{"turn":0,`, 1),
		strings.Replace(string(data), "{", `{"answer":1,`, 1),
		strings.Replace(string(data), `"kind":"value"`, `"kind":"value","value":null`, 1),
		strings.Replace(string(data), "boundary@1", "boundary@0", 1),
		strings.Replace(string(data), "amount@1", "amount@2", 1),
		string(data) + strings.Repeat(" ", MaxResearchStateBytes),
	} {
		if b, err := NextResearch(doc("application/json", raw), f.source, f.policy, f.actions, f.balance); err == nil || b != nil {
			t.Fatal("accepted malformed state")
		}
	}
	f.source = doc("application/json", "{}")
	f.run(t, "invalid")
}
