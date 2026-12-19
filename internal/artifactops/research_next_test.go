package artifactops

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
	"github.com/grauwolf32/contractor/internal/contracts/reporting"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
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
	if f.policy.Evidence != "" && f.state.Turn > 0 {
		state.Exact.Ref.Namespace = "update"
	}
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
func TestSharedResearchNextAliasedObservation(t *testing.T) {
	raw := contractstest.ReadFile(t, "api", "testdata", "research-observation-action.json")
	var want nextDecision
	if err := json.Unmarshal(raw, &want); err != nil {
		t.Fatal(err)
	}
	f := nextCase(t)
	f.actions = map[string]contracts.ResearchAction{"read": {Kind: "observe"}}
	f.state.Menu = []cycleChoice{{Action: "read", Target: "boundary@1"}}
	f.policy.Strategy = "round-robin@1"
	d := f.run(t, "declared_order")
	if d.Action != want.Action || d.ActionKind != want.ActionKind || d.ActionKind == "" {
		t.Fatalf("unexpected selection %s (%s)", d.Action, d.ActionKind)
	}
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
		if d = f.run(t, "finish"); d.Kind != "stop" || d.Action != "" || d.ActionKind != "" || d.Phase != "abstain" {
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
	f.state.Table = nil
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
	var table researchTable
	if err := json.Unmarshal(s.Table, &table); err != nil {
		t.Fatal(err)
	}
	table.Versions = append(table.Versions, tableVersion{Key: "member", ID: "hypothesis_member", Revision: 1}, tableVersion{Key: "coupons", ID: "hypothesis_coupons", Revision: 1})
	template := table.Checks[0]
	table.Checks = nil
	s.Menu = []cycleChoice{}
	why := "unavailable"
	z, u, o := prediction{Value: json.RawMessage("0")}, prediction{Unknown: &why}, prediction{Outside: &why}
	row := func(id string, b, c prediction) {
		q := template
		q.ID = id
		q.Predictions = map[string]prediction{"amount": z, "member": b, "coupons": c}
		table.Checks = append(table.Checks, q)
		s.Menu = append(s.Menu, cycleChoice{Action: "probe", Target: id + "@1"})
		s.Table = tableJSON(t, table)
	}
	row("a", u, o)
	row("b", z, u)
	if d := f.run(t, "insufficient_evidence"); d.Kind != "stop" || d.Ranking[0].Reason != "no_split" {
		t.Fatal(d)
	}
	row("c", prediction{Value: json.RawMessage("1")}, u)
	for _, x := range []string{"1", "false", `"0"`} {
		table.Checks[2].Predictions["member"] = prediction{Value: json.RawMessage(x)}
		table.Checks[2].Outcomes = []json.RawMessage{json.RawMessage("0"), json.RawMessage(x)}
		s.Table = tableJSON(t, table)
		d := f.run(t, "split_classes")
		if d.Target != "c@1" || len(d.Predictions) != 3 || d.Ranking[1].Reason != "no_split" || d.Ranking[2].Reason != "no_split" {
			t.Fatal(d)
		}
	}
	delete(table.Checks[0].Predictions, "coupons")
	s.Table = tableJSON(t, table)
	f.run(t, "invalid")
}
func TestSharedResearchNextUsesPublishedTable(t *testing.T) {
	f := nextCase(t)
	table, raw := tableExample(t)
	f.state.Table = raw
	f.state.Goal = table.Goal
	f.state.Candidates = []cycleCandidate{}
	for _, v := range table.Versions {
		f.state.Candidates = append(f.state.Candidates, cycleCandidate{Key: fmt.Sprintf("%s@%d", v.Key, v.Revision), Rule: "proposal", Scope: "all", Producer: "independent"})
	}
	f.state.Menu = []cycleChoice{{Action: "second", Target: "priority@1"}}
	f.actions["second"] = contracts.ResearchAction{Kind: "discriminate"}
	d := f.run(t, "split_classes")
	if len(d.Predictions) != len(table.Versions) {
		t.Fatal(d)
	}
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
	var table researchTable
	if err := json.Unmarshal(s.Table, &table); err != nil {
		t.Fatal(err)
	}
	observed := table.Checks[0]
	observed.ID = "reading"
	observed.Channel = "evidence"
	table.Checks = append(table.Checks, observed)
	pin := func() {
		s.Table = tableJSON(t, table)
		a := tableAnswer{"contractor.research.answer.v1", contentdigest.Bytes(s.Table), "reading", json.RawMessage("1")}
		s.Observations = []tableAnswer{a, a}
	}
	pin()
	f.run(t, "challenge_leader")
	table.Checks[1].Channel = "fact"
	pin()
	f.run(t, "open_pool")
	s.Candidates = append(s.Candidates, cycleCandidate{Key: "backup@1", Rule: "backup", Scope: "all", Producer: "generator", Reserve: true})
	table.Versions = append(table.Versions, tableVersion{Key: "backup", Revision: 1, ID: "hypothesis_backup"})
	for _, q := range table.Checks {
		q.Predictions["backup"] = prediction{Value: json.RawMessage("1")}
	}
	pin()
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
		strings.Replace(string(data), `"value":0`, `"value":null`, 1),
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
