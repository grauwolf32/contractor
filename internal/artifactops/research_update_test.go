package artifactops

import (
	"bytes"
	"encoding/json"
	"fmt"
	"slices"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
	"github.com/grauwolf32/contractor/internal/contracts/reporting"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
)

func updateCase(t *testing.T, f nextFixture, body string) (map[string]Input, ResearchExecution) {
	t.Helper()
	state := doc("application/json", string(tableJSON(t, f.state)))
	if f.policy.Evidence != "" && f.state.Turn > 0 {
		state.Exact.Ref.Namespace = "update"
	}
	raw, err := NextResearch(state, f.source, f.policy, f.actions, f.balance)
	var d nextDecision
	if err != nil || json.Unmarshal(raw, &d) != nil || d.Kind != "execute" {
		t.Fatalf("no selection %v %s", err, raw)
	}
	w := ResearchExecution{Selection: "selector", Execution: "execution", Action: d.Action, Policy: f.policy, Actions: f.actions, Before: f.balance, After: f.balance}
	result := fmt.Sprintf(`{"schema":"contractor.research.result.v1","turn":%d,"action":%q,"target":%q,"reason":"bounded",%s}`, d.Turn, d.Action, d.Target, body)
	return map[string]Input{"state": state, "source": f.source, "decision": doc("application/json", string(raw)), "result": doc("application/json", result)}, w
}
func applyTurn(t *testing.T, f *nextFixture, body string) cycleRecord {
	t.Helper()
	in, w := updateCase(t, *f, body)
	b, err := UpdateResearch(in, w)
	if err != nil {
		t.Fatalf("apply %s: %v", in["result"].Data, err)
	}
	again, e := UpdateResearch(in, w)
	if e != nil || !bytes.Equal(b, again) {
		t.Fatal("unstable replay")
	}
	var state cycleState
	if json.Unmarshal(b, &state) != nil || state.Turn != f.state.Turn+1 {
		t.Fatal("bad turn")
	}
	f.state = state
	return state.History[state.Turn-1]
}

func TestResearchUpdateBindings(t *testing.T) {
	for _, tc := range []string{"turn", "target", "action", "budget", "forecast", "stop", "source", "missing", "failed", "oversize", "forged", "domain", "charge", "execution", "schema"} {
		t.Run(tc, func(t *testing.T) {
			in, w := updateCase(t, nextCase(t), `"kind":"reading","observed":1`)
			replace := func(slot, old, new string) {
				b := bytes.Replace(in[slot].Data, []byte(old), []byte(new), 1)
				if bytes.Equal(b, in[slot].Data) {
					t.Fatal("unchanged test input")
				}
				in[slot] = doc("application/json", string(b))
			}
			switch tc {
			case "turn":
				replace("result", `"turn":0`, `"turn":1`)
			case "target":
				replace("result", "boundary@1", "boundary@2")
			case "action":
				w.Action = "first"
			case "budget":
				w.After.MaxTotalTokens = 44
			case "forecast":
				replace("decision", `"value":0`, `"value":1`)
			case "stop":
				replace("decision", "execute", "stop")
			case "source":
				in["source"] = in["result"]
			case "missing":
				delete(in, "result")
			case "failed":
				replace("result", `"reading"`, `"failed"`)
			case "oversize":
				in["result"] = doc("application/json", string(bytes.Repeat([]byte(" "), MaxResearchBytes))+string(in["result"].Data))
			case "forged":
				replace("result", `"observed":1`, `"observed":1,"group":"novel"`)
			case "domain":
				replace("result", `"observed":1`, `"observed":true`)
			case "charge":
				w.After.Spent = "55"
				w.After.Overrun = true
			case "execution":
				w.Execution = w.Selection
			case "schema":
				replace("result", "result.v1", "result.v2")
			}
			if b, err := UpdateResearch(in, w); err == nil || b != nil {
				t.Fatalf("accepted %s", tc)
			}
		})
	}
	f := nextCase(t)
	f.actions["second"] = contracts.ResearchAction{Kind: "observe", Tokens: 2}
	f.balance = reporting.RunTokenBalance{Version: 1, Spent: "0", MaxTotalTokens: 2, Available: 2, AvailableForGeneration: 2}
	in, w := updateCase(t, f, `"kind":"reading","observed":1`)
	for _, spent := range []string{"2", "3"} {
		w.After = reporting.RunTokenBalance{Version: 1, Spent: spent, MaxTotalTokens: 2, Overrun: spent == "3"}
		b, err := UpdateResearch(in, w)
		var s cycleState
		if err != nil || json.Unmarshal(b, &s) != nil || len(s.Observations) != 1 || s.History[0].Trace.Balance != w.After {
			t.Fatal("last turn lost", err)
		}
	}
}

func TestResearchUpdateCorrections(t *testing.T) {
	f := nextCase(t)
	f.actions["again"] = contracts.ResearchAction{Kind: "reread"}
	f.state.Menu = []cycleChoice{{Action: "second", Target: "boundary@1"}, {Action: "again", Target: "boundary@1"}}
	r := applyTurn(t, &f, `"kind":"reading","observed":1`)
	v, _ := f.state.view()
	if len(v.live) != 0 || r.Trace.Revision != 1 || r.Trace.Assessment["amount@1"] != "conflict" {
		t.Fatal("hard contradiction")
	}
	f.state.Observations = append(f.state.Observations, f.state.Observations[0])
	r = applyTurn(t, &f, `"kind":"reading","observed":0`)
	v, _ = f.state.view()
	if len(v.live) != 1 || v.leader != "amount@1" || r.Trace.Revision != 2 || len(f.state.Observations) != 1 {
		t.Fatal("did not restore")
	}
	if applyTurn(t, &f, `"kind":"reading","observed":0`).Productive || len(f.state.Observations) != 1 {
		t.Fatal("double vote")
	}
	if f.run(t, "insufficient_evidence").Kind != "stop" {
		t.Fatal("repeated ineffective reread")
	}
	f = nextCase(t)
	f.state.Menu = f.state.Menu[1:]
	r = applyTurn(t, &f, `"kind":"inconclusive"`)
	if r.Productive || len(f.state.Observations) != 0 || f.run(t, "insufficient_evidence").Ranking[0].Reason != "no_progress" {
		t.Fatal("repeated inconclusive check")
	}
	f = nextCase(t)
	f.state.Menu = f.state.Menu[:1]
	if applyTurn(t, &f, `"kind":"candidates","candidates":[]`).Productive || f.run(t, "insufficient_evidence").Kind != "stop" {
		t.Fatal("empty result")
	}
}

func TestResearchUpdateClasses(t *testing.T) {
	f := nextCase(t)
	f.state.Menu = f.state.Menu[:1]
	f.actions["second"] = contracts.ResearchAction{Kind: "observe"}
	f.actions["third"] = contracts.ResearchAction{Kind: "expand"}
	applyTurn(t, &f, `"kind":"candidates","candidates":[{"key":"copy","rule":"A different explanation","assumptions":"different","scope":"ordinary orders","reserve":true,"predictions":{"boundary":{"value":0}}}]`)
	var table researchTable
	if !decodeResearch(f.state.Table, &table) {
		t.Fatal("missing table")
	}
	scopes := map[string]string{"amount": "all", "v1_1": "all"}
	if c := table.project("", nil, scopes); len(c.Classes) != 1 || len(c.Classes[0].Members) != 2 {
		t.Fatal("duplicate vote")
	}
	scopes["amount"] = "limited"
	if c := table.project("", nil, scopes); len(c.Classes) != 2 {
		t.Fatal("merged scopes")
	}
	scopes["amount"] = "all"
	f.state.Menu = f.state.Menu[:1]
	applyTurn(t, &f, `"kind":"candidates","checks":[{"id":"split","question":"new","group":"examples","channel":"evidence","outcomes":[0,1],"predictions":{"amount@1":{"value":0},"v1_1@1":{"value":1}}}]`)
	if !decodeResearch(f.state.Table, &table) || len(table.project("", nil, scopes).Classes) != 2 || len(f.state.Observations) != 0 {
		t.Fatal("did not split cleanly")
	}
	why := "unavailable"
	for _, v := range table.Versions {
		table.Checks[1].Predictions[v.Key] = prediction{Unknown: &why}
	}
	if len(table.project("", nil, scopes).Classes) != 2 {
		t.Fatal("merged incomplete vectors")
	}
	f.state.Menu = []cycleChoice{{Action: "third", Target: "v1_1@1"}}
	applyTurn(t, &f, `"kind":"activate"`)
	f.state.Menu = []cycleChoice{{Action: "second", Target: "split@1"}}
	r := applyTurn(t, &f, `"kind":"reading","observed":1`)
	v, _ := f.state.view()
	if len(v.live) != 2 || v.leader != "v1_1@1" || r.Trace.Assessment["amount@1"] != "conflict" {
		t.Fatal("soft conflict excluded a candidate")
	}
}

func TestResearchUpdateRevisions(t *testing.T) {
	f := nextCase(t)
	f.actions["first"] = contracts.ResearchAction{Kind: "refine"}
	f.actions["second"] = contracts.ResearchAction{Kind: "observe"}
	f.state.Menu = []cycleChoice{{Action: "first", Target: "amount@1"}}
	applyTurn(t, &f, `"kind":"candidates","candidates":[{"key":"child","parent":"amount@1","replaces":"amount@1","rule":"corrected","scope":"ordinary orders","assumptions":"","reserve":false,"predictions":{"boundary":{"value":1}}},{"key":"unknown","parent":"amount@1","rule":"open","assumptions":"","scope":"all","reserve":false,"predictions":{"boundary":{"unknown":"needs more"}}},{"key":"outside","parent":"amount@1","rule":"unrelated","assumptions":"","scope":"local","reserve":false,"predictions":{"boundary":{"outside":"inapplicable"}}}]`)
	if f.state.Incumbent != "amount@1" || f.state.Candidates[0].SupersededBy != "" {
		t.Fatal("premature replacement")
	}
	f.state.Menu = []cycleChoice{{Action: "second", Target: "boundary@1"}}
	r := applyTurn(t, &f, `"kind":"reading","observed":1`)
	v, _ := f.state.view()
	if !slices.Contains(v.live, "v1_1@2") || f.state.Candidates[0].SupersededBy != "v1_1@2" || r.Trace.Assessment["v1_2@1"] != "unknown" || r.Trace.Assessment["v1_3@1"] != "outside" {
		t.Fatal("inherited or missing evidence")
	}
	f.actions["again"] = contracts.ResearchAction{Kind: "reread"}
	f.state.Menu = []cycleChoice{{Action: "again", Target: "boundary@1"}}
	applyTurn(t, &f, `"kind":"reading","observed":0`)
	v, _ = f.state.view()
	if !slices.Contains(v.live, "amount@1") || f.state.Candidates[0].SupersededBy != "" {
		t.Fatal("correction lost parent")
	}
	f.state.Menu = []cycleChoice{{Action: "first", Target: "amount@1"}}
	applyTurn(t, &f, `"kind":"candidates","candidates":[{"key":"child","parent":"amount@1","rule":"fitted","scope":"all","assumptions":"","reserve":false,"predictions":{"boundary":{"value":0}}}]`)
	var table researchTable
	if !decodeResearch(f.state.Table, &table) || table.Checks[0].Predictions["v4_1"].Unknown == nil || f.state.Candidates[4].Local != "child" {
		t.Fatal("retrospective vote or name collision")
	}
}

func TestResearchSeedDeduplication(t *testing.T) {
	f := nextCase(t)
	var table researchTable
	if !decodeResearch(f.state.Table, &table) {
		t.Fatal("table")
	}
	table.Checks[0].Channel = "evidence"
	raw := tableJSON(t, table)
	f.state.Table = raw
	facts := [][]byte{answerFor(t, raw, "boundary", 0)}
	c, err := CompareResearch(raw, facts, facts)
	if err != nil {
		t.Fatal(err)
	}
	in := map[string]Input{"source": f.source, "tree": doc("application/json", string(raw)), "selection": doc("application/json", "{}"), "state": doc("application/json", string(tableJSON(t, f.state))), "comparison": doc("application/json", string(c))}
	b, err := SeedResearch(in, facts, facts)
	var s cycleState
	if err != nil || json.Unmarshal(b, &s) != nil || len(s.Observations) != 1 || s.Seed.Tree.Digest != contentdigest.Bytes(raw) {
		t.Fatal("duplicate reading", err)
	}
	if _, err = SeedResearch(in, facts, [][]byte{answerFor(t, raw, "boundary", 1)}); err == nil {
		t.Fatal("conflicting duplicate")
	}
	in["comparison"] = in["state"]
	if _, err = SeedResearch(in, facts, facts); err == nil {
		t.Fatal("stale comparison")
	}
}

func TestSharedResearchUpdateStartsWithoutRules(t *testing.T) {
	f := nextCase(t)
	file := func(name string) []byte {
		return contractstest.ReadFile(t, "api", "testdata", "research-cycle", name+".json")
	}
	f.source = doc("application/json", string(file("source")))
	f.state = cycleState{}
	if err := json.Unmarshal(file("state"), &f.state); err != nil {
		t.Fatal(err)
	}
	f.actions["second"] = contracts.ResearchAction{Kind: "discriminate"}
	const proposals = `"kind":"candidates","candidates":[{"key":"red","rule":"red","assumptions":"","scope":"all","reserve":false,"predictions":{}},{"key":"blue","rule":"blue","assumptions":"","scope":"all","reserve":false,"predictions":{}}],"checks":[{"id":"light","question":"Observed signal?","group":"sensor","channel":"evidence","outcomes":["red","blue","green"],"predictions":{"red":{"value":"red"},"blue":{"value":"blue"}}}]`
	in, w := updateCase(t, f, proposals)
	in["result"] = doc("application/json", string(bytes.Replace(in["result"].Data, []byte(`"evidence"`), []byte(`"fact"`), 1)))
	if _, err := UpdateResearch(in, w); err == nil {
		t.Fatal("proposal created a hard constraint")
	}
	applyTurn(t, &f, proposals)
	if d := f.run(t, "split_classes"); d.Target != "light@1" {
		t.Fatal("missing new check")
	}
	applyTurn(t, &f, `"kind":"reading","observed":"green"`)
	v, err := f.state.view()
	if err != nil || v.leader != "" || len(v.live) != 2 || len(f.state.Observations) != 1 {
		t.Fatal("invented a winner outside the pool", err)
	}
}

// A comparison can replay just selection. Only the policy which actually
// issued the action may bind the paid observation to its predecessor.
func TestResearchSelectionOnSameUpdatedState(t *testing.T) {
	f := nextCase(t)
	f.state = cycleState{Schema: "contractor.research.state.v1", Goal: "Explain the sequence", Source: f.source.Exact.Digest, Candidates: []cycleCandidate{}, Observations: []tableAnswer{}, History: []cycleRecord{}, Menu: []cycleChoice{{Action: "explore", Target: "pattern@1"}}}
	f.actions = map[string]contracts.ResearchAction{"explore": {Kind: "explore"}, "refine": {Kind: "refine"}, "observe": {Kind: "observe"}}
	applyTurn(t, &f, `"kind":"candidates","candidates":[
       {"key":"flat","rule":"zero","assumptions":"","scope":"all","reserve":false,"predictions":{}},
       {"key":"inc","rule":"index","assumptions":"","scope":"all","reserve":false,"predictions":{}}
    ],"checks":[
       {"id":"start","question":"First?","group":"stream","channel":"evidence","outcomes":[0,1],"predictions":{"flat":{"value":0},"inc":{"value":0}}},
       {"id":"next","question":"Second?","group":"stream","channel":"evidence","outcomes":[0,1],"predictions":{"flat":{"value":0},"inc":{"value":1}}}
    ]`)
	adaptive := f.run(t, "split_classes")
	simple := f
	simple.policy = contracts.ResearchPolicy{Strategy: "explore-verify@1", Mode: "choose", Cutoff: 1}
	ordered := simple.run(t, "phase_cutoff")
	if adaptive.State.Digest != ordered.State.Digest || adaptive.Menu != ordered.Menu || adaptive.Target != "next@1" || ordered.Target != "start@1" {
		t.Fatal("strategies must diverge on the same post-update snapshot")
	}
	in, w := updateCase(t, f, `"kind":"reading","observed":1`)
	w.Policy = simple.policy
	if _, err := UpdateResearch(in, w); err == nil {
		t.Fatal("applied a reading under the wrong policy")
	}
	applyTurn(t, &f, `"kind":"reading","observed":1`)
	if len(f.state.Observations) != 1 || f.state.Observations[0].ID != "next" {
		t.Fatal("replay introduced a reading")
	}
}
