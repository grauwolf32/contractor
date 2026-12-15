package config

import (
	"encoding/json"
	"maps"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
)

func TestSharedActionSelection(t *testing.T) {
	root := copyCoreFixture(t, "workflow-actions")
	catalog, err := LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed"))
	if err != nil {
		t.Fatal(err)
	}
	w, err := catalog.Workflow("action_caller@1")
	if err != nil {
		t.Fatal(err)
	}
	data, err := resolved.EncodeResolvedWorkflowSnapshot(w)
	if err != nil {
		t.Fatal(err)
	}
	restored, err := resolved.DecodeResolvedWorkflowSnapshot(data)
	if err != nil {
		t.Fatal(err)
	}
	s := restored.Stages["route"]
	var menu contracts.ActionMenu
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "workflow-action-menu.json"), &menu); err != nil {
		t.Fatal(err)
	}
	menu.AllowStop = false
	if !reflect.DeepEqual(&menu, s.ActionGate.Menu) {
		t.Fatal("menu differs from shared fixture")
	}
	parent := map[string]string{"locale": "private-locale", "goal": "private"}
	verbatim := `{"schema":"contractor.call-decision.v1","producer":"p","kind":"execute","action":"verbatim","arguments":{}}`
	keep, err := s.SelectDecision([]byte(verbatim), "p", parent)
	if err != nil || len(keep.Parameters) != 0 || keep.Next != "execute_c3_preserve" {
		t.Fatalf("empty selection=%+v err=%v", keep, err)
	}
	if op := restored.Stages[keep.Next].Operation; op == nil || op.Ref != contracts.ArtifactCopyOperation {
		t.Fatal("expected pinned Server operation after handoff")
	}
	if _, err := s.SelectDecision([]byte(strings.Replace(verbatim, "{}", `{"source":"other"}`, 1)), "p", parent); err == nil {
		t.Fatal("model cannot change a pinned operation input")
	}
	good := `{"schema":"contractor.call-decision.v1","producer":"p","kind":"execute","action":"explain","arguments":{"audience":"editor","focus":"Цены"}}`
	r, err := s.SelectDecision([]byte(good), "p", parent)
	if err != nil || r.Next != "execute_c1_explain" || !maps.Equal(r.Parameters, map[string]string{"audience": "editor", "focus": "Цены", "language": "private-locale", "style": "private-style"}) {
		t.Fatalf("selection=%+v err=%v", r, err)
	}
	for _, test := range [][2]string{
		{"editor", "other"},
		{"Цены", "123456"},
		{`"Цены"`, "null"},
		{`"Цены"`, "1"},
		{`"Цены"`, `"\ud800"`},
		{"focus", "language"},
		{"focus", "audience"},
		{"audience", "target"},
		{"execute", "stop"},
		{"explain", "unknown"},
		{"v1", "v2"},
		{`"p"`, `"q"`},
		{`"producer"`, `"ref":"x","producer"`},
	} {
		if _, err := s.SelectDecision([]byte(strings.Replace(good, test[0], test[1], 1)), "p", parent); err == nil {
			t.Errorf("accepted %v", test)
		}
	}
	if err := restored.ValidateParameterValues(map[string]string{"locale": "wrong"}); err == nil {
		t.Fatal("invalid fixed parameter accepted")
	}
	clone := restored.Clone()
	clone.Stages["route"].ActionGate.Menu.Actions["explain"].Fields["audience"].Enum[0] = "changed"
	if err := resolved.ValidateWorkflowGraph(clone); err == nil {
		t.Fatal("mismatched menu accepted")
	}
	if !reflect.DeepEqual(&menu, s.ActionGate.Menu) {
		t.Fatal("shared mutable menu")
	}
}

func TestActionDeclarationRejectsInvalidAlternatives(t *testing.T) {
	root := copyCoreFixture(t, "workflow-actions")
	body := string(readFile(t, filepath.Join(root, "workflows/action_caller.yaml")))
	path := filepath.Join(root, "workflows/action_caller.yaml")
	for _, tc := range [][2]string{
		{"visibleParameters: [goal]", "visibleParameters: [absent]"},
		{"visibleParameters: [goal]", "visibleParameters: [goal, goal]"},
		{"visibleParameters: [goal]", ""},
		{"agent: note_editor@1", "agent: missing@1"},
		{"notes: catalog", "notes: absent"},
		{"name: locale", "name: absent"},
		{"value: private-style", "value: true"},
		{"source: decision", "source: decision, name: goal"},
		{"audience: {source: decision}", ""},
		{"maxLength: 160", "maxLength: 0"},
		{"arguments: {field: arguments}", "arguments: {field: payload}"},
		{"summarize:", "stop:"},
		{"agent: note_editor@1", "agent: note_editor@1, workflow: explain_document@1"},
	} {
		mutated := strings.Replace(body, tc[0], tc[1], 1)
		if mutated == body {
			t.Fatal("missing mutation")
		}
		writeFile(t, path, []byte(mutated))
		if _, err := LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed")); err == nil {
			t.Errorf("accepted %v", tc)
		}
	}
}

func TestActionBoundaries(t *testing.T) {
	target := resolved.ActionTarget{Parameters: map[string]resolved.ActionBinding{
		"p": {Source: "parameter", Name: "fixed", Slot: resolved.ParameterSlot{Required: true}},
		"x": {Source: "decision", Slot: resolved.ParameterSlot{Required: true, Description: "letter", Enum: []string{"Я"}}},
	}}
	values := map[string]string{"fixed": strings.Repeat("x", contracts.MaxActionBytes-4)}
	if n, err := target.ArgumentBudget(values); err != nil || n != 3 {
		t.Fatalf("budget %d %v", n, err)
	}
	if _, err := target.Bind(values, map[string]string{"x": "Я"}); err != nil {
		t.Fatal(err)
	}
	values["fixed"] += "x"
	if _, err := target.ArgumentBudget(values); err == nil {
		t.Fatal("impossible action admitted")
	}
	if _, err := target.Bind(values, map[string]string{"x": "Я"}); err == nil {
		t.Fatal("oversized decision accepted")
	}
}

func TestActionStopRequiresExactVariant(t *testing.T) {
	s := resolved.ResolvedStage{ActionGate: &resolved.ActionGate{Menu: &contracts.ActionMenu{AllowStop: true}},
		ResultGate: &resolved.ResultGate{Field: "kind", Equals: "stop", NextStage: "exit"}}
	raw := `{"schema":"contractor.call-decision.v1","producer":"p","kind":"stop"}`
	choice, err := s.SelectDecision([]byte(raw), "p", nil)
	if err != nil || choice.Next != "exit" || choice.Alias != "" {
		t.Fatal("valid stop rejected")
	}
	for _, extra := range []string{`"action":""`, `"arguments":{}`, `"action":null`, `"kind":"stop"`} {
		if _, err := s.SelectDecision([]byte(raw[:len(raw)-1]+","+extra+"}"), "p", nil); err == nil {
			t.Errorf("accepted stop with %s", extra)
		}
	}
	s.ActionGate.Menu.AllowStop = false
	if _, err := s.SelectDecision([]byte(raw), "p", nil); err == nil {
		t.Fatal("undeclared stop")
	}
}

func TestActionMenuCardinality(t *testing.T) {
	template := contracts.ResolvedAgentTemplate{
		Runtime:  contracts.WorkerRuntimeRef{RuntimeID: "adk", Version: "1"},
		Toolsets: []contracts.ToolsetSelection{{Ref: contracts.ToolsetRef{ToolsetID: "action-selection", Version: "1"}, Tools: []string{"select_action"}}},
	}
	menu := &contracts.ActionMenu{Actions: map[string]contracts.ActionSpec{}}
	for i := range contracts.MaxActions {
		a := contracts.ActionSpec{MaxArgumentBytes: contracts.MaxActionBytes, Description: "action", Fields: map[string]contracts.ActionParameter{}}
		for j := range contracts.MaxActions {
			a.Fields[strings.Repeat("x", j+1)] = contracts.ActionParameter{Required: true, Description: "field", MaxLength: 5}
		}
		menu.Actions[strings.Repeat("a", i+1)] = a
	}
	if err := menu.Validate(template); err != nil {
		t.Fatal(err)
	}
	clone := menu.Clone()
	clone.Actions["extra"] = menu.Actions["a"]
	if clone.Validate(template) == nil {
		t.Fatal("ninth choice accepted")
	}
	clone = menu.Clone()
	clone.Actions["a"].Fields["extra"] = contracts.ActionParameter{Description: "field", MaxLength: 5}
	if clone.Validate(template) == nil {
		t.Fatal("ninth argument accepted")
	}
	for _, a := range menu.Actions {
		for k, v := range a.Fields {
			v.Description = strings.Repeat("€", 256)
			a.Fields[k] = v
		}
	}
	if menu.Validate(template) == nil {
		t.Fatal("oversized encoded menu accepted")
	}
}

func TestSharedActionReaders(t *testing.T) {
	var cases []struct {
		Toolset string
		Tools   []string
		Allowed bool
	}
	var menu contracts.ActionMenu
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "workflow-action-menu.json"), &menu); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "workflow-action-readers.json"), &cases); err != nil {
		t.Fatal(err)
	}
	for _, tc := range cases {
		template := contracts.ResolvedAgentTemplate{
			Runtime: contracts.WorkerRuntimeRef{RuntimeID: "adk", Version: "1"},
			Toolsets: []contracts.ToolsetSelection{
				{Ref: contracts.ToolsetRef{ToolsetID: tc.Toolset, Version: "1"}, Tools: tc.Tools},
				{Ref: contracts.ToolsetRef{ToolsetID: "action-selection", Version: "1"}, Tools: []string{"select_action"}},
			},
		}
		if err := menu.Validate(template); (err == nil) != tc.Allowed {
			t.Fatalf("%v: %v", tc, err)
		}
	}
}
