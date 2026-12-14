package resolved

import (
	"strings"
	"testing"
)

func TestResultGateExactJSON(t *testing.T) {
	gate := ResultGate{Field: "kind", Equals: "stop", NextStage: "stopped"}
	for _, c := range []struct {
		name, data   string
		match, valid bool
	}{
		{"stop", `{"kind":"stop"}`, true, true},
		{"continue", `{"kind":"observe"}`, false, true},
		{"unpaired-high", `{"kind":"\ud800"}`, false, false},
		{"unpaired-low", `{"kind":"\udfff"}`, false, false},
		{"pair", `{"kind":"\ud83d\uded1"}`, false, true},
		{"valid-replacement", `{"kind":"�"}`, false, true},
		{"missing", `{}`, false, false},
		{"null", `{"kind":null}`, false, false},
		{"number", `{"kind":1}`, false, false},
		{"array", `[]`, false, false},
		{"duplicate", `{"kind":"stop","kind":"observe"}`, false, false},
		{"extra-json", `{"kind":"stop"}{}`, false, false},
		{"max", `{"kind":"stop"}` + strings.Repeat(" ", MaxResultGateBytes-len(`{"kind":"stop"}`)), true, true},
		{"over", `{"kind":"stop"}` + strings.Repeat(" ", MaxResultGateBytes), false, false},
		{"invalid-utf8", "{\"kind\":\"\xff\"}", false, false},
	} {
		t.Run(c.name, func(t *testing.T) {
			stage := ResolvedStage{ResultGate: &gate, On: StageTransitions{Succeeded: TransitionAction{Kind: TransitionNext, NextStage: "continue"}}}
			next, err := stage.SelectNext([]byte(c.data))
			want := ""
			if c.match {
				want = "stopped"
			} else if c.valid {
				want = "continue"
			}
			if (err == nil) != c.valid || next != want {
				t.Fatalf("next=%q want=%q err=%v", next, want, err)
			}
		})
	}
}

func TestResultGateComparisonCountsUTF8Bytes(t *testing.T) {
	stage := ResolvedStage{Result: StageResultContract{Artifacts: map[string]ArtifactSlot{"state": {Required: true, MediaTypes: []string{"application/json"}}}}, On: StageTransitions{Succeeded: TransitionAction{Kind: TransitionNext, NextStage: "continue"}}}
	for _, char := range []string{"a", "é", "€", "🛑"} {
		exact := strings.Repeat(char, MaxResultGateEqualsBytes/len(char)) + strings.Repeat("a", MaxResultGateEqualsBytes%len(char))
		stage.ResultGate = &ResultGate{Artifact: "state", Field: "kind", Equals: exact, NextStage: "stop"}
		if err := validateResultGate(stage); err != nil {
			t.Fatal(err)
		}
		stage.ResultGate.Equals += "a"
		if validateResultGate(stage) == nil {
			t.Fatal("overlong UTF-8 comparison accepted")
		}
	}
}

func TestWorkflowCallClosedResultTargets(t *testing.T) {
	stage := ResolvedStage{ActionGate: &ActionGate{Field: "action", Choices: map[string]ActionTarget{
		"summary": {NextStage: "r1_summary_start"},
		"reread":  {NextStage: "r1_reread_start"},
	}}}
	for _, tc := range []struct{ name, data, want string }{
		{"first", `{"action":"summary","other":"reread"}`, "r1_summary_start"},
		{"second", `{"action":"reread"}`, "r1_reread_start"},
		{"unpaired", `{"action":"summary","other":"\ud800"}`, ""},
		{"unknown", `{"action":"other"}`, ""},
		{"direct-stage", `{"action":"r1_summary_start"}`, ""},
		{"ref", `{"action":"summary@1"}`, ""},
		{"empty", `{"action":""}`, ""},
		{"padded", `{"action":"summary "}`, ""},
		{"case", `{"action":"Summary"}`, ""},
		{"missing", `{"decision":{"action":"summary"}}`, ""},
		{"invalid-type", `{"action":false}`, ""},
		{"duplicate", `{"action":"summary","act\u0069on":"reread"}`, ""},
		{"duplicate-nested", `{"action":"summary","facts":{"x":1,"x":1}}`, ""},
		{"trailing", `{"action":"summary"} null`, ""},
		{"oversize", `{"action":"summary"}` + strings.Repeat(" ", MaxResultGateBytes), ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := stage.SelectNext([]byte(tc.data))
			if got != tc.want || (err != nil) != (tc.want == "") {
				t.Fatalf("got %q, err=%v, want %q", got, err, tc.want)
			}
		})
	}
}

func TestResultGateNeverReturnsAnEmptyTarget(t *testing.T) {
	stage := ResolvedStage{ResultGate: &ResultGate{Field: "kind", Equals: "stop"}}
	for _, data := range []string{`{"kind":"stop"}`, `{"kind":"continue"}`} {
		if _, err := stage.SelectNext([]byte(data)); err == nil {
			t.Fatalf("missing transition accepted for %s", data)
		}
	}
}
