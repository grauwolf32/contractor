package resolved

import (
	"strings"
	"testing"
)

func TestResultGateExactJSON(t *testing.T) {
	gate := ResultGate{Field: "kind", Equals: "stop"}
	for _, c := range []struct {
		name, data   string
		match, valid bool
	}{
		{"stop", `{"kind":"stop"}`, true, true},
		{"continue", `{"kind":"observe"}`, false, true},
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
			match, err := gate.Matches([]byte(c.data))
			if (err == nil) != c.valid || match != c.match {
				t.Fatalf("match=%v err=%v", match, err)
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
