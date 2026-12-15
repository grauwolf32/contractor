package resolved

import (
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts"
)

func TestTransformStageRejectsWrongBindings(t *testing.T) {
	for ref, shape := range contracts.ArtifactTransforms() {
		t.Run(ref, func(t *testing.T) {
			stage := ResolvedStage{
				Objective: "Test transformation", Session: contracts.WorkerSessionIsolated,
				Operation: &ServerOperationConfig{Ref: ref, Arguments: map[string]contracts.ToolArgumentBinding{}},
				Context:   StageContext{Artifacts: map[string]ContextArtifact{}},
				Result:    StageResultContract{Artifacts: map[string]ArtifactSlot{}},
			}
			if ref == contracts.DocumentApply || ref == contracts.DocumentRebase {
				for _, name := range []string{"source_run", "source_output", "source_revision", "base_input"} {
					stage.Operation.Arguments[name] = contracts.ToolArgumentBinding{Source: "parameter", Name: name}
				}
			}
			if ref == contracts.SelectAction {
				stage.Operation.Arguments["strategy"] = contracts.ToolArgumentBinding{Source: "literal", Value: "adaptive@1"}
			}
			if ref == contracts.SelectCheck {
				stage.Operation.Arguments["strategy"] = contracts.ToolArgumentBinding{Source: "literal", Value: "adaptive"}
			}
			for key := range shape.Inputs {
				if ref == contracts.ComparePredictions && key == "state" {
					continue
				}
				if ref == contracts.ApplyActionResult && (key == "tree" || key == "selection" || key == "comparison") {
					continue
				}
				stage.Context.Artifacts[key] = ContextArtifact{Namespace: "inputs", Name: key, Required: true}
			}
			if ref == contracts.ManifestCheck {
				stage.Operation.Arguments["mode"] = contracts.ToolArgumentBinding{Source: "literal", Value: "exact"}
				stage.Context.Artifacts["manifest"] = ContextArtifact{Namespace: "inputs", Name: "manifest", Required: true}
			}
			if shape.Inputs == nil {
				stage.Context.Artifacts["source"] = ContextArtifact{Namespace: "inputs", Name: "source", Required: true}
			}
			for key, media := range shape.Outputs {
				stage.Result.Artifacts[key] = ArtifactSlot{From: &ArtifactBinding{Namespace: "transformed", Name: key}, MediaTypes: media, Required: true}
			}
			if ref == contracts.ParameterToArtifact {
				stage.Operation.Arguments["collected"] = contracts.ToolArgumentBinding{Source: "parameter", Name: "collected"}
				stage.Result.Artifacts["collected"].From.Namespace = "handoff"
				stage.On.Succeeded = TransitionAction{Kind: TransitionNext, NextStage: "select"}
			}
			if err := ValidateStageExecutor(stage); err != nil {
				t.Fatal(err)
			}
			if ref == contracts.SelectCheck {
				good := stage.Operation.Arguments["strategy"]
				delete(stage.Operation.Arguments, "strategy")
				if ValidateStageExecutor(stage) == nil {
					t.Fatal("missing strategy")
				}
				for _, bad := range []contracts.ToolArgumentBinding{
					{Source: "literal", Value: "naive"}, {Source: "literal", Value: true}, {Source: "parameter", Name: "strategy"},
				} {
					stage.Operation.Arguments["strategy"] = bad
					if ValidateStageExecutor(stage) == nil {
						t.Fatal("unbound selection", bad)
					}
				}
				stage.Operation.Arguments["strategy"] = good
			}
			for key, slot := range stage.Result.Artifacts {
				wrong := slot
				for _, media := range [][]string{nil, {"*/*"}, {"application/octet-stream"}, {slot.MediaTypes[0], slot.MediaTypes[0]}} {
					wrong.MediaTypes = media
					stage.Result.Artifacts[key] = wrong
					if ValidateStageExecutor(stage) == nil {
						t.Fatalf("accepted wrong result media %v for %s", media, key)
					}
				}
				if len(slot.MediaTypes) > 1 {
					wrong.MediaTypes = slot.MediaTypes[1:2]
					stage.Result.Artifacts[key] = wrong
					if err := ValidateStageExecutor(stage); err != nil {
						t.Fatalf("rejected supported subset: %v", err)
					}
				}
				wrong = slot
				wrong.From = &ArtifactBinding{Namespace: "outputs", Name: key}
				stage.Result.Artifacts[key] = wrong
				if ValidateStageExecutor(stage) == nil {
					t.Fatal("accepted reserved output", key)
				}
				stage.Result.Artifacts[key] = slot
			}
			if ref == contracts.ResolveObservations || ref == contracts.ComparePredictions || ref == contracts.RegistrySnapshot {
				pin := stage.Context.Artifacts["selection"]
				changed := pin
				changed.Namespace = "writer"
				stage.Context.Artifacts["selection"] = changed
				if ValidateStageExecutor(stage) == nil {
					t.Fatal("accepted a Worker selection as Project authority")
				}
				stage.Context.Artifacts["selection"] = pin
			}
			if ref == contracts.ComparePredictions {
				original := stage.Context.Artifacts
				single := ContextArtifact{Namespace: "inputs", Name: "state", Required: true}
				stage.Context.Artifacts = map[string]ContextArtifact{"state": single}
				if err := ValidateStageExecutor(stage); err != nil {
					t.Fatal(err)
				}
				for _, other := range []string{"tree", "selection"} {
					stage.Context.Artifacts[other] = original[other]
					if ValidateStageExecutor(stage) == nil {
						t.Fatal("mixed review and registry bindings")
					}
					delete(stage.Context.Artifacts, other)
					partial := stage
					partial.Context.Artifacts = map[string]ContextArtifact{other: original[other]}
					if ValidateStageExecutor(partial) == nil {
						t.Fatal("partial registry selection")
					}
				}
				stage.Context.Artifacts = original
			}
			for key, input := range stage.Context.Artifacts {
				if shape.Inputs != nil && !shape.Inputs[key] {
					continue
				}
				if ref == contracts.ManifestCheck {
					optional := input
					optional.Required = false
					stage.Context.Artifacts[key] = optional
					if ValidateStageExecutor(stage) == nil {
						t.Fatal("accepted optional input", key)
					}
				}
				delete(stage.Context.Artifacts, key)
				if ValidateStageExecutor(stage) == nil {
					t.Fatal("accepted missing required input", key)
				}
				stage.Context.Artifacts[key] = input
			}
			stage.Operation.Arguments["extra"] = contracts.ToolArgumentBinding{Source: "literal", Value: "text"}
			if ValidateStageExecutor(stage) == nil {
				t.Fatal("accepted undeclared argument")
			}
		})
	}
}

func TestTransformStageRejectsWrongBindingsAfterResearchInput(t *testing.T) {
	w := ResolvedWorkflow{EntryStage: "handoff", Stages: map[string]ResolvedStage{
		"handoff": {Operation: &ServerOperationConfig{Ref: contracts.ParameterToArtifact, Arguments: map[string]contracts.ToolArgumentBinding{"collected": {Source: "parameter", Name: "payload"}}}},
	}}
	args := map[string]contracts.ToolArgumentBinding{"alias": {Source: "parameter", Name: "payload"}}
	operation := ResolvedStage{Operation: &ServerOperationConfig{Ref: contracts.DocumentApply, Arguments: args}}
	worker := ResolvedStage{Agents: map[string]ResolvedAgentBinding{
		"tool": {Template: contracts.ResolvedAgentTemplate{Execution: &contracts.ToolExecutionConfig{Arguments: args}}},
	}}
	for _, stage := range []ResolvedStage{operation, worker} {
		if validateResearchHandoff(w, "later", stage) == nil {
			t.Fatal("reused the raw parameter downstream")
		}
		args["alias"] = contracts.ToolArgumentBinding{Source: "artifact", Name: "collected"}
		if err := validateResearchHandoff(w, "later", stage); err != nil {
			t.Fatal(err)
		}
		args["alias"] = contracts.ToolArgumentBinding{Source: "parameter", Name: "payload"}
		if err := validateResearchHandoff(ResolvedWorkflow{}, "ordinary", stage); err != nil {
			t.Fatal("changed the parameter contract outside research-input", err)
		}
	}
}

func TestManifestCheckPolicies(t *testing.T) {
	for _, tc := range []struct {
		mode            string
		optional, valid bool
	}{
		{"subset", false, true}, {"subset", true, true}, {"exact", false, true}, {"exact", true, false}, {"other", false, false},
	} {
		stage := ResolvedStage{
			Session: contracts.WorkerSessionIsolated, Objective: "Verify",
			Operation: &ServerOperationConfig{Ref: contracts.ManifestCheck, Arguments: map[string]contracts.ToolArgumentBinding{"mode": {Source: "literal", Value: tc.mode}}},
			Context: StageContext{Artifacts: map[string]ContextArtifact{
				"manifest": {Required: !tc.optional, Namespace: "inputs", Name: "manifest"},
				"chapter":  {Required: true, Namespace: "inputs", Name: "chapter"},
			}},
			Result: StageResultContract{Artifacts: map[string]ArtifactSlot{"report": {Required: true, MediaTypes: []string{"application/json"}, From: &ArtifactBinding{"verify", "report"}}}},
		}
		if err := ValidateStageExecutor(stage); (err == nil) != tc.valid {
			t.Fatalf("%+v: %v", tc, err)
		}
		stage.Operation.Arguments["mode"] = contracts.ToolArgumentBinding{Source: "parameter", Name: "mode"}
		if ValidateStageExecutor(stage) == nil {
			t.Fatal("untrusted mode")
		}
	}
}
