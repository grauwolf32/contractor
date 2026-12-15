package main

import (
	"testing"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
)

// Exercise each input alternative against the same validation used for
// publication, including empty inputs, zero results and optional slots.
func TestCatalogBindings(t *testing.T) {
	list, err := catalog()
	if err != nil {
		t.Fatal(err)
	}
	for _, op := range list {
		t.Run(op.Ref, func(t *testing.T) {
			for _, inputs := range op.Inputs {
				args := map[string]contracts.ToolArgumentBinding{}
				stage := resolved.ResolvedStage{
					Objective: op.Purpose, Session: contracts.WorkerSessionIsolated,
					Operation: &resolved.ServerOperationConfig{Ref: op.Ref, Arguments: args},
					Context:   resolved.StageContext{Artifacts: map[string]resolved.ContextArtifact{}},
					Result:    resolved.StageResultContract{Artifacts: map[string]resolved.ArtifactSlot{}},
				}
				for _, arg := range op.Arguments {
					if !arg.Required {
						continue
					}
					args[arg.Name] = contracts.ToolArgumentBinding{Source: "parameter", Name: arg.Name}
					if op.Binding == "literal" {
						strategy := "adaptive"
						if op.Ref == contracts.ManifestCheck {
							strategy = "exact"
						}
						if op.Ref == contracts.SelectAction {
							strategy += "@1"
						}
						args[arg.Name] = contracts.ToolArgumentBinding{Source: "literal", Value: strategy}
					}
				}
				if op.Ref == contracts.HumanInputOperation {
					for k, v := range map[string]string{"question": "Format?", "options": "json,markdown,both", "timeout_seconds": "60"} {
						args[k] = contracts.ToolArgumentBinding{Source: "literal", Value: v}
					}
					stage.On.Succeeded = resolved.TransitionAction{Kind: resolved.TransitionNext, NextStage: "compare"}
					stage.On.Failed.Kind = resolved.TransitionFail
					stage.On.Interrupted.Kind = resolved.TransitionFail
				}
				if op.Ref == contracts.ParameterToArtifact {
					stage.On.Succeeded = resolved.TransitionAction{Kind: resolved.TransitionNext, NextStage: "select"}
				}
				for _, s := range inputs {
					name := s.Name
					if name == "*" {
						name = "source"
					}
					stage.Context.Artifacts[name] = resolved.ContextArtifact{Namespace: "inputs", Name: name, Required: s.Required}
				}
				for _, s := range op.Outputs {
					media := s.Types
					if op.Ref == contracts.ArtifactCopyOperation {
						media = []string{"text/plain"}
					}
					stage.Result.Artifacts[s.Name] = resolved.ArtifactSlot{Required: true, MediaTypes: media, From: &resolved.ArtifactBinding{Namespace: "handoff", Name: s.Name}}
				}
				check := func(want bool, change string) {
					t.Helper()
					if err := resolved.ValidateStageExecutor(stage); (err == nil) != want {
						t.Fatalf("%s, expected valid=%t, got %v", change, want, err)
					}
				}
				check(true, "all slots")
				for name, pin := range stage.Context.Artifacts {
					delete(stage.Context.Artifacts, name)
					binary := op.Ref == contracts.EvaluateRules && name == "vocabulary"
					check(!pin.Required || binary, "without input "+name)
					if binary {
						optional := pin
						optional.Required = false
						stage.Context.Artifacts[name] = optional
						check(false, "optional vocabulary")
					}
					stage.Context.Artifacts[name] = pin
				}
				for _, s := range op.Outputs {
					slot := stage.Result.Artifacts[s.Name]
					delete(stage.Result.Artifacts, s.Name)
					check(!s.Required, "without output "+s.Name)
					if s.Required {
						stage.Result.Artifacts[s.Name] = slot
					}
				}
				for name, arg := range args {
					delete(args, name)
					check(false, "without argument "+name)
					args[name] = arg
				}
			}
		})
	}
}
