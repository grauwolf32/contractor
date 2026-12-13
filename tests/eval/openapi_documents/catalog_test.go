package openapidocuments_test

import (
	"context"
	"path/filepath"
	"reflect"
	"runtime"
	"slices"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/configload"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/tests/internal/catalogtest"
)

func TestOpenAPIDocumentsPreserveAuditContracts(t *testing.T) {
	_, file, _, _ := runtime.Caller(0)
	root := filepath.Join(filepath.Dir(file), "../../../configs")
	catalog, _, err := configload.LoadUnionReadOnly(catalogtest.WithHistory(t, root), filepath.Join(t.TempDir(), "managed"))
	if err != nil {
		t.Fatal(err)
	}
	for _, mode := range []string{"observe", "trace"} {
		t.Run(mode, func(t *testing.T) {
			before, err := catalog.ResolveAuditProfile(context.Background(), "openapi-operation-"+mode+"@2")
			if err != nil {
				t.Fatal(err)
			}
			after, err := catalog.ResolveAuditProfile(context.Background(), "openapi-operation-"+mode+"@3")
			if err != nil {
				t.Fatal(err)
			}
			for _, slot := range []string{"material", "materials"} {
				input, ok := after.Program.Inputs[slot]
				mapping := after.Program.Workflows["trace"].Inputs[slot]
				if !ok || input.Required || mapping.Source != "audit-input" || mapping.Name != slot {
					t.Fatal("Missing optional exact profile mapping")
				}
				if _, ok := after.Program.Workflows["prepare"].Inputs[slot]; ok {
					t.Fatal("Preparation received documents")
				}
				delete(after.Program.Inputs, slot)
				binding := after.Program.Workflows["trace"]
				delete(binding.Inputs, slot)
				after.Program.Workflows["trace"] = binding
			}
			binding := after.Program.Workflows["trace"]
			binding.Ref = before.Program.Workflows["trace"].Ref
			after.Program.Workflows["trace"] = binding
			if !reflect.DeepEqual(before.Program, after.Program) || !reflect.DeepEqual(before.Workflows["prepare"], after.Workflows["prepare"]) {
				t.Fatal("Preparation, operation bounds, policy, budget or profile behavior changed")
			}
			old := before.Workflows["trace"]
			next := after.Workflows["trace"]
			for _, slot := range []string{"material", "materials"} {
				input, ok := next.Inputs[slot]
				if !ok || input.Required || slot == "materials" && !input.MaterialSet {
					t.Fatal("Wrong Workflow document contract")
				}
				delete(next.Inputs, slot)
			}
			for name, stage := range next.Stages {
				original := old.Stages[name]
				for _, slot := range []string{"material", "materials"} {
					input, ok := stage.Context.Artifacts[slot]
					if !ok || input.Required || input.Namespace != "inputs" || input.Name != slot {
						t.Fatal("Wrong exact Stage binding")
					}
					delete(stage.Context.Artifacts, slot)
				}
				if !strings.HasSuffix(stage.Instructions.Text, original.Instructions.Text) {
					t.Fatal("Original Stage method changed")
				}
				for key, agent := range stage.Agents {
					prior := original.Agents[key].Template
					current := agent.Template
					if current.Ref.Version != "3" || current.Instructions != stage.Instructions || !strings.HasSuffix(current.Instructions.Text, prior.Instructions.Text) || len(current.Skills) == 0 {
						t.Fatal("Template identity, instruction or trace Skill changed")
					}
					added := 0
					current.Toolsets = slices.DeleteFunc(append([]contracts.ToolsetSelection(nil), current.Toolsets...), func(selection contracts.ToolsetSelection) bool {
						if selection.Ref.ToolsetID != "run-artifacts" {
							return false
						}
						if selection.Ref.Version != "1" || !reflect.DeepEqual(selection.Tools, []string{"read_artifact"}) {
							t.Fatal("Granted more than the one existing reader")
						}
						added++
						return true
					})
					if added != 1 {
						t.Fatal("Expected exactly one added Artifact reader selection")
					}
					current.Ref = prior.Ref
					current.Instructions = prior.Instructions
					if !reflect.DeepEqual(prior, current) {
						t.Fatal("Template changed beyond the declared reader and instructions")
					}
					agent.Template = current
					stage.Agents[key] = agent
				}
				stage.Instructions = original.Instructions
				next.Stages[name] = stage
			}
			next.Ref = old.Ref
			if !reflect.DeepEqual(old, next) {
				t.Fatal("Non-document Workflow or template contract changed")
			}
		})
	}
}
