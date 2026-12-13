package auditprograms

import (
	"context"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"testing"

	"github.com/grauwolf32/contractor/internal/auditdomain"
	"github.com/grauwolf32/contractor/internal/auditstandards"
	"github.com/grauwolf32/contractor/internal/config/auditprofile"
	"github.com/grauwolf32/contractor/internal/configload"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/tests/internal/catalogtest"
)

func TestSourceStandardDocumentsKeepExactContracts(t *testing.T) {
	catalog, _, err := configload.LoadUnionReadOnly(catalogtest.WithHistory(t, configRoot()), filepath.Join(t.TempDir(), "managed"))
	if err != nil {
		t.Fatal(err)
	}
	instruction, err := os.ReadFile(filepath.Join(configRoot(), "instructions/audit-source-standards-worker-v5.md"))
	if err != nil {
		t.Fatal(err)
	}
	for name, count := range map[string]int{
		"owasp-asvs-5-0-l1-source-pilot": 5, "owasp-asvs-5-0-l1-source-review": 70,
		"owasp-wstg-4-2-source-review": 94, "owasp-wstg-4-2-fast-source-review": 16,
		"owasp-top10-2025-source-risk": 10,
	} {
		t.Run(name, func(t *testing.T) {
			before, err := catalog.ResolveAuditProfile(context.Background(), name+"@4")
			if err != nil {
				t.Fatal(err)
			}
			after, err := catalog.ResolveAuditProfile(context.Background(), name+"@5")
			if err != nil {
				t.Fatal(err)
			}
			workflow := after.Workflows["check"]
			if _, err := auditprofile.ResolveCompletionTarget(workflow, after.Program.Workflows["check"]); err != nil {
				t.Fatal(err)
			}
			stage := workflow.Stages["check"]
			if !workflow.Inputs["materials"].MaterialSet {
				t.Fatal("Material set bypasses common preparation")
			}
			for _, slot := range []string{"material", "materials"} {
				input, ok := after.Program.Inputs[slot]
				if !ok || input.Required {
					t.Fatalf("%s is not optional", slot)
				}
				mapping := after.Program.Workflows["check"].Inputs[slot]
				if mapping.Source != "audit-input" || mapping.Name != slot {
					t.Fatal("Missing exact Audit input mapping")
				}
				if workflow.Inputs[slot].Required || stage.Context.Artifacts[slot].Required || stage.Context.Artifacts[slot].Namespace != "inputs" || stage.Context.Artifacts[slot].Name != slot {
					t.Fatal("Missing optional Stage binding")
				}
				delete(after.Program.Inputs, slot)
				delete(after.Program.Workflows["check"].Inputs, slot)
				delete(workflow.Inputs, slot)
				delete(stage.Context.Artifacts, slot)
			}
			binding := after.Program.Workflows["check"]
			binding.Ref = before.Program.Workflows["check"].Ref
			after.Program.Workflows["check"] = binding
			if !reflect.DeepEqual(before.Program, after.Program) {
				t.Fatal("Standard membership, limits, passive policy or source-only contract changed")
			}
			source := before.Program.SeedSource
			_, pkg, err := auditstandards.PackageDirectory(filepath.Join(configRoot(), "audit-standards", source.Standard.Scheme+"-"+source.Standard.Version))
			if err != nil {
				t.Fatal(err)
			}
			plan, err := auditdomain.StandardAssertions(*pkg, *source)
			if err != nil || len(plan.Hypotheses) != count {
				t.Fatalf("Fixed denominator changed: %d / %d (%v)", len(plan.Hypotheses), count, err)
			}
			previous := before.Workflows["check"]
			for alias, agent := range stage.Agents {
				old := previous.Stages["check"].Agents[alias]
				if agent.Template.Instructions.Text != string(instruction) || stage.Instructions.Text != string(instruction) {
					t.Fatal("Shared document method not selected by both instruction surfaces")
				}
				readers := 0
				agent.Template.Toolsets = slices.DeleteFunc(agent.Template.Toolsets, func(s contracts.ToolsetSelection) bool {
					if s.Ref.ToolsetID != "run-artifacts" {
						return false
					}
					if s.Ref.Version != "1" || !reflect.DeepEqual(s.Tools, []string{"read_artifact"}) {
						t.Fatal("Unexpected Artifact authority")
					}
					readers++
					return true
				})
				if readers != 1 {
					t.Fatal("Document reader missing or repeated")
				}
				agent.Template.Ref = old.Template.Ref
				agent.Template.Instructions = old.Template.Instructions
				if !reflect.DeepEqual(agent, old) {
					t.Fatal("Template gained unrelated behavior or lost existing tools/Skills")
				}
				stage.Agents[alias] = agent
			}
			stage.Instructions = previous.Stages["check"].Instructions
			workflow.Ref = previous.Ref
			workflow.Stages["check"] = stage
			if !reflect.DeepEqual(workflow, previous) {
				t.Fatal("Workflow changed source workspace, model budgets, completion, deadlines or transitions")
			}
		})
	}
}
