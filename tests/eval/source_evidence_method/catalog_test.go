package sourceevidencemethod_test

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

func TestSourceEvidenceMethodPreservesContracts(t *testing.T) {
	_, file, _, _ := runtime.Caller(0)
	catalog, _, err := configload.LoadUnionReadOnly(catalogtest.WithHistory(t, filepath.Join(filepath.Dir(file), "../../../configs")), filepath.Join(t.TempDir(), "managed"))
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct{ name, old, next string }{
		{"source-checklist", "6", "7"},
		{"owasp-asvs-5-0-l1-source-pilot", "5", "6"},
		{"owasp-asvs-5-0-l1-source-review", "5", "6"},
		{"owasp-wstg-4-2-fast-source-review", "5", "6"},
		{"owasp-wstg-4-2-source-review", "5", "6"},
		{"owasp-top10-2025-source-risk", "5", "6"},
	} {
		t.Run(c.name, func(t *testing.T) {
			before, err := catalog.ResolveAuditProfile(context.Background(), c.name+"@"+c.old)
			if err != nil {
				t.Fatal(err)
			}
			after, err := catalog.ResolveAuditProfile(context.Background(), c.name+"@"+c.next)
			if err != nil {
				t.Fatal(err)
			}
			for name, binding := range after.Program.Workflows {
				binding.Ref = before.Program.Workflows[name].Ref
				after.Program.Workflows[name] = binding
			}
			if !reflect.DeepEqual(before.Program, after.Program) {
				t.Fatal("Profile coverage, inputs, batching, authority or bounds changed")
			}
			if len(before.Workflows) != len(after.Workflows) {
				t.Fatal("Added a Workflow role")
			}
			for role, next := range after.Workflows {
				old := before.Workflows[role]
				for name, stage := range next.Stages {
					priorStage := old.Stages[name]
					if !strings.HasSuffix(stage.Instructions.Text, priorStage.Instructions.Text) || !strings.Contains(stage.Instructions.Text, "After `read_audit_task`") || !strings.Contains(stage.Instructions.Text, "load `source-review-evidence`") {
						t.Fatal("Missing activation or replaced existing method")
					}
					for key, agent := range stage.Agents {
						prior := priorStage.Agents[key].Template
						current := agent.Template
						if current.Ref.Version != "6" || current.Instructions != stage.Instructions || len(current.Skills) != len(prior.Skills)+1 {
							t.Fatal("Wrong successor, instruction or Skill selection")
						}
						count := 0
						current.Skills = slices.DeleteFunc(append([]contracts.ArtifactRef(nil), current.Skills...), func(s contracts.ArtifactRef) bool {
							if s.Name != "source-review-evidence" {
								return false
							}
							if s.Namespace != "skills" || s.Revision != nil {
								t.Fatal("Skill does not use native owner selection")
							}
							count++
							return true
						})
						if count != 1 {
							t.Fatal("Expected exactly one added Skill")
						}
						current.Ref = prior.Ref
						current.Instructions = prior.Instructions
						if !reflect.DeepEqual(prior, current) {
							t.Fatal("Template tool, sandbox or other contract changed")
						}
						agent.Template = current
						stage.Agents[key] = agent
					}
					stage.Instructions = priorStage.Instructions
					next.Stages[name] = stage
				}
				next.Ref = old.Ref
				if !reflect.DeepEqual(old, next) {
					t.Fatal("Workflow policy, budget, workspace, documents or result assembly changed")
				}
			}
		})
	}
}
