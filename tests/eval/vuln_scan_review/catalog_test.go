package vulnscanreview_test

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"slices"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/agentskills"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/configload"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/tests/internal/catalogtest"
)

func configRoot(t *testing.T) string {
	t.Helper()
	_, file, _, ok := runtime.Caller(0)
	if !ok {
		t.Fatal("source location unavailable")
	}
	return filepath.Join(filepath.Dir(file), "../../../configs")
}

type callerPair struct{ Before, After string }
type callerMatrix struct{ Templates, Workflows, Profiles []callerPair }

func matrix(t *testing.T) callerMatrix {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(fixtureRoot(t), "callers.json"))
	if err != nil {
		t.Fatal(err)
	}
	var m callerMatrix
	if err := json.Unmarshal(raw, &m); err != nil {
		t.Fatal(err)
	}
	if len(m.Templates) != 6 || len(m.Workflows) != 6 || len(m.Profiles) != 7 {
		t.Fatal("caller inventory changed")
	}
	return m
}

func compareWorkflow(t *testing.T, before, after resolved.ResolvedWorkflow, pairs []callerPair) {
	t.Helper()
	after = after.Clone()
	allowed := map[string]string{}
	for _, p := range pairs {
		allowed[p.Before] = p.After
	}
	for name, stage := range after.Stages {
		prior := before.Stages[name]
		for role, agent := range stage.Agents {
			old := prior.Agents[role].Template
			oldRef := old.Ref.TemplateID + "@" + old.Ref.Version
			if agent.Template.Ref.TemplateID+"@"+agent.Template.Ref.Version != allowed[oldRef] {
				t.Fatal("unexpected successor template")
			}
			want := slices.Clone(old.Skills)
			if old.Ref.TemplateID == "findings_analyst" {
				want = append(want, contracts.ArtifactRef{Namespace: "skills", Name: "vuln-scan-v2"})
			} else {
				for i := range want {
					if want[i].Name == "trace" {
						want[i].Name = "trace-evidence-v2"
					}
					if want[i].Name == "vuln-scan" {
						want[i].Name = "vuln-scan-v2"
					}
				}
				if agent.Template.Instructions != stage.Instructions {
					t.Fatal("source Stage and Worker instructions diverged")
				}
			}
			slices.SortFunc(want, func(a, b contracts.ArtifactRef) int {
				return strings.Compare(a.Namespace+"/"+a.Name, b.Namespace+"/"+b.Name)
			})
			if !reflect.DeepEqual(agent.Template.Skills, want) {
				t.Fatal("unexpected Skill authority/selection", agent.Template.Skills, want)
			}
			agent.Template.Ref = old.Ref
			agent.Template.Instructions = old.Instructions
			agent.Template.Skills = old.Skills
			stage.Agents[role] = agent
		}
		stage.Instructions = prior.Instructions
		after.Stages[name] = stage
	}
	after.Ref = before.Ref
	if !reflect.DeepEqual(before, after) {
		t.Fatal("non-Skill tools, model, input/output, authority, budgets or result contract changed")
	}
}

func TestAllSuccessorsPreserveNativeContracts(t *testing.T) {
	catalog, _, err := configload.LoadUnionReadOnly(catalogtest.WithHistory(t, configRoot(t)), filepath.Join(t.TempDir(), "managed"))
	if err != nil {
		t.Fatal(err)
	}
	m := matrix(t)
	for _, p := range m.Workflows {
		t.Run(p.After, func(t *testing.T) {
			before, err := catalog.Workflow(p.Before)
			if err != nil {
				t.Fatal(err)
			}
			after, err := catalog.Workflow(p.After)
			if err != nil {
				t.Fatal(err)
			}
			compareWorkflow(t, before, after, m.Templates)
		})
	}
	refs := map[string]string{}
	for _, p := range m.Workflows {
		refs[p.Before] = p.After
	}
	for _, p := range m.Profiles {
		t.Run(p.After, func(t *testing.T) {
			before, err := catalog.ResolveAuditProfile(t.Context(), p.Before)
			if err != nil {
				t.Fatal(err)
			}
			after, err := catalog.ResolveAuditProfile(t.Context(), p.After)
			if err != nil {
				t.Fatal(err)
			}
			for role, binding := range after.Program.Workflows {
				old := before.Program.Workflows[role]
				if binding.Ref != refs[old.Ref] {
					t.Fatal("unexpected profile Workflow binding")
				}
				binding.Ref = old.Ref
				after.Program.Workflows[role] = binding
			}
			if !reflect.DeepEqual(before.Program, after.Program) || len(before.Workflows) != len(after.Workflows) {
				t.Fatal("standard package, denominator, materials, budget or policy changed")
			}
			for role, next := range after.Workflows {
				compareWorkflow(t, before.Workflows[role], next, m.Templates)
			}
		})
	}
}

func TestNativeResourcesAndPreservedAnnotationSyntax(t *testing.T) {
	for _, c := range []struct {
		name string
		refs []string
	}{
		{"vuln-scan-v2", []string{"control-absence.md", "rendering-context.md", "dataflow-and-exposure.md", "import-export-integrity.md"}},
		{"trace-evidence-v2", []string{"annotations.md", "controls.md", "cwe-mapping.md", "finding-shapes.md", "frameworks.md", "sinks.md", "sources.md"}},
	} {
		t.Run(c.name, func(t *testing.T) {
			raw, pkg, err := agentskills.PackageDirectory(filepath.Join(configRoot(t), "skills", c.name))
			if err != nil {
				t.Fatal(err)
			}
			decoded, err := agentskills.Validate(raw, c.name)
			if err != nil || decoded.Digest != pkg.Digest {
				t.Fatal("native package mismatch", err)
			}
			want := []string{"assets/license.txt", "assets/provenance.md"}
			for _, p := range c.refs {
				want = append(want, "references/"+p)
			}
			var paths []string
			for _, r := range pkg.Resources {
				paths = append(paths, r.Path)
			}
			slices.Sort(paths)
			slices.Sort(want)
			if !slices.Equal(paths, want) {
				t.Fatal("unreviewed resource", paths)
			}
		})
	}
	old, err := os.ReadFile(filepath.Join(configRoot(t), "skills/trace-evidence/references/annotations.md"))
	if err != nil {
		t.Fatal(err)
	}
	next, err := os.ReadFile(filepath.Join(configRoot(t), "skills/trace-evidence-v2/references/annotations.md"))
	if err != nil || !bytes.Equal(old, next) {
		t.Fatal("native annotation instructions changed", err)
	}
}
