package browser_stream_review_test

import (
	"path/filepath"
	"reflect"
	"runtime"
	"slices"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/agentskills"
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

func TestPassiveSuccessorPreservesAllNonSkillContracts(t *testing.T) {
	catalog, _, err := configload.LoadUnionReadOnly(catalogtest.WithHistory(t, configRoot(t)), filepath.Join(t.TempDir(), "managed"))
	if err != nil {
		t.Fatal(err)
	}
	before, err := catalog.Workflow("findings-review@5")
	if err != nil {
		t.Fatal(err)
	}
	after, err := catalog.Workflow("findings-review@6")
	if err != nil {
		t.Fatal(err)
	}
	stage := after.Stages["analyze"]
	agent := stage.Agents["analyst"]
	old := before.Stages["analyze"].Agents["analyst"]
	if agent.Template.Ref.TemplateID != "findings_analyst" || agent.Template.Ref.Version != "5" {
		t.Fatal("new immutable passive template not selected")
	}
	if !strings.HasPrefix(agent.Template.Instructions.Text, old.Template.Instructions.Text) {
		t.Fatal("predecessor inventory, evidence or reporting instructions changed")
	}
	if len(agent.Template.Skills) != len(old.Template.Skills)+2 {
		t.Fatal("unexpected Skill selection")
	}
	remaining := slices.Clone(agent.Template.Skills)
	for _, name := range []string{"browser-evidence-review", "websocket-sse-review"} {
		index := slices.IndexFunc(remaining, func(ref contracts.ArtifactRef) bool { return ref.Name == name })
		if index < 0 || remaining[index].Namespace != "skills" || remaining[index].Revision != nil {
			t.Fatalf("logical Skill binding missing: %s", name)
		}
		remaining = slices.Delete(remaining, index, index+1)
	}
	if !reflect.DeepEqual(remaining, old.Template.Skills) {
		t.Fatal("predecessor Skills changed")
	}
	agent.Template.Ref = old.Template.Ref
	agent.Template.Description = old.Template.Description
	agent.Template.Instructions = old.Template.Instructions
	agent.Template.Skills = old.Template.Skills
	stage.Agents["analyst"] = agent
	after.Stages["analyze"] = stage
	after.Ref = before.Ref
	if !reflect.DeepEqual(before, after) {
		t.Fatal("tools, model policy, budgets, materials, collection, outputs or transitions changed")
	}
}

func TestNativePackagesContainOnlyTheReviewedTextResources(t *testing.T) {
	for _, c := range []struct {
		name string
		refs []string
	}{
		{"browser-evidence-review", []string{"browser-context.md", "effects-and-captures.md"}},
		{"websocket-sse-review", []string{"websocket-messages.md", "sse-delivery.md"}},
	} {
		t.Run(c.name, func(t *testing.T) {
			payload, pkg, err := agentskills.PackageDirectory(filepath.Join(configRoot(t), "skills", c.name))
			if err != nil {
				t.Fatal(err)
			}
			decoded, err := agentskills.Validate(payload, c.name)
			if err != nil || decoded.Digest != pkg.Digest {
				t.Fatal("native package round trip failed", err)
			}
			expected := []string{"assets/license.txt", "assets/provenance.md"}
			for _, name := range c.refs {
				expected = append(expected, "references/"+name)
			}
			var paths []string
			for _, resource := range pkg.Resources {
				paths = append(paths, resource.Path)
			}
			slices.Sort(paths)
			slices.Sort(expected)
			if !slices.Equal(paths, expected) {
				t.Fatal("unreviewed or executable resource added", paths)
			}
		})
	}
}
