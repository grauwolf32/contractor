package httpboundaryreview_test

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
	before, err := catalog.Workflow("findings-review@3")
	if err != nil {
		t.Fatal(err)
	}
	after, err := catalog.Workflow("findings-review@4")
	if err != nil {
		t.Fatal(err)
	}
	stage := after.Stages["analyze"]
	agent := stage.Agents["analyst"]
	old := before.Stages["analyze"].Agents["analyst"]
	if agent.Template.Ref.TemplateID != "findings_analyst" || agent.Template.Ref.Version != "3" {
		t.Fatal("successor did not select its immutable passive template")
	}
	if !strings.HasPrefix(agent.Template.Instructions.Text, old.Template.Instructions.Text) {
		t.Fatal("existing inventory, evidence, composition or reporting method changed")
	}
	if len(agent.Template.Skills) != len(old.Template.Skills)+1 {
		t.Fatal("unexpected Skill selection")
	}
	index := slices.IndexFunc(agent.Template.Skills, func(ref contracts.ArtifactRef) bool { return ref.Name == "http-boundary-review" })
	if index < 0 {
		t.Fatal("new logical Skill binding missing")
	}
	selected := agent.Template.Skills[index]
	if selected.Namespace != "skills" || selected.Revision != nil {
		t.Fatal("new logical Skill binding changed")
	}
	remaining := slices.Delete(slices.Clone(agent.Template.Skills), index, index+1)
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
		t.Fatal("tools, model policy, budgets, source/material roles, outputs or transitions changed")
	}
}

func TestNativePackageContainsOnlyTheReviewedPassiveTextResources(t *testing.T) {
	root := filepath.Join(configRoot(t), "skills/http-boundary-review")
	payload, pkg, err := agentskills.PackageDirectory(root)
	if err != nil {
		t.Fatal(err)
	}
	decoded, err := agentskills.Validate(payload, "http-boundary-review")
	if err != nil || decoded.Digest != pkg.Digest {
		t.Fatal("native package round trip failed", err)
	}
	paths := make([]string, 0, len(pkg.Resources))
	for _, resource := range pkg.Resources {
		paths = append(paths, resource.Path)
	}
	slices.Sort(paths)
	if !slices.Equal(paths, []string{"assets/license.txt", "assets/provenance.md", "references/cache-evidence.md", "references/parsing-evidence.md"}) {
		t.Fatal("unreviewed or executable Skill resource added", paths)
	}
}
