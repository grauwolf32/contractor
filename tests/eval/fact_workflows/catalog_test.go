package factworkflows_test

import (
	"crypto/sha256"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/config"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/configload"
	"github.com/grauwolf32/contractor/internal/configload/configloadtest"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
	"github.com/grauwolf32/contractor/tests/internal/catalogtest"
)

type upgrade struct {
	Old            string `json:"old"`
	New            string `json:"new"`
	OldFile        string `json:"old_file"`
	NewFile        string `json:"new_file"`
	OldInstruction string `json:"old_instruction,omitempty"`
	NewInstruction string `json:"new_instruction,omitempty"`
}

type upgradeManifest struct {
	Schema              string            `json:"schema"`
	Base                string            `json:"base"`
	Templates           []upgrade         `json:"templates"`
	Workflows           []upgrade         `json:"workflows"`
	Profiles            []upgrade         `json:"profiles"`
	Originals           map[string]string `json:"originals"`
	PreviousLockEntries map[string]string `json:"previous_lock_entries"`
}

func load(t *testing.T) (string, upgradeManifest, *config.Snapshot) {
	t.Helper()
	_, source, _, _ := runtime.Caller(0)
	root := filepath.Dir(catalogtest.WithHistory(t, filepath.Join(filepath.Dir(source), "../../../configs")))
	data, err := os.ReadFile(filepath.Join(filepath.Dir(source), "testdata/upgrades.json"))
	if err != nil {
		t.Fatal(err)
	}
	var manifest upgradeManifest
	if err := strictjson.Decode(data, &manifest); err != nil {
		t.Fatal(err)
	}
	if manifest.Schema != "contractor.fact-guidance-upgrades/v1" || len(manifest.Templates) != 11 || len(manifest.Workflows) != 16 || len(manifest.Profiles) != 13 {
		t.Fatal("the reviewed upgrade must cover eleven templates, sixteen Workflows and thirteen callers")
	}
	snapshot, _, err := configload.LoadUnionReadOnly(filepath.Join(root, "configs"), filepath.Join(t.TempDir(), "managed"))
	if err != nil {
		t.Fatal(err)
	}
	return root, manifest, snapshot
}

func selector(ref contracts.AgentTemplateRef) string { return ref.TemplateID + "@" + ref.Version }

// stripCommonFactGuidance preserves every role-specific byte before and after
// the reviewed common instruction boundary, including Audit item/result rules.
func stripCommonFactGuidance(t *testing.T, text string) string {
	t.Helper()
	const start = "During investigation, use `fact`"
	const end = "security problems through `finding` when that tool is selected."
	first := strings.Index(text, start)
	last := strings.Index(text, end)
	if first < 0 || last < first || strings.Count(text, start) != 1 || strings.Count(text, end) != 1 {
		t.Fatal("missing or ambiguous Fact instruction boundary")
	}
	return text[:first] + text[last+len(end):]
}

func restoreWorkflow(t *testing.T, before, after resolved.ResolvedWorkflow, upgraded map[string]string, instructions map[string]string) resolved.ResolvedWorkflow {
	t.Helper()
	after = after.Clone()
	after.Ref = before.Ref
	for stageName, stage := range after.Stages {
		oldStage := before.Stages[stageName]
		if expected, changed := instructions[oldStage.Instructions.Ref]; changed {
			if stage.Instructions.Ref != expected {
				t.Fatalf("%s retains old Stage instruction %s, want %s", stageName, stage.Instructions.Ref, expected)
			}
			stage.Instructions = oldStage.Instructions
		}
		for agentName, binding := range stage.Agents {
			oldBinding, ok := before.Stages[stageName].Agents[agentName]
			if !ok {
				t.Fatalf("unexpected agent %s/%s", stageName, agentName)
			}
			if expected, changed := upgraded[selector(oldBinding.Template.Ref)]; changed {
				if selector(binding.Template.Ref) != expected {
					t.Fatalf("%s/%s selects %s, want %s", stageName, agentName, selector(binding.Template.Ref), expected)
				}
				binding.Template.Ref = oldBinding.Template.Ref
				binding.Template.Instructions = oldBinding.Template.Instructions
				stage.Agents[agentName] = binding
			}
		}
		after.Stages[stageName] = stage
	}
	return after
}

func TestResolvedFactGuidancePreservesEveryWorkflowAndRoleContract(t *testing.T) {
	_, manifest, snapshot := load(t)
	upgraded := make(map[string]string, len(manifest.Templates))
	instructions := make(map[string]string, len(manifest.Templates))
	for _, change := range manifest.Templates {
		upgraded[change.Old] = change.New
		instructions[strings.TrimPrefix(change.OldInstruction, "configs/")] = strings.TrimPrefix(change.NewInstruction, "configs/")
		before, err := configloadtest.AgentTemplate(snapshot, change.Old)
		if err != nil {
			t.Fatal(err)
		}
		after, err := configloadtest.AgentTemplate(snapshot, change.New)
		if err != nil {
			t.Fatal(err)
		}
		if after.Instructions.Ref != strings.TrimPrefix(change.NewInstruction, "configs/") || before.Instructions.Digest == after.Instructions.Digest || after.Ref.Digest == before.Ref.Digest {
			t.Fatalf("%s does not pin a distinct instruction/template identity", change.New)
		}
		if stripCommonFactGuidance(t, before.Instructions.Text) != stripCommonFactGuidance(t, after.Instructions.Text) {
			t.Fatalf("%s changed role-specific instructions outside the Fact boundary", change.New)
		}
		after.Ref, after.Instructions = before.Ref, before.Instructions
		if !reflect.DeepEqual(before, after) {
			t.Fatalf("%s changed tools, model behavior, Skills, runtime or sandbox", change.New)
		}
	}
	for _, change := range manifest.Workflows {
		t.Run(change.New, func(t *testing.T) {
			before, err := snapshot.Workflow(change.Old)
			if err != nil {
				t.Fatal(err)
			}
			after, err := snapshot.Workflow(change.New)
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(before, restoreWorkflow(t, before, after, upgraded, instructions)) {
				t.Fatal("execution, inputs/outputs, workspace, budgets, model selection or continuation changed")
			}
		})
	}
}

func TestAuditCallersSelectGuidanceWithoutChangingProgramAuthority(t *testing.T) {
	_, manifest, snapshot := load(t)
	workflows, templates, instructions := map[string]string{}, map[string]string{}, map[string]string{}
	for _, change := range manifest.Workflows {
		workflows[change.Old] = change.New
	}
	for _, change := range manifest.Templates {
		templates[change.Old] = change.New
		instructions[strings.TrimPrefix(change.OldInstruction, "configs/")] = strings.TrimPrefix(change.NewInstruction, "configs/")
	}
	for _, change := range manifest.Profiles {
		t.Run(change.New, func(t *testing.T) {
			before, err := snapshot.AuditProfile(change.Old)
			if err != nil {
				t.Fatal(err)
			}
			after, err := snapshot.AuditProfile(change.New)
			if err != nil {
				t.Fatal(err)
			}
			after.Ref = before.Ref
			replaced := 0
			for name, binding := range after.Program.Workflows {
				old := before.Program.Workflows[name]
				if expected, changed := workflows[old.Ref]; changed {
					if binding.Ref != expected {
						t.Fatalf("%s has stale caller %s", change.New, name)
					}
					binding.Ref = old.Ref
					after.Program.Workflows[name] = binding
					after.Workflows[name] = restoreWorkflow(t, before.Workflows[name], after.Workflows[name], templates, instructions)
					replaced++
				}
			}
			if replaced == 0 || !reflect.DeepEqual(before, after) {
				t.Fatal("caller upgrade lost authority, work policy, inputs, prior-result handling or unrelated Workflows")
			}
		})
	}
}

func TestPublishedFactVersionsAndAllPreviousLockPinsStayExact(t *testing.T) {
	root, manifest, _ := load(t)
	_, file, _, _ := runtime.Caller(0)
	fixtures := filepath.Join(filepath.Dir(file), "testdata")
	if len(manifest.Originals) != 51 || len(manifest.PreviousLockEntries) != 203 {
		t.Fatal("incomplete original Fact catalog")
	}
	for path, expected := range manifest.Originals {
		// The three originals replaced during workspace preparation no longer
		// exist in the current + retired union. Never shadow the live loader.
		source := filepath.Join(root, path)
		switch path {
		case "configs/agent-templates/source_findings_reviewer.yaml",
			"configs/instructions/source-findings-reviewer.md",
			"configs/workflows/source_findings_review.yaml":
			source = filepath.Join(fixtures, "before-workspace", strings.TrimPrefix(path, "configs/"))
		}
		data, err := os.ReadFile(source)
		if err != nil {
			t.Fatal(err)
		}
		if actual := fmt.Sprintf("sha256:%x", sha256.Sum256(data)); actual != expected {
			t.Fatalf("published bytes changed: %s", path)
		}
	}
	data, err := os.ReadFile(filepath.Join(root, "configs/catalog.lock.json"))
	if err != nil {
		t.Fatal(err)
	}
	var lock struct {
		Schema  string            `json:"schema"`
		Entries map[string]string `json:"entries"`
	}
	if err := strictjson.Decode(data, &lock); err != nil {
		t.Fatal(err)
	}
	// Verify both sides of the two reviewed migrations. Every other pin
	// must still match the original manifest directly.
	raw, err := os.ReadFile(filepath.Join(fixtures, "catalog-transitions.json"))
	if err != nil {
		t.Fatal(err)
	}
	var changes map[string]struct {
		Before string `json:"before"`
		After  string `json:"after"`
	}
	if err := strictjson.Decode(raw, &changes); err != nil || len(changes) != 24 {
		t.Fatal("invalid reviewed catalog transitions", err)
	}
	for id, change := range changes {
		if change.Before == "" || change.Before != manifest.PreviousLockEntries[id] ||
			change.After == "" || change.After == change.Before {
			t.Fatalf("invalid transition for %s", id)
		}
	}
	for id, expected := range manifest.PreviousLockEntries {
		if change, ok := changes[id]; ok {
			expected = change.After
		}
		if lock.Entries[id] != expected {
			t.Fatalf("published catalog pin changed: %s", id)
		}
	}
	for kind, changes := range map[string][]upgrade{"agent-templates": manifest.Templates, "workflows": manifest.Workflows, "audit-profiles": manifest.Profiles} {
		for _, change := range changes {
			key := kind + "/" + change.New
			if manifest.PreviousLockEntries[key] != "" || lock.Entries[key] == "" {
				t.Fatalf("new identity must append a pin rather than reuse one: %s", key)
			}
		}
	}
}
