package skilldocuments_test

import (
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"slices"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/configload"
	"github.com/grauwolf32/contractor/tests/internal/catalogtest"
)

func TestSkillDocumentsPreserveInvestigationContracts(t *testing.T) {
	_, file, _, _ := runtime.Caller(0)
	root := filepath.Join(filepath.Dir(file), "../../../configs")
	catalog, _, err := configload.LoadUnionReadOnly(catalogtest.WithHistory(t, root), filepath.Join(t.TempDir(), "managed"))
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct{ name, old, next, instruction string }{
		{"security-analysis", "5", "6", "security-analysis-planner-documents-v2.md"},
		{"project-findings-review", "4", "5", "project-findings-review-documents-v2.md"},
		{"findings-review", "2", "3", "findings-review-documents-v2.md"},
	} {
		t.Run(c.name, func(t *testing.T) {
			before, err := catalog.Workflow(c.name + "@" + c.old)
			if err != nil {
				t.Fatal(err)
			}
			after, err := catalog.Workflow(c.name + "@" + c.next)
			if err != nil {
				t.Fatal(err)
			}
			if len(after.Stages) != 1 {
				t.Fatal("Added an unexpected Stage")
			}
			for _, slot := range []string{"material", "materials"} {
				input, ok := after.Inputs[slot]
				if !ok || input.Required {
					t.Fatal("Supplementary input missing or required")
				}
				if slot == "materials" && !input.MaterialSet {
					t.Fatal("Material set bypasses common preparation")
				}
				if slot == "material" && (!input.AcceptsInputMediaType("text/markdown") || !input.AcceptsInputMediaType("application/json")) {
					t.Fatal("Text/JSON support missing")
				}
				delete(after.Inputs, slot)
			}
			for name, stage := range after.Stages {
				old := before.Stages[name]
				for _, slot := range []string{"material", "materials"} {
					input, ok := stage.Context.Artifacts[slot]
					if !ok || input.Required || input.Namespace != "inputs" || input.Name != slot {
						t.Fatal("Exact Stage binding missing")
					}
					delete(stage.Context.Artifacts, slot)
				}
				if stage.Instructions.Ref != "instructions/"+c.instruction || !strings.HasSuffix(stage.Instructions.Text, old.Instructions.Text) {
					t.Fatal("Original investigation method changed")
				}
				raw, e := os.ReadFile(filepath.Join(root, stage.Instructions.Ref))
				if e != nil || string(raw) != stage.Instructions.Text {
					t.Fatal("Instruction bytes not pinned")
				}
				for _, agent := range stage.Agents {
					if len(agent.Template.Skills) == 0 {
						t.Fatal("Skill-enabled caller lost its selected Skills")
					}
					reader := false
					for _, tools := range agent.Template.Toolsets {
						if tools.Ref.ToolsetID == "run-artifacts" && slices.Contains(tools.Tools, "read_artifact") {
							reader = true
						}
					}
					if !reader {
						t.Fatal("Selected template lacks existing reader")
					}
				}
				stage.Instructions = old.Instructions
				after.Stages[name] = stage
			}
			after.Ref = before.Ref
			if !reflect.DeepEqual(before, after) {
				t.Fatal("Non-document authority, source, model, tools, Skills, compaction/recovery, result or transition contract changed")
			}
		})
	}
}
