package investigationdocuments_test

import (
	"encoding/json"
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

func TestInvestigationDocumentsPreserveAuthorityAndExecution(t *testing.T) {
	_, file, _, _ := runtime.Caller(0)
	root := filepath.Join(filepath.Dir(file), "../../../configs")
	staged := catalogtest.WithHistory(t, root)
	// The original review pair depended on a retired template field. Compare
	// the independent document fixtures already used by the process tests.
	if err := os.CopyFS(staged, os.DirFS(filepath.Join(filepath.Dir(file), "../../e2e/testdata/worker-recovery"))); err != nil {
		t.Fatal(err)
	}
	managed := filepath.Join(t.TempDir(), "managed")
	if _, err := configload.UpdateCatalogLock(staged, managed); err != nil {
		t.Fatal(err)
	}
	catalog, _, err := configload.LoadUnionReadOnly(staged, managed)
	if err != nil {
		t.Fatal(err)
	}
	lockBytes, err := os.ReadFile(filepath.Join(root, "catalog.lock.json"))
	if err != nil {
		t.Fatal(err)
	}
	var lock struct {
		Entries map[string]string `json:"entries"`
	}
	if err := json.Unmarshal(lockBytes, &lock); err != nil {
		t.Fatal(err)
	}
	for _, ref := range []string{"security-analysis@3", "project-findings-review@1", "project-findings-review@2", "project-findings-review@3"} {
		if _, err := catalog.Workflow(ref); err == nil {
			t.Fatalf("Retired document identity %s would collide with a published demo caller", ref)
		}
		if lock.Entries["workflows/"+ref] == "" {
			t.Fatalf("Retired identity %s lost its immutable history", ref)
		}
	}
	for _, c := range []struct{ name, old, next, instruction string }{
		{"taint-trace-from-workspace", "2", "3", "taint-trace-planner-documents-v2.md"},
		{"taint-trace-from-workspace-compact", "2", "3", "taint-trace-planner-documents-v2.md"},
		{"security-analysis", "2", "4", "security-analysis-planner-documents-v2.md"},
		{"review-fixture", "1", "3", "project-findings-review-documents-v2.md"},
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
