package workspacedocuments_test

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

func TestWorkspaceDocumentsPreserveModelingContracts(t *testing.T) {
	_, file, _, _ := runtime.Caller(0)
	root := filepath.Join(filepath.Dir(file), "../../../configs")
	catalog, _, err := configload.LoadUnionReadOnly(catalogtest.WithHistory(t, root), filepath.Join(t.TempDir(), "managed"))
	if err != nil {
		t.Fatal(err)
	}
	for _, domain := range []string{"openapi", "likec4"} {
		for _, mode := range []string{"", "-streamline"} {
			name := domain + "-from-workspace" + mode
			t.Run(name, func(t *testing.T) {
				before, err := catalog.Workflow(name + "@2")
				if err != nil {
					t.Fatal(err)
				}
				after, err := catalog.Workflow(name + "@3")
				if err != nil {
					t.Fatal(err)
				}
				if after.Inputs["material"].Required || !after.Inputs["material"].AcceptsInputMediaType("text/markdown") || !after.Inputs["material"].AcceptsInputMediaType("application/json") || !after.Inputs["materials"].MaterialSet || after.Inputs["materials"].Required {
					t.Fatal("Wrong supplementary document contract")
				}
				for _, key := range []string{"material", "materials"} {
					delete(after.Inputs, key)
				}
				for stageName, stage := range after.Stages {
					consumes := stageName == domain+"_build" || stageName == domain+"_validate"
					for _, slot := range []string{"material", "materials"} {
						binding, exists := stage.Context.Artifacts[slot]
						if exists != consumes {
							t.Fatalf("Wrong document visibility for %s/%s", stageName, slot)
						}
						if consumes && (binding.Namespace != "inputs" || binding.Name != slot || binding.Required) {
							t.Fatal("Wrong exact optional binding")
						}
						if consumes {
							delete(stage.Context.Artifacts, slot)
						}
					}
					if consumes {
						old := before.Stages[stageName]
						expected := "instructions/" + strings.ReplaceAll(stageName, "_", "-") + "-planner-documents-v2.md"
						if stage.Instructions.Ref != expected || !strings.HasSuffix(stage.Instructions.Text, old.Instructions.Text) {
							t.Fatal("Existing domain build/repair rules were not preserved")
						}
						raw, e := os.ReadFile(filepath.Join(root, expected))
						if e != nil || string(raw) != stage.Instructions.Text {
							t.Fatal("Stage instruction bytes not pinned")
						}
						for _, agent := range stage.Agents {
							reader := false
							for _, tools := range agent.Template.Toolsets {
								if tools.Ref.ToolsetID == "run-artifacts" && slices.Contains(tools.Tools, "read_artifact") {
									reader = true
								}
							}
							if !reader {
								t.Fatal("Document consumer cannot read artifacts")
							}
						}
						stage.Instructions = old.Instructions
					}
					after.Stages[stageName] = stage
				}
				after.Ref = before.Ref
				if !reflect.DeepEqual(before, after) {
					t.Fatal("Non-document workspace, model, tools, output, retry or continuation contract changed")
				}
			})
		}
	}
}
