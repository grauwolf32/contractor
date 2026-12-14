package config

import (
	"encoding/json"
	"path/filepath"
	"testing"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
	"go.yaml.in/yaml/v4"
)

func TestSharedWorkflowRepeat(t *testing.T) {
	var fixture struct {
		Workflow string
		Cases    []struct {
			Name  string
			Path  []string
			Value any
			Valid bool
		}
	}
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "workflow-repeat.json"), &fixture); err != nil {
		t.Fatal(err)
	}
	if fixture.Workflow != string(readFile(t, "testdata/workflow-repeat/workflow.yaml")) {
		t.Fatal("fixture drift")
	}
	for _, c := range fixture.Cases {
		t.Run(c.Name, func(t *testing.T) {
			var source map[string]any
			if err := yaml.Unmarshal([]byte(fixture.Workflow), &source); err != nil {
				t.Fatal(err)
			}
			row := source
			for _, part := range c.Path[:len(c.Path)-1] {
				row = row[part].(map[string]any)
			}
			row[c.Path[len(c.Path)-1]] = c.Value
			data, err := yaml.Marshal(source)
			if err != nil {
				t.Fatal(err)
			}
			root := copyCoreFixture(t)
			writeFile(t, filepath.Join(root, "workflows", "repeat.yaml"), data)
			catalog, err := LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed"))
			if (err == nil) != c.Valid {
				t.Fatalf("valid=%t err=%v", c.Valid, err)
			}
			if err != nil {
				return
			}
			workflow, err := catalog.Workflow("bounded-repeat@1")
			if err != nil {
				t.Fatal(err)
			}
			iterations := int(c.Value.(float64))
			if len(workflow.Stages) != iterations*3+1 || workflow.EntryStage != "r1_check" {
				t.Fatalf("bad expansion: %+v", workflow)
			}
			for i := 1; i <= iterations; i++ {
				stage := workflow.Stages[repeatName(i, "check")]
				if stage.ResultGate == nil || stage.ResultGate.NextStage != repeatName(i, "stopped") {
					t.Fatal("missing stop branch")
				}
				prior := "inputs"
				if i > 1 {
					prior = repeatName(i-1, "update")
				}
				if stage.Context.Artifacts["source"].Namespace != prior {
					t.Fatal("lost carried binding")
				}
			}
			raw, err := resolved.EncodeResolvedWorkflowSnapshot(workflow)
			if err != nil {
				t.Fatal(err)
			}
			if _, err = resolved.DecodeResolvedWorkflowSnapshot(raw); err != nil {
				t.Fatal(err)
			}
			workflow.Stages["r1_check"].ResultGate.Equals = "changed"
			again, err := catalog.Workflow("bounded-repeat@1")
			if err != nil || again.Stages["r1_check"].ResultGate.Equals != "stop" {
				t.Fatal("catalog gate alias escaped")
			}

		})
	}
}

func TestSharedWorkflowRepeatMaximum(t *testing.T) {
	var fixture struct{ Workflow string }
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "workflow-repeat.json"), &fixture); err != nil {
		t.Fatal(err)
	}
	var source map[string]any
	if err := yaml.Unmarshal([]byte(fixture.Workflow), &source); err != nil {
		t.Fatal(err)
	}
	spec := source["spec"].(map[string]any)
	repeat := spec["repeat"].(map[string]any)
	stages := spec["stages"].(map[string]any)
	names := []string{"check", "copy2", "copy3", "copy4", "copy5", "copy6", "copy7", "update"}
	template, err := json.Marshal(stages["update"])
	if err != nil {
		t.Fatal(err)
	}
	for i, name := range names {
		if i == 0 {
			stages[name].(map[string]any)["on"].(map[string]any)["succeeded"] = map[string]any{"next": names[1]}
			continue
		}
		var stage map[string]any
		if err = json.Unmarshal(template, &stage); err != nil {
			t.Fatal(err)
		}
		stage["result"].(map[string]any)["artifacts"].(map[string]any)["copied"].(map[string]any)["from"].(map[string]any)["namespace"] = name
		if i+1 < len(names) {
			stage["on"].(map[string]any)["succeeded"] = map[string]any{"next": names[i+1]}
		}
		stages[name] = stage
	}
	repeat["stages"], repeat["maxIterations"] = names, 16
	data, err := yaml.Marshal(source)
	if err != nil {
		t.Fatal(err)
	}
	root := copyCoreFixture(t)
	writeFile(t, filepath.Join(root, "workflows/repeat.yaml"), data)
	catalog, err := LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed"))
	if err != nil {
		t.Fatal(err)
	}
	workflow, err := catalog.Workflow("bounded-repeat@1")
	if err != nil {
		t.Fatal(err)
	}
	if len(workflow.Stages) != 145 {
		t.Fatalf("expanded %d stages", len(workflow.Stages))
	}
	if _, err = resolved.EncodeResolvedWorkflowSnapshot(workflow); err != nil {
		t.Fatal(err)
	}
}

func TestSharedWorkflowRepeatDoesNotRepairAuthoredNames(t *testing.T) {
	var fixture struct{ Workflow string }
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "workflow-repeat.json"), &fixture); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"-check", "_check", ".check"} {
		t.Run(name, func(t *testing.T) {
			var source map[string]any
			if err := yaml.Unmarshal([]byte(fixture.Workflow), &source); err != nil {
				t.Fatal(err)
			}
			spec := source["spec"].(map[string]any)
			stages := spec["stages"].(map[string]any)
			stages[name] = stages["check"]
			delete(stages, "check")
			spec["entryStage"] = name
			spec["repeat"].(map[string]any)["stages"] = []string{name, "update"}
			data, err := yaml.Marshal(source)
			if err != nil {
				t.Fatal(err)
			}
			root := copyCoreFixture(t)
			writeFile(t, filepath.Join(root, "workflows/repeat.yaml"), data)
			if _, err = LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed")); err == nil {
				t.Fatal("generated prefix repaired an invalid authored Stage name")
			}
		})
	}
}
