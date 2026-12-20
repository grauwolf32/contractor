package config

import (
	"encoding/json"
	"path/filepath"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
	"go.yaml.in/yaml/v4"
)

func TestWorkflowRepeatAuthoredFields(t *testing.T) {
	fixture := string(readFile(t, "testdata/workflow-repeat/workflow.yaml"))
	const state = "source: {repeat: state, required: true}"
	const input = "source: {namespace: inputs, name: source, required: true}"
	const prelude = `    prepare:
      operation: {ref: artifact-copy@1, arguments: {}}
      context:
        artifacts:
          source: {namespace: inputs, name: source, required: true}
      result:
        artifacts:
          copied: {required: true, mediaTypes: [application/json], from: {namespace: prepared, name: seed}}
      on:
        succeeded: {next: check}
        failed: {fail: {}}
        interrupted: {fail: {}}
`
	withPrelude := strings.Replace(fixture, "entryStage: check", "entryStage: prepare", 1)
	withPrelude = strings.Replace(withPrelude, "    check:\n", prelude+"    check:\n", 1)
	withPrelude = strings.Replace(withPrelude, "initial: {namespace: inputs, name: source}", "initial: {namespace: prepared, name: seed}", 1)
	replaceIn := func(source, stage, binding string) string {
		prefix, rest, ok := strings.Cut(source, "    "+stage+":\n")
		if !ok || !strings.Contains(rest, state) {
			t.Fatal("missing Stage or context in fixture")
		}
		return prefix + "    " + stage + ":\n" + strings.Replace(rest, state, binding, 1)
	}
	for _, tc := range []struct {
		name, source string
		valid        bool
	}{
		{"unknown-body-source", replaceIn(fixture, "check", "source: {namespace: typo, name: copied, required: true}"), false},
		{"unavailable-input", replaceIn(fixture, "update", "source: {namespace: inputs, name: sourc, required: true}"), false},
		{"optional-input", replaceIn(strings.Replace(fixture, "  inputs:\n", "  inputs:\n    extra: {required: false, mediaTypes: [application/json]}\n", 1), "update", "source: {namespace: inputs, name: extra, required: true}"), false},
		{"unknown-stop-source", replaceIn(fixture, "stopped", "source: {namespace: missing, name: copied, required: true}"), false},
		{"future-stop-source", replaceIn(fixture, "stopped", "source: {namespace: update, name: copied, required: true}"), false},
		{"unknown-exhausted-source", replaceIn(fixture, "exhausted", "source: {namespace: missing, name: copied, required: true}"), false},
		{"missing-prelude-input", strings.Replace(withPrelude, input, "source: {namespace: inputs, name: absent, required: true}", 1), false},
		{"missing-prelude-result", replaceIn(withPrelude, "check", "source: {namespace: prepared, name: absent, required: true}"), false},
		{"required-input", replaceIn(withPrelude, "update", input), true},
		{"prior-result", replaceIn(fixture, "update", "source: {namespace: check, name: copied, required: true}"), true},
		{"stop-result", replaceIn(fixture, "stopped", "source: {namespace: check, name: copied, required: true}"), true},
		{"omitted-arguments", strings.Replace(fixture, ", arguments: {}", "", 1), false},
		{"boolean", strings.Replace(fixture, "equals: stop", "equals: true", 1), false},
		{"number", strings.Replace(fixture, "equals: stop", "equals: 1", 1), false},
		{"quoted", strings.Replace(fixture, "equals: stop", `equals: "true"`, 1), true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			root := copyCoreFixture(t)
			writeFile(t, filepath.Join(root, "workflows/repeat.yaml"), []byte(tc.source))
			catalog, err := LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed"))
			if (err == nil) != tc.valid {
				t.Fatalf("want valid=%v, got %v", tc.valid, err)
			}
			if tc.valid {
				wf, err := catalog.Workflow("bounded-repeat@1")
				if err != nil {
					t.Fatal(err)
				}
				if tc.name == "quoted" && wf.Stages["r2_check"].ResultGate.Equals != "true" {
					t.Fatal("lost quoted comparison")
				}
				if wf.Stages["r1_update"].Result.Artifacts["copied"].From.Namespace != "r1_update" ||
					wf.Stages["r2_update"].Result.Artifacts["copied"].From.Namespace != "r2_update" ||
					wf.Stages["r1_update"].On.Succeeded.NextStage != "r2_check" {
					t.Fatal("generated iterations share rewritten fields")
				}
			}
		})
	}
}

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

func TestWorkflowRepeatRejectsPreludeSummary(t *testing.T) {
	root, summaryPath := summaryWorkflowFixture(t)
	readSpec := func(path string) map[string]any {
		var doc map[string]any
		if err := yaml.Unmarshal(readFile(t, path), &doc); err != nil {
			t.Fatal(err)
		}
		return doc["spec"].(map[string]any)
	}
	summary := readSpec(summaryPath)
	prelude := summary["stages"].(map[string]any)["copy"].(map[string]any)
	delete(prelude, "workflowOutputs")
	on := prelude["on"].(map[string]any)
	on["succeeded"] = map[string]string{"next": "check"}
	escalation := on["summarized"]
	delete(on, "summarized")

	// Start with an otherwise valid passthrough Worker with a summarizer.
	var doc map[string]any
	if err := yaml.Unmarshal(readFile(t, "testdata/workflow-repeat/workflow.yaml"), &doc); err != nil {
		t.Fatal(err)
	}
	spec := doc["spec"].(map[string]any)
	spec["entryStage"], spec["executionConfig"] = "copy", summary["executionConfig"]
	spec["stages"].(map[string]any)["copy"] = prelude
	load := func() error {
		data, err := yaml.Marshal(doc)
		if err != nil {
			t.Fatal(err)
		}
		writeFile(t, filepath.Join(root, "workflows/repeat.yaml"), data)
		_, err = LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed"))
		return err
	}
	if err := load(); err != nil {
		t.Fatal(err)
	}
	on["summarized"] = escalation
	if err := load(); err == nil || !strings.Contains(err.Error(), "summary escalation") {
		t.Fatalf("prelude with summary escalation: %v", err)
	}
}

func TestWorkflowRepeatCompanion(t *testing.T) {
	fixture := string(readFile(t, "testdata/workflow-repeat/workflow.yaml"))
	fixture = strings.Replace(fixture, "  inputs:\n", "  inputs:\n    notes: {required: true, mediaTypes: [application/json]}\n", 1)
	fixture = strings.Replace(fixture, "    until:", `    companion:
      name: notes
      initial: {namespace: inputs, name: notes}
      next: {namespace: check, name: copied}
    until:`, 1)
	fixture = strings.ReplaceAll(fixture, "repeat: state", "repeat: notes")
	for _, tc := range []struct{ name, from, to string }{
		{"paired", "", ""}, {"name", "name: notes\n", "name: state\n"},
		{"unknown", "namespace: inputs, name: notes", "namespace: inputs, name: missing"},
		{"late", "namespace: check, name: copied", "namespace: update, name: other"},
		{"duplicate", "namespace: inputs, name: notes", "namespace: inputs, name: source"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			root := copyCoreFixture(t)
			writeFile(t, filepath.Join(root, "workflows/repeat.yaml"), []byte(strings.Replace(fixture, tc.from, tc.to, 1)))
			catalog, err := LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed"))
			if tc.name != "paired" {
				if err == nil {
					t.Fatal("invalid companion accepted")
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			wf, err := catalog.Workflow("bounded-repeat@1")
			if err != nil {
				t.Fatal(err)
			}
			for stage, ns := range map[string]string{"r1_check": "inputs", "r2_check": "r1_check", "r2_stopped": "r1_check", "r3_exhausted": "r3_check"} {
				if got := wf.Stages[stage].Context.Artifacts["source"].Namespace; got != ns {
					t.Errorf("%s: got %q want %q", stage, got, ns)
				}
			}
		})
	}
}

func TestRepeatMemoryNamespace(t *testing.T) {
	root := copyCoreFixture(t)
	source := contractstest.Path(t, "tests", "e2e", "testdata", "memory-snapshot")
	writeFile(t, filepath.Join(root, "instructions/snapshot-fixture-worker.md"), readFile(t, filepath.Join(source, "instructions/worker.md")))
	writeFile(t, filepath.Join(root, "agent-templates/snapshot_fixture_worker.yaml"), readFile(t, filepath.Join(source, "agent-templates/worker.yaml")))
	workflowFile := filepath.Join(root, "workflows/repeat.yaml")
	fixture := strings.Replace(string(readFile(t, filepath.Join(source, "workflows/repeat.yaml"))), "maxIterations: 2", "maxIterations: 16", 1)
	t.Run("generated-collision", func(t *testing.T) {
		doc := strings.Replace(fixture, "memoryNamespace: journal", "memoryNamespace: r1_check", 1)
		writeFile(t, workflowFile, []byte(doc))
		if _, err := LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed")); err == nil || !strings.Contains(err.Error(), "collides") {
			t.Fatalf("generated namespace collision: %v", err)
		}
	})
	for _, tc := range []struct {
		name, value string
		valid       bool
	}{
		{"default", "", true}, {"shared", ", memoryNamespace: journal", true},
		{"empty", `, memoryNamespace: ""`, false}, {"null", ", memoryNamespace: null", false},
		{"numeric", ", memoryNamespace: 123", false}, {"object", ", memoryNamespace: {}", false},
		{"reserved", ", memoryNamespace: inputs", false}, {"invalid", ", memoryNamespace: a/b", false},
		{"missing-tools", ", memoryNamespace: journal", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			doc := strings.ReplaceAll(fixture, ", memoryNamespace: journal", tc.value)
			if tc.name == "missing-tools" {
				doc = strings.ReplaceAll(doc, "snapshot_fixture_worker@1", "artifact_builder@1")
			}
			writeFile(t, workflowFile, []byte(doc))
			catalog, err := LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed"))
			if !tc.valid {
				if err == nil || !strings.Contains(err.Error(), "memoryNamespace") {
					t.Fatalf("wanted memoryNamespace rejection, got %v", err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			wf, err := catalog.Workflow("repeat-memory@1")
			if err != nil {
				t.Fatal(err)
			}
			raw, err := resolved.EncodeResolvedWorkflowSnapshot(wf)
			if err != nil {
				t.Fatal(err)
			}
			wf, err = resolved.DecodeResolvedWorkflowSnapshot(raw)
			if err != nil {
				t.Fatal(err)
			}
			for _, name := range []string{"r1_check", "r1_update", "r16_check", "r16_update"} {
				binding := wf.Stages[name].Agents["worker"]
				if binding.Namespace != name || (tc.value == "") != (binding.MemoryNamespace == nil) || (binding.MemoryNamespace != nil && *binding.MemoryNamespace != "journal") {
					t.Fatalf("wrong binding for %s: %+v", name, binding)
				}
			}
			if tc.value != "" {
				corrupt := strings.Replace(string(raw), `"memoryNamespace":"journal"`, `"memoryNamespace":null`, 1)
				if _, err := resolved.DecodeResolvedWorkflowSnapshot([]byte(corrupt)); err == nil {
					t.Fatal("explicit null silently selected another notebook")
				}
				bad := wf.Clone()
				*bad.Stages["r1_check"].Agents["worker"].MemoryNamespace = "outputs"
				if *wf.Stages["r1_check"].Agents["worker"].MemoryNamespace != "journal" {
					t.Fatal("clone mutated workflow")
				}
				snapshot, err := resolved.EncodeResolvedWorkflowSnapshot(bad)
				if err != nil {
					t.Fatal(err)
				}
				if _, err := resolved.DecodeResolvedWorkflowSnapshot(snapshot); err == nil {
					t.Fatal("invalid persisted namespace accepted")
				}
				stage, err := json.Marshal(bad.Stages["r1_check"])
				if err != nil {
					t.Fatal(err)
				}
				if _, err := resolved.DecodeResolvedStageSnapshot(stage); err == nil {
					t.Fatal("invalid persisted stage accepted")
				}
			}
		})
	}
}
