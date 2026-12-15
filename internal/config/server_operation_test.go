package config

import (
	"context"
	"encoding/json"
	"path/filepath"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
	"go.yaml.in/yaml/v4"
)

func TestServerOperationWorkflowUsesNoPlannerOrWorker(t *testing.T) {
	snapshot := mustLoad(t, copyCoreFixture(t, "server-operations"))
	workflow, err := snapshot.ResolveRunWorkflow(context.Background(), "sitemap-join@1", nil)
	if err != nil {
		t.Fatal(err)
	}
	stage := workflow.Stages[workflow.EntryStage]
	if stage.Operation == nil || stage.Planner != (resolved.PlannerRef{}) || len(stage.Agents) != 0 || stage.Instructions.Text != "" || stage.ExecutionConfig.Planner != nil || resolved.StageLaneClass(stage) != resolved.LaneClassTool {
		t.Fatalf("unexpected executor: %+v", stage)
	}
	encoded, err := resolved.EncodeResolvedWorkflowSnapshot(workflow)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := resolved.DecodeResolvedWorkflowSnapshot(encoded); err != nil {
		t.Fatal(err)
	}
	copy := workflow.Clone()
	copy.Stages[workflow.EntryStage].Operation.Arguments["contract"] = stage.Operation.Arguments["origin"]
	if workflow.Stages[workflow.EntryStage].Operation.Arguments["contract"].Source != "literal" {
		t.Fatal("clone changed pinned arguments")
	}
	stageBytes, _ := json.Marshal(stage)
	for _, member := range []string{`"planner":null`, `"planner":{}`, `"instructions":null`, `"operation":null`, `"Operation":{}`} {
		body := append(append([]byte{}, stageBytes[:len(stageBytes)-1]...), []byte(","+member+"}")...)
		var decoded resolved.ResolvedStage
		if err := strictjson.Decode(body, &decoded); err == nil {
			t.Fatalf("accepted %s", member)
		}
	}
}

func TestSharedServerOperationStageCases(t *testing.T) {
	var fixture struct {
		Cases []struct {
			Name  string
			Path  []string
			Value any
			Valid bool
		}
	}
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "server-operation-stage-cases.json"), &fixture); err != nil {
		t.Fatal(err)
	}
	for _, tc := range fixture.Cases {
		t.Run(tc.Name, func(t *testing.T) {
			var source map[string]any
			if err := yaml.Unmarshal(readFile(t, "testdata/server-operations/workflows/join.yaml"), &source); err != nil {
				t.Fatal(err)
			}
			stage := source["spec"].(map[string]any)["stages"].(map[string]any)["join-api"].(map[string]any)
			for _, part := range tc.Path[:len(tc.Path)-1] {
				stage = stage[part].(map[string]any)
			}
			stage[tc.Path[len(tc.Path)-1]] = tc.Value
			data, err := yaml.Marshal(source)
			if err != nil {
				t.Fatal(err)
			}
			root := copyCoreFixture(t)
			writeFile(t, filepath.Join(root, "workflows", "join.yaml"), data)
			_, err = LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed"))
			if (err == nil) != tc.Valid {
				t.Fatalf("valid=%t, want %t: %v", err == nil, tc.Valid, err)
			}
		})
	}
}

func TestServerOperationRejectsConflictingOrUnboundConfiguration(t *testing.T) {
	valid := string(readFile(t, "testdata/server-operations/workflows/join.yaml"))
	for _, tc := range []struct{ name, from, to string }{
		{"planner", "      operation:", "      planner: passthrough@1\n      operation:"},
		{"null planner", "      operation:", "      planner: null\n      operation:"},
		{"null instructions", "      operation:", "      instructions: null\n      operation:"},
		{"unknown operation", "sitemap-openapi-join@1", "arbitrary-command@1"},
		{"unbound parameter", "name: api_origin", "name: missing"},
		{"artifact argument", "source: parameter", "source: artifact"},
		{"unknown argument", "          origin:", "          another:"},
		{"optional input", "name: openapi, required: true", "name: openapi, required: false"},
		{"missing output binding", "            from: {namespace: join-api, name: sitemap}", ""},
		{"workspace", "      context:", "      context:\n        workspace: {mode: direct, sources: []}"},
		{"shared session", "      operation:", "      session: shared\n      operation:"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			root := copyCoreFixture(t)
			writeFile(t, filepath.Join(root, "workflows", "join.yaml"), []byte(strings.Replace(valid, tc.from, tc.to, 1)))
			if _, err := LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed")); err == nil {
				t.Fatal("accepted invalid operation")
			}
		})
	}
}

func TestSharedDocumentTransitions(t *testing.T) {
	var defs map[string]string
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "server-operation-transforms.json"), &defs); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name, ref, from, to string
		valid               bool
	}{
		{"default", "document-merge@2", "        conflict: {fail: {}}\n", "", true},
		{"valid", "document-rebase@1", "", "", true},
		{"unknown target", "document-apply@1", "conflict: {fail: {}}", "conflict: {next: missing}", false},
		{"retry", "document-rebase@1", "conflict: {fail: {}}", "conflict: {retry: {maxAttempts: 2, then: {fail: {}}}}", false},
		{"null", "document-merge@2", "conflict: {fail: {}}", "conflict: null", false},
		{"cycle", "document-merge@2", "conflict: {fail: {}}", "conflict: {next: merge}", false},
		{"unsupported", "json-merge@1", "        interrupted:", "        conflict: {fail: {}}\n        interrupted:", false},
		{"literal", "document-apply@1", "{source: parameter, name: source_run}", "{source: literal, value: id}", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			root := copyCoreFixture(t)
			doc := defs[tc.ref]
			if doc == "" || !strings.Contains(doc, tc.from) {
				t.Fatal("fixture drift")
			}
			writeFile(t, filepath.Join(root, "workflows", "document.yaml"), []byte(strings.Replace(doc, tc.from, tc.to, 1)))
			_, err := LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed"))
			if (err == nil) != tc.valid {
				t.Fatalf("valid=%t, want %t: %v", err == nil, tc.valid, err)
			}
		})
	}
}

func TestResearchSelectionBindsWorkerArtifact(t *testing.T) {
	snapshot := mustLoad(t, copyCoreFixture(t, "research-selection"))
	workflow, err := snapshot.ResolveRunWorkflow(t.Context(), "research-turn@1", nil)
	if err != nil {
		t.Fatal(err)
	}
	raw, err := resolved.EncodeResolvedWorkflowSnapshot(workflow)
	if err != nil {
		t.Fatal(err)
	}
	decoded, err := resolved.DecodeResolvedWorkflowSnapshot(raw)
	if err != nil {
		t.Fatal(err)
	}
	submit := decoded.Stages[decoded.EntryStage]
	next := decoded.Stages["transform"]
	if len(submit.Agents) != 1 || submit.On.Succeeded.NextStage != "transform" || next.Operation == nil || next.Operation.Ref != "select-check@1" || next.Operation.Arguments["strategy"].Value != "adaptive" {
		t.Fatal("wrong selection or producer")
	}
	if resolved.StageLaneClass(next) != resolved.LaneClassTool || len(next.Agents) != 0 || next.ExecutionConfig.Planner != nil || len(next.ExecutionConfig.Agents) != 0 {
		t.Fatal("selector inherited a model")
	}
	output := submit.Result.Artifacts["forecasts"].From
	input := next.Context.Artifacts["proposals"]
	if output == nil || input.Name != output.Name || input.Namespace != output.Namespace || !input.Required {
		t.Fatal("proposal binding mismatch")
	}
}

func TestSharedServerOperationStageCasesResearchInput(t *testing.T) {
	var defs map[string]string
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "server-operation-transforms.json"), &defs); err != nil {
		t.Fatal(err)
	}
	doc := defs["parameter-to-artifact@1"]
	const parameter = "source: parameter, name: collected"
	for _, tc := range []struct{ name, from, to string }{
		{"valid", "", ""},
		{"nonentry stage", "entryStage: handoff", "entryStage: select"},
		{"parameter missing", "collected: {required: true}", "{}"},
		{"parameter optional", "collected: {required: true}", "collected: {required: false}"},
		{"wrong parameter", parameter, "source: parameter, name: other"},
		{"literal", parameter, "source: literal, value: '[]'"},
		{"optional", parameter, parameter + ", optional: true"},
		{"default", parameter, parameter + ", default: '[]'"},
		{"parse", parameter, parameter + ", parse: integer"},
		{"context", "      result:", "      context: {artifacts: {extra: {namespace: source, name: extra, required: true}}}\n      result:"},
		{"other destination", "from: {namespace: handoff", "from: {namespace: alternate"},
		{"wrong slot", "          collected:\n", "          another:\n"},
		{"workflow mapping", "      on:", "      workflowOutputs: {decision: collected}\n      on:"},
		{"no successor", "succeeded: {next: select}", "succeeded: {succeed: {}}"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if doc == "" || !strings.Contains(doc, tc.from) {
				t.Fatal("fixture drift")
			}
			root := copyCoreFixture(t)
			writeFile(t, filepath.Join(root, "workflows", "handoff.yaml"), []byte(strings.Replace(doc, tc.from, tc.to, 1)))
			snap, err := LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed"))
			if tc.name != "valid" {
				if err == nil {
					t.Fatal("accepted invalid handoff")
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			w, err := snap.ResolveRunWorkflow(t.Context(), "parameter-to-artifact@1", nil)
			if err != nil {
				t.Fatal(err)
			}
			entry := w.Stages[w.EntryStage]
			if !resolved.IsModelFreeStage(entry) || len(entry.Agents) != 0 || len(entry.Context.Artifacts) != 0 || entry.On.Succeeded.NextStage != "select" {
				t.Fatal("unexpected parameter-to-artifact executor or transition")
			}
		})
	}
}

// Studio builds the same comparison from a draft with two inputs and one
// output. Resolve that authored document through the ordinary catalog.
func TestSharedStudioTextComparison(t *testing.T) {
	var definitions map[string]string
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "server-operation-transforms.json"), &definitions); err != nil {
		t.Fatal(err)
	}
	root := copyCoreFixture(t)
	const ref = "artifact-text-diff@1"
	writeFile(t, filepath.Join(root, "workflows", "comparison.yaml"), []byte(definitions[ref]))
	workflow, err := mustLoad(t, root).ResolveRunWorkflow(t.Context(), ref, nil)
	if err != nil {
		t.Fatal(err)
	}
	stage := workflow.Stages[workflow.EntryStage]
	if stage.Operation == nil || stage.Operation.Ref != ref || stage.Planner != (resolved.PlannerRef{}) || len(stage.Agents) != 0 || len(stage.Context.Artifacts) != 2 || !stage.Result.Artifacts["patch"].Required {
		t.Fatal("comparison did not resolve as an exact model-free operation")
	}
}

// A table-driven consumer alone would not notice a deleted example. Require
// one shared Workflow per transform. The seed update consumes the immediately
// preceding comparison. Resolve that edge instead of accepting a free-standing update.
func TestSharedServerOperationTransformInventory(t *testing.T) {
	var docs map[string]string
	if err := strictjson.Decode(contractstest.ReadFile(t, "api", "testdata", "server-operation-transforms.json"), &docs); err != nil {
		t.Fatal(err)
	}
	shapes := contracts.ArtifactTransforms()
	for ref, source := range docs {
		if _, ok := shapes[ref]; !ok {
			t.Errorf("unexpected example %q", ref)
			continue
		}
		delete(shapes, ref)
		if ref == contracts.ApplyActionResult {
			root := copyCoreFixture(t)
			writeFile(t, filepath.Join(root, "workflows", "update.yaml"), []byte(source))
			w, err := mustLoad(t, root).ResolveRunWorkflow(t.Context(), ref, nil)
			if err != nil {
				t.Fatal(err)
			}
			compare := w.Stages[w.EntryStage]
			update := w.Stages[compare.On.Succeeded.NextStage]
			if compare.Operation == nil || compare.Operation.Ref != contracts.ComparePredictions ||
				update.Operation == nil || update.Operation.Ref != ref || !update.Context.Artifacts["comparison"].Required {
				t.Fatal("apply-action-result example must consume the preceding comparison")
			}
			continue
		}
		var doc struct {
			Spec struct {
				Entry  string `yaml:"entryStage"`
				Stages map[string]struct{ Operation struct{ Ref string } }
			}
		}
		if err := yaml.Unmarshal([]byte(source), &doc); err != nil {
			t.Fatalf("%s: %v", ref, err)
		}
		if got := doc.Spec.Stages[doc.Spec.Entry].Operation.Ref; got != ref {
			t.Errorf("%s example selects %q", ref, got)
		}
	}
	for ref := range shapes {
		t.Errorf("missing example for %s", ref)
	}
}

func TestSharedMarkdownSelectionBindings(t *testing.T) {
	var docs map[string]string
	if err := strictjson.Decode(contractstest.ReadFile(t, "api", "testdata", "server-operation-transforms.json"), &docs); err != nil {
		t.Fatal(err)
	}
	source := docs[contracts.DocumentCompose]
	for name, change := range map[string][2]string{
		"valid":          {},
		"ordinary":       {"      materialSet: true\n", ""},
		"mixed":          {"          materials: {namespace: inputs", "          other: {namespace: inputs, name: materials, required: true}\n          materials: {namespace: inputs"},
		"set alias":      {"          materials: {namespace: inputs", "          other: {namespace: inputs"},
		"other-stage":    {"namespace: inputs, name: materials", "namespace: scratch, name: materials"},
		"wrong-argument": {"arguments: {}", "arguments: {filter: {source: literal, value: any}}"},
		"optional":       {"name: materials, required: true", "name: materials, required: false"},
	} {
		t.Run(name, func(t *testing.T) {
			doc := strings.Replace(source, change[0], change[1], 1)
			if name != "valid" && doc == source {
				t.Fatal("missing mutation")
			}
			root := copyCoreFixture(t)
			writeFile(t, filepath.Join(root, "workflows", "compose.yaml"), []byte(doc))
			_, err := LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed"))
			if (err == nil) != (name == "valid") {
				t.Fatalf("unexpected validation for %s: %v", name, err)
			}
		})
	}
}

func TestSharedParameterJSONBindings(t *testing.T) {
	var docs map[string]string
	var cases []struct {
		Name, Parameter, Binding string
		Required, Valid          bool
	}
	if err := strictjson.Decode(contractstest.ReadFile(t, "api", "testdata", "server-operation-transforms.json"), &docs); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "parameter-json-bindings.json"), &cases); err != nil || len(cases) == 0 {
		t.Fatal("missing parameter cases", err)
	}
	for _, tc := range cases {
		t.Run(tc.Name, func(t *testing.T) {
			required := "false"
			if tc.Required {
				required = "true"
			}
			doc := strings.Replace(docs[contracts.ParameterToArtifact], "collected: {required: true}", tc.Parameter+": {required: "+required+"}", 1)
			doc = strings.Replace(doc, "source: parameter, name: collected", "source: parameter, name: "+tc.Binding, 1)
			root := copyCoreFixture(t)
			writeFile(t, filepath.Join(root, "workflows", "handoff.yaml"), []byte(doc))
			snap, err := LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed"))
			if (err == nil) != tc.Valid {
				t.Fatalf("expected valid=%t, got %v", tc.Valid, err)
			}
			if tc.Valid {
				w, err := snap.ResolveRunWorkflow(t.Context(), contracts.ParameterToArtifact, nil)
				if err != nil || w.Stages[w.EntryStage].Operation.Arguments[contracts.ParameterArtifactArgument].Name != tc.Parameter {
					t.Fatal("lost parameter binding", err)
				}
			}
		})
	}
}
