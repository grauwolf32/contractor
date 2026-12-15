package resolved

import (
	"encoding/json"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
)

func TestSharedProjectMaterial(t *testing.T) {
	for _, tc := range contractstest.ProjectMaterialCases(t) {
		t.Run(tc.Name, func(t *testing.T) {
			raw, err := json.Marshal(tc.Fields)
			if err != nil {
				t.Fatal(err)
			}
			var s ArtifactSlot
			err = json.Unmarshal(raw, &s)
			if err == nil {
				switch tc.Location {
				case "input":
					err = validateProjectMaterials(ResolvedWorkflow{Inputs: map[string]ArtifactSlot{"x": s}})
				case "result":
					err = validateStageMaterials(ResolvedStage{Result: StageResultContract{Artifacts: map[string]ArtifactSlot{"x": s}}})
				case "output":
					cloned := CloneArtifactSlots(map[string]ArtifactSlot{"x": s})["x"]
					if cloned.ProjectMaterial != nil {
						*cloned.ProjectMaterial = !*cloned.ProjectMaterial
					}
					if s.IsProjectMaterial() != tc.Eligible {
						t.Fatal("snapshot marker changed")
					}
				default:
					t.Fatal(tc.Location)
				}
			}
			if (err == nil) != tc.Valid {
				t.Fatalf("invalid verdict: %v", err)
			}
		})
	}
}

func TestProjectMaterialSourceRoles(t *testing.T) {
	marked := ArtifactSlot{ProjectMaterial: new(true)}
	ordinary := ArtifactBinding{"worker", "document"}
	for _, tc := range []struct {
		name, operation string
		from            ArtifactBinding
		private         bool
	}{
		{"document", contracts.DocumentMergeReview, ordinary, false},
		{"receipt", contracts.DocumentApply, ordinary, true},
		{"manifest", contracts.ArtifactManifest, ordinary, true},
		{"manifest check", contracts.ManifestCheck, ordinary, true},
		{"syntax check", contracts.DocumentValidate, ordinary, true},
		{"registry", contracts.RegistrySnapshot, ordinary, true},
		{"action selector", "", ordinary, true},
		{"research decision", contracts.SelectAction, ordinary, true},
		{"updated research state", contracts.ApplyActionResult, ordinary, true},
		{"research handoff", contracts.ParameterToArtifact, ArtifactBinding{"handoff", "collected"}, true},
		{"forecast", contracts.EvaluateRules, ordinary, true},
		{"typed table", contracts.EvaluateRules, ordinary, false},
		{"state", contracts.WorkspaceOverlayMerge, ordinary, true},
		{"state alias", "", ArtifactBinding{"agent", "renamed"}, true},
		{"invocation", "", ArtifactBinding{"worker", "tool-invocation.abc"}, true},
		{"hidden", "", ArtifactBinding{"worker", "http.body.abc"}, true},
		{"reserved", "", ArtifactBinding{"audit-context", "a"}, true},
		{"conflict", "", ordinary, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			src := ResolvedStage{Result: StageResultContract{Artifacts: map[string]ArtifactSlot{"first": {From: &tc.from}}}, WorkflowOutputs: map[string]string{}}
			if tc.operation != "" {
				src.Operation = &ServerOperationConfig{Ref: tc.operation}
			}
			if tc.name == "typed table" {
				src.Context.Artifacts = map[string]ContextArtifact{"vocabulary": {Required: true}}
			}
			if tc.name == "action selector" {
				src.ActionGate = &ActionGate{Artifact: "first"}
			}
			if tc.name == "conflict" {
				src.WorkflowOutputs["private"] = "first"
			}
			w := ResolvedWorkflow{Inputs: map[string]ArtifactSlot{"file": {}}, Outputs: map[string]ArtifactSlot{"public": marked, "private": {}}, Stages: map[string]ResolvedStage{
				"export":   {Agents: map[string]ResolvedAgentBinding{"builder": {Namespace: "agent"}}, Context: StageContext{Workspace: &WorkspaceContext{Export: &WorkspaceExport{State: "renamed", Diff: "change"}}}},
				"producer": src,
			}}
			binding := tc.from
			for _, name := range []string{"one", "two"} {
				target := ArtifactBinding{"copies", name}
				stage := ResolvedStage{Operation: &ServerOperationConfig{Ref: contracts.ArtifactCopyOperation}, Context: StageContext{Artifacts: map[string]ContextArtifact{"source": {Namespace: binding.Namespace, Name: binding.Name}}}, Result: StageResultContract{Artifacts: map[string]ArtifactSlot{"copied": {From: &target}}}}
				if name == "two" {
					stage.WorkflowOutputs = map[string]string{"public": "copied"}
				}
				w.Stages[name] = stage
				binding = target
			}
			if err := validateProjectMaterials(w); (err != nil) != tc.private {
				t.Fatalf("private=%t: %v", tc.private, err)
			}
		})
	}
}

func TestProjectMaterialPortableAnalysis(t *testing.T) {
	// Deliberately use unrelated names for the Workflow slots and all bindings.
	// Only the producer associations, manifest selection and opt-ins grant reuse.
	for _, tc := range []struct {
		name   string
		mutate func(ResolvedWorkflow, map[string]ContextArtifact)
	}{
		{"portable inputs", nil},
		{"unpublished report", func(w ResolvedWorkflow, _ map[string]ContextArtifact) {
			w.Outputs["first"] = ArtifactSlot{Required: true}
		}},
		{"optional result", func(w ResolvedWorkflow, _ map[string]ContextArtifact) {
			results := w.Stages["reports"].Result.Artifacts
			slot := results["dependency_report"]
			slot.Required = false
			results["dependency_report"] = slot
		}},
		{"optional output", func(w ResolvedWorkflow, _ map[string]ContextArtifact) {
			w.Outputs["second"] = ArtifactSlot{ProjectMaterial: new(true)}
		}},
		{"temporary source", func(_ ResolvedWorkflow, selection map[string]ContextArtifact) {
			selection["source"] = ContextArtifact{Namespace: "work", Name: "archive", Required: true}
		}},
		{"material set", func(w ResolvedWorkflow, _ map[string]ContextArtifact) {
			w.Inputs["archive"] = ArtifactSlot{MaterialSet: true, Required: true}
		}},
		{"missing input", func(_ ResolvedWorkflow, selection map[string]ContextArtifact) {
			delete(selection, "project_report")
		}},
		{"extra input", func(_ ResolvedWorkflow, selection map[string]ContextArtifact) {
			selection["trace"] = selection["source"]
		}},
		{"unrelated report", func(_ ResolvedWorkflow, selection map[string]ContextArtifact) {
			selection["project_report"] = ContextArtifact{Namespace: "work", Name: "trace", Required: true}
		}},
		{"optional selection", func(_ ResolvedWorkflow, selection map[string]ContextArtifact) {
			selection["dependency_report"] = ContextArtifact{Namespace: "work", Name: "a"}
		}},
		{"swapped roles", func(_ ResolvedWorkflow, selection map[string]ContextArtifact) {
			selection["project_report"], selection["dependency_report"] = selection["dependency_report"], selection["project_report"]
		}},
		{"same report twice", func(w ResolvedWorkflow, selection map[string]ContextArtifact) {
			results := w.Stages["reports"].Result.Artifacts
			results["project_report"] = results["dependency_report"]
			selection["project_report"] = selection["dependency_report"]
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			selected := ArtifactSlot{Required: true, ProjectMaterial: new(true)}
			selection := map[string]ContextArtifact{
				"source":            {Namespace: "inputs", Name: "archive", Required: true},
				"dependency_report": {Namespace: "work", Name: "a", Required: true},
				"project_report":    {Namespace: "work", Name: "b", Required: true},
			}
			w := ResolvedWorkflow{
				Inputs:  map[string]ArtifactSlot{"archive": {Required: true}},
				Outputs: map[string]ArtifactSlot{"first": selected, "second": selected, "third": selected},
				Stages: map[string]ResolvedStage{
					"reports": {
						Result: StageResultContract{Artifacts: map[string]ArtifactSlot{
							"dependency_report": {From: &ArtifactBinding{"work", "a"}, Required: true},
							"project_report":    {From: &ArtifactBinding{"work", "b"}, Required: true},
						}},
						WorkflowOutputs: map[string]string{"first": "dependency_report", "second": "project_report"},
					},
					"record": {
						Operation:       &ServerOperationConfig{Ref: contracts.ArtifactManifest},
						Context:         StageContext{Artifacts: selection},
						Result:          StageResultContract{Artifacts: map[string]ArtifactSlot{"manifest": {From: &ArtifactBinding{"work", "c"}, Required: true}}},
						WorkflowOutputs: map[string]string{"third": "manifest"},
					},
				},
			}
			if tc.mutate != nil {
				tc.mutate(w, selection)
			}
			if err := validateProjectMaterials(w); (err != nil) != (tc.mutate != nil) {
				t.Fatalf("unexpected resolution: %v", err)
			}
		})
	}
}

func TestDocumentPublicationRoles(t *testing.T) {
	doc := WorkspaceDocument{Artifact: "seed", Target: "openapi", Toolset: "openapi@1", ProjectOutput: "openapi"}
	author := ResolvedStage{
		Context: StageContext{Documents: []WorkspaceDocument{doc}, Artifacts: map[string]ContextArtifact{"seed": {Namespace: "inputs", Name: "existing"}}},
		Agents:  map[string]ResolvedAgentBinding{"builder": {Namespace: "builder"}},
		Result: StageResultContract{Artifacts: map[string]ArtifactSlot{
			"document": {Required: true, From: &ArtifactBinding{"builder", "openapi"}, MediaTypes: []string{"application/yaml"}},
			"progress": {Required: true, From: &ArtifactBinding{"builder", "progress"}, MediaTypes: []string{"application/json"}},
		}},
	}
	workflow := ResolvedWorkflow{EntryStage: "start", Inputs: map[string]ArtifactSlot{"existing": {}}, Outputs: map[string]ArtifactSlot{"openapi": {Primary: true, ProjectMaterial: new(true), MediaTypes: []string{"application/yaml"}}}, Stages: map[string]ResolvedStage{"start": author}}
	if err := validateProjectMaterials(workflow); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name   string
		change func(ResolvedWorkflow)
	}{
		{"private", func(w ResolvedWorkflow) { w.Outputs["openapi"] = ArtifactSlot{Primary: true} }},
		{"user input", func(w ResolvedWorkflow) { w.Inputs["existing"] = ArtifactSlot{SourceScope: "user"} }},
		{"prior required", func(w ResolvedWorkflow) { w.Stages["again"] = author }},
		{"different producer", func(w ResolvedWorkflow) { w.Stages["start"].Result.Artifacts["progress"].From.Namespace = "other" }},
		{"missing document", func(w ResolvedWorkflow) { delete(w.Stages["start"].Result.Artifacts, "document") }},
		{"redirect", func(w ResolvedWorkflow) { w.Stages["start"].Context.Documents[0].ProjectOutput = "unrelated" }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			w := workflow.Clone()
			tc.change(w)
			if validateProjectMaterials(w) == nil {
				t.Fatal("unexpected Project write authority")
			}
		})
	}
	for _, invalid := range []string{`{"projectOutput":null}`, `{"projectOutput":""}`, `{"projectOutput":true}`} {
		if json.Unmarshal([]byte(invalid), &WorkspaceDocument{}) == nil {
			t.Fatalf("accepted %s", invalid)
		}
	}
}
