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
