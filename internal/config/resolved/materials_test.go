package resolved

import (
	"fmt"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts"
)

func materialStage() ResolvedStage {
	return ResolvedStage{
		Planner: PlannerRef{PlannerID: "passthrough", Version: "1"},
		Context: StageContext{
			Artifacts: map[string]ContextArtifact{
				"src":      {Namespace: "inputs", Name: "source", Required: true},
				"notes":    {Namespace: "analysis", Name: "dependencies"},
				"baseline": {Namespace: "inputs", Name: "document"},
			},
			Workspace: &WorkspaceContext{Mode: "overlay", Sources: []WorkspaceSource{{Artifact: "src"}}, Files: []WorkspaceSource{{Artifact: "notes", Target: ".materials/notes.md"}}},
			Documents: []WorkspaceDocument{{Artifact: "baseline", Toolset: "openapi@1", Target: "openapi"}},
		},
		Agents: map[string]ResolvedAgentBinding{"builder": {Namespace: "out", Template: contracts.ResolvedAgentTemplate{
			Runtime:        contracts.WorkerRuntimeRef{RuntimeID: "adk", Version: "1"},
			SandboxProfile: contracts.SandboxProfileRef{SandboxProfileID: "local-workdir", Version: "1"},
			Toolsets: []contracts.ToolsetSelection{
				{Ref: contracts.ToolsetRef{ToolsetID: "filesystem", Version: "1"}, Tools: []string{"read_file"}},
				{Ref: contracts.ToolsetRef{ToolsetID: "openapi", Version: "1"}, Tools: []string{"upsert_openapi_path"}},
			},
		}}},
	}
}

func TestMaterialDeclarations(t *testing.T) {
	stage := materialStage()
	if err := validateStageMaterials(stage); err != nil {
		t.Fatal(err)
	}
	reject := func(s ResolvedStage) {
		t.Helper()
		if validateStageMaterials(s) == nil {
			t.Fatal("invalid material profile accepted")
		}
	}
	wrongPlanner := cloneStage(stage)
	wrongPlanner.Planner = PlannerRef{PlannerID: "streamline", Version: "1"}
	reject(wrongPlanner)
	extraWorker := cloneStage(stage)
	extraWorker.Agents["other"] = extraWorker.Agents["builder"]
	reject(extraWorker)
	for _, change := range []func(*StageContext){
		func(c *StageContext) { c.Documents[0].Toolset = "likec4@1" },
		func(c *StageContext) { c.Documents[0].Target = "other" },
		func(c *StageContext) { c.Documents = nil },
		func(c *StageContext) { c.Documents[0].Artifact = "missing" },
		func(c *StageContext) { c.Artifacts["notes"] = c.Artifacts["baseline"] },
		func(c *StageContext) { c.Artifacts["notes"] = ContextArtifact{Namespace: "out", Name: "openapi"} },
		func(c *StageContext) { c.Artifacts["notes"] = ContextArtifact{Namespace: "skills", Name: "secret"} },
		func(c *StageContext) { c.Workspace.Files[0].Target = "../other" },
		func(c *StageContext) { c.Workspace.Files[0].Target = "" },
		func(c *StageContext) { c.Workspace.Files[0].Artifact = "missing" },
		func(c *StageContext) { c.Workspace = nil },
	} {
		s := cloneStage(stage)
		change(&s.Context)
		reject(s)
	}
	for _, pair := range [][2]string{{"openapi", "read_openapi_document"}, {"run-artifacts", "read_artifact"}, {"run-artifacts", "list_artifacts"}, {"text-artifacts", "write_text_artifact"}, {"edit-files", "write_file"}, {"code-execution", "exec"}} {
		s := cloneStage(stage)
		a := s.Agents["builder"]
		a.Template.Toolsets = append(a.Template.Toolsets, contracts.ToolsetSelection{Ref: contracts.ToolsetRef{ToolsetID: pair[0], Version: "1"}, Tools: []string{pair[1]}})
		s.Agents["builder"] = a
		reject(s)
	}
	w := stage.Context.Workspace
	for i := 1; i < contracts.MaxWorkspaceFiles; i++ {
		alias := fmt.Sprintf("file%d", i)
		stage.Context.Artifacts[alias] = ContextArtifact{Namespace: "inputs", Name: alias}
		w.Files = append(w.Files, WorkspaceSource{Artifact: alias, Target: alias})
	}
	if err := validateStageMaterials(stage); err != nil {
		t.Fatal(err)
	}
	w.Files[1].Target = ".materials/notes.md/nested"
	reject(stage)
	w.Files[1].Target = "file1"
	stage.Context.Artifacts["extra"] = ContextArtifact{Namespace: "inputs", Name: "extra"}
	w.Files = append(w.Files, WorkspaceSource{Artifact: "extra", Target: "extra"})
	reject(stage)
}
