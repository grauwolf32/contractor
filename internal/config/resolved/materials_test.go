package resolved

import (
	"fmt"
	"strings"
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
			Workspace: &WorkspaceContext{Mode: "overlay", Sources: []WorkspaceSource{{Artifact: "src"}}, Files: []WorkspaceFile{{Artifact: "notes", Target: ".materials/notes.md"}}},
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
		w.Files = append(w.Files, WorkspaceFile{Artifact: alias, Target: alias})
	}
	if err := validateStageMaterials(stage); err != nil {
		t.Fatal(err)
	}
	w.Files[1].Target = ".materials/notes.md/nested"
	reject(stage)
	w.Files[1].Target = "file1"
	stage.Context.Artifacts["extra"] = ContextArtifact{Namespace: "inputs", Name: "extra"}
	w.Files = append(w.Files, WorkspaceFile{Artifact: "extra", Target: "extra"})
	reject(stage)
}

func TestWorkspaceSetTargetsReserveMemberName(t *testing.T) {
	stage := materialStage()
	stage.Context.Artifacts["refs"] = ContextArtifact{Namespace: "inputs", Name: "refs", Required: true}
	w := stage.Context.Workspace
	for _, target := range []string{strings.Repeat("x/", 30) + "x", strings.Repeat("x", 945)} {
		w.Sets = []WorkspaceSource{{Artifact: "refs", Target: target}}
		if err := validateStageMaterials(stage); err != nil {
			t.Fatal(err)
		}
		w.Sets[0].Target += "/x"
		if validateStageMaterials(stage) == nil {
			t.Error("accepted a directory without room for a generated filename")
		}
	}
}

func TestLikeC4MaterialOutputsAndSources(t *testing.T) {
	stage := materialStage()
	w := stage.Context.Workspace
	w.Sources = []WorkspaceSource{}
	w.Sets = []WorkspaceSource{{Artifact: "notes", Target: "references"}}
	w.Files = []WorkspaceFile{{Artifact: "src", Target: "notes.md", Output: "revised"}}
	stage.Context.Artifacts["notes"] = ContextArtifact{Namespace: "inputs", Name: "references"}
	stage.Context.Documents = []WorkspaceDocument{{Artifact: "baseline", Toolset: "likec4@1", Target: "architecture"}}
	tools := stage.Agents["builder"].Template.Toolsets
	tools[0].Tools = []string{"read_file", "save_file"}
	tools[1] = contracts.ToolsetSelection{Ref: contracts.ToolsetRef{ToolsetID: "likec4", Version: "1"}, Tools: []string{"append_likec4", "check_likec4_views"}}
	stage.Result.Artifacts = map[string]ArtifactSlot{"revised": {Required: true, From: &ArtifactBinding{Namespace: "out", Name: "revised"}}}
	if err := validateStageMaterials(stage); err != nil {
		t.Fatal(err)
	}
	clone := cloneStage(stage)
	if clone.Context.Workspace.Sources == nil {
		t.Fatal("clone dropped empty sources array")
	}
	for name, change := range map[string]func(ResolvedStage){
		"overlap":       func(s ResolvedStage) { s.Context.Workspace.Sets[0].Target = "notes.md/group" },
		"invalid alias": func(s ResolvedStage) { s.Context.Workspace.Sets[0].Artifact = "missing" },
		"not a Workflow input": func(s ResolvedStage) {
			s.Context.Artifacts["notes"] = ContextArtifact{Namespace: "previous", Name: "selection"}
		},
		"missing output":    func(s ResolvedStage) { delete(s.Result.Artifacts, "revised") },
		"other agent":       func(s ResolvedStage) { s.Result.Artifacts["revised"].From.Namespace = "other" },
		"output mismatch":   func(s ResolvedStage) { s.Result.Artifacts["revised"].From.Name = "other" },
		"optional editable": func(s ResolvedStage) { s.Context.Workspace.Files[0].Artifact = "notes"; s.Context.Workspace.Sets = nil },
		"no save":           func(s ResolvedStage) { s.Agents["builder"].Template.Toolsets[0].Tools = []string{"read_file"} },
		"no editable":       func(s ResolvedStage) { s.Context.Workspace.Files[0].Output = "" },
		"wrong target":      func(s ResolvedStage) { s.Context.Documents[0].Target = "openapi" },
		"reset": func(s ResolvedStage) {
			s.Agents["builder"].Template.Toolsets[1].Tools = []string{"append_likec4", "write_likec4"}
		},
		"document collision": func(s ResolvedStage) {
			s.Context.Workspace.Files[0].Output = "architecture"
			s.Result.Artifacts["architecture"] = ArtifactSlot{From: &ArtifactBinding{Namespace: "out", Name: "architecture"}}
		},
	} {
		t.Run(name, func(t *testing.T) {
			s := cloneStage(stage)
			change(s)
			if validateStageMaterials(s) == nil {
				t.Fatal("invalid combination accepted")
			}
		})
	}
	stage.Context.Documents = nil
	a := stage.Agents["builder"]
	a.Template.Toolsets = a.Template.Toolsets[:1]
	stage.Agents["builder"] = a
	w.Sets = nil
	if err := validateStageMaterials(stage); err != nil {
		t.Fatal("single editable file", err)
	}
	w.Sets = []WorkspaceSource{{Artifact: "notes", Target: "references"}}
	w.Files = nil
	tools[0].Tools = []string{"read_file"}
	if err := validateStageMaterials(stage); err != nil {
		t.Fatal("single material set", err)
	}
}
