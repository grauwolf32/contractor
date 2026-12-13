package config

import (
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"go.yaml.in/yaml/v4"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
)

func TestMaterialDeclarationsRejectNullAndUnknownFields(t *testing.T) {
	for _, input := range []string{"documents: null", "workspace: {files: null}", "workspace: {sets: null}", "workspace: {sources: null}",
		"workspace: {files: [{output: null}]}", "workspace: {files: [{output: ''}]}", "workspace: {sets: [{output: revised}]}", "workspace: {files: [{unknown: true}]}", "documents: [{unknown: true}]"} {
		var context stageContextSource
		if err := yaml.Load([]byte(input), &context); err == nil {
			t.Fatalf("accepted %q", input)
		}
	}
}

func TestResolveWorkspaceContextAndExportContract(t *testing.T) {
	t.Parallel()
	required, optional := true, false
	artifacts := map[string]contextArtifactSource{
		"backend":        {Namespace: "inputs", Name: "backend", Required: &required},
		"frontend":       {Namespace: "inputs", Name: "frontend", Required: &required},
		"previous_state": {Namespace: "analysis", Name: "workspace_state", Required: &optional},
	}
	context, err := resolveStageContext(&stageContextSource{
		Artifacts: &artifacts,
		Workspace: &workspaceContextSource{
			Mode: "overlay",
			Sources: []workspaceSource{
				{Artifact: "backend", Target: "backend"},
				{Artifact: "frontend", Target: "frontend"},
			},
			State:  &workspaceStateInput{Artifact: "previous_state"},
			Export: &workspaceExport{State: "workspace_state", Diff: "workspace_diff"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	want := &resolved.WorkspaceContext{
		Mode: contracts.WorkspaceModeOverlay,
		Sources: []resolved.WorkspaceSource{
			{Artifact: "backend", Target: "backend"},
			{Artifact: "frontend", Target: "frontend"},
		},
		State:  &resolved.WorkspaceStateInput{Artifact: "previous_state"},
		Export: &resolved.WorkspaceExport{State: "workspace_state", Diff: "workspace_diff"},
	}
	if !reflect.DeepEqual(context.Workspace, want) {
		t.Fatalf("workspace = %+v, want %+v", context.Workspace, want)
	}
	result := resolved.StageResultContract{Artifacts: map[string]resolved.ArtifactSlot{
		"workspace_state": {Required: true, MediaTypes: []string{"application/vnd.contractor.workspace-overlay+json"}},
		"workspace_diff":  {Required: true, MediaTypes: []string{"text/x-diff"}},
	}}
	agents := workspaceAgents("workspace-changes")
	if err := resolved.ValidateStageWorkspace(context, result, agents); err != nil {
		t.Fatalf("valid workspace contract: %v", err)
	}
	if err := validateStageResultBindings(result, context.Workspace, agents); err != nil {
		t.Fatalf("valid Runtime-owned result bindings: %v", err)
	}
	badBinding := result
	badBinding.Artifacts = resolved.CloneArtifactSlots(result.Artifacts)
	state := badBinding.Artifacts["workspace_state"]
	state.From = &resolved.ArtifactBinding{Namespace: "worker", Name: "workspace_state"}
	badBinding.Artifacts["workspace_state"] = state
	if err := validateStageResultBindings(badBinding, context.Workspace, agents); err == nil ||
		!strings.Contains(err.Error(), "must be omitted") {
		t.Fatalf("Runtime-owned result binding error = %v", err)
	}

	stage := resolved.ResolvedWorkflow{Stages: map[string]resolved.ResolvedStage{"copy": {Context: context}}}.Clone().Stages["copy"]
	stage.Context.Workspace.Sources[0].Target = "mutated"
	stage.Context.Workspace.Export.State = "mutated"
	if context.Workspace.Sources[0].Target != "backend" || context.Workspace.Export.State != "workspace_state" {
		t.Fatal("Clone aliases workspace state")
	}
}

func TestWorkspaceContextRejectsAliasesTargetsAndModeMismatch(t *testing.T) {
	t.Parallel()
	required := true
	artifacts := map[string]contextArtifactSource{
		"source": {Namespace: "inputs", Name: "source", Required: &required},
	}
	cases := []struct {
		name      string
		workspace workspaceContextSource
		fragment  string
	}{
		{"unknown alias", workspaceContextSource{Mode: "direct", Sources: []workspaceSource{{Artifact: "missing", Target: ""}}}, "unknown context artifact"},
		{"overlap", workspaceContextSource{Mode: "direct", Sources: []workspaceSource{{Artifact: "source", Target: "app"}, {Artifact: "source", Target: "app/api"}}}, "non-overlapping"},
		{"root overlap", workspaceContextSource{Mode: "direct", Sources: []workspaceSource{{Artifact: "source", Target: ""}, {Artifact: "source", Target: "app"}}}, "non-overlapping"},
		{"traversal", workspaceContextSource{Mode: "direct", Sources: []workspaceSource{{Artifact: "source", Target: "../app"}}}, "invalid component"},
		{"backslash", workspaceContextSource{Mode: "direct", Sources: []workspaceSource{{Artifact: "source", Target: `app\api`}}}, "relative POSIX"},
		{"direct export", workspaceContextSource{Mode: "direct", Sources: []workspaceSource{{Artifact: "source", Target: ""}}, Export: &workspaceExport{State: "state", Diff: "diff"}}, "requires overlay"},
		{"same export", workspaceContextSource{Mode: "overlay", Sources: []workspaceSource{{Artifact: "source", Target: ""}}, Export: &workspaceExport{State: "same", Diff: "same"}}, "must be distinct"},
	}
	for _, test := range cases {
		t.Run(test.name, func(t *testing.T) {
			_, err := resolveStageContext(&stageContextSource{Artifacts: &artifacts, Workspace: &test.workspace})
			if err == nil || !strings.Contains(err.Error(), test.fragment) {
				t.Fatalf("error = %v, want fragment %q", err, test.fragment)
			}
		})
	}
	optional := false
	optionalArtifacts := map[string]contextArtifactSource{
		"source": {Namespace: "inputs", Name: "source", Required: &optional},
	}
	_, err := resolveStageContext(&stageContextSource{
		Artifacts: &optionalArtifacts,
		Workspace: &workspaceContextSource{
			Mode: "direct", Sources: []workspaceSource{{Artifact: "source", Target: ""}},
		},
	})
	if err == nil || !strings.Contains(err.Error(), "required context artifact") {
		t.Fatalf("optional source error = %v", err)
	}
}

func TestOptionalSourceReaderWorkspace(t *testing.T) {
	t.Parallel()
	artifacts := map[string]contextArtifactSource{
		"source": {Namespace: "inputs", Name: "source", Required: new(bool)},
	}
	ctx, err := resolveStageContext(&stageContextSource{Artifacts: &artifacts, Workspace: &workspaceContextSource{
		Mode: "overlay", Sources: []workspaceSource{{Artifact: "source"}},
	}})
	if err != nil {
		t.Fatal(err)
	}
	reader := workspaceAgents("source-analysis")
	validate := func(c resolved.StageContext) error {
		return resolved.ValidateStageWorkspace(c, resolved.StageResultContract{}, reader)
	}
	if err := validate(ctx); err != nil {
		t.Fatal(err)
	}
	if validate(resolved.StageContext{}) == nil {
		t.Fatal("undeclared workspace accepted")
	}
	ctx.Workspace.Mode = contracts.WorkspaceModeDirect
	if validate(ctx) == nil {
		t.Fatal("direct workspace accepted")
	}
	ctx.Workspace.Mode = contracts.WorkspaceModeOverlay
	ctx.Workspace.State = &resolved.WorkspaceStateInput{Artifact: "state"}
	if validate(ctx) == nil {
		t.Fatal("optional input allowed with imported state")
	}
	ctx.Workspace.State = nil
	ctx.Workspace.Sources = append(ctx.Workspace.Sources, resolved.WorkspaceSource{Artifact: "other", Target: "second"})
	if validate(ctx) == nil {
		t.Fatal("optional input allowed with another source")
	}
	ctx.Workspace.Sources = ctx.Workspace.Sources[:1]
	reader["second"] = workspaceAgents("filesystem")["worker"]
	if validate(ctx) == nil {
		t.Fatal("optional input allowed for a required workspace consumer")
	}
}

func TestWorkspaceToolsetAndResultCrossValidation(t *testing.T) {
	t.Parallel()
	overlay := resolved.StageContext{Artifacts: map[string]resolved.ContextArtifact{}, Workspace: &resolved.WorkspaceContext{
		Mode: contracts.WorkspaceModeOverlay, Sources: []resolved.WorkspaceSource{{Artifact: "source", Target: ""}},
		Export: &resolved.WorkspaceExport{State: "state", Diff: "diff"},
	}}
	validResult := resolved.StageResultContract{Artifacts: map[string]resolved.ArtifactSlot{
		"state": {MediaTypes: []string{"application/vnd.contractor.workspace-overlay+json"}},
		"diff":  {MediaTypes: []string{"text/x-diff"}},
	}}
	if err := resolved.ValidateStageWorkspace(resolved.StageContext{Artifacts: map[string]resolved.ContextArtifact{}}, resolved.StageResultContract{}, workspaceAgents("filesystem")); err == nil {
		t.Fatal("filesystem Toolset without workspace was accepted")
	}
	if err := resolved.ValidateStageWorkspace(resolved.StageContext{Artifacts: map[string]resolved.ContextArtifact{}}, resolved.StageResultContract{}, workspaceAgents("openapi")); err == nil ||
		!strings.Contains(err.Error(), "workspace-dependent Toolsets require context.workspace") {
		t.Fatalf("openapi@1 without workspace error = %v", err)
	}
	if err := resolved.ValidateStageWorkspace(resolved.StageContext{Artifacts: map[string]resolved.ContextArtifact{}}, resolved.StageResultContract{}, workspaceAgents("code-analysis")); err == nil ||
		!strings.Contains(err.Error(), "workspace-dependent Toolsets require context.workspace") {
		t.Fatalf("code-analysis@1 without workspace error = %v", err)
	}
	if err := resolved.ValidateStageWorkspace(resolved.StageContext{Artifacts: map[string]resolved.ContextArtifact{}}, resolved.StageResultContract{}, workspaceAgents("taint-annotations")); err == nil ||
		!strings.Contains(err.Error(), "workspace-dependent Toolsets require context.workspace") {
		t.Fatalf("taint-annotations@1 without workspace error = %v", err)
	}
	direct := overlay
	directWorkspace := *overlay.Workspace
	directWorkspace.Mode = contracts.WorkspaceModeDirect
	directWorkspace.Export = nil
	direct.Workspace = &directWorkspace
	if err := resolved.ValidateStageWorkspace(direct, resolved.StageResultContract{}, workspaceAgents("code-analysis")); err != nil {
		t.Fatalf("code-analysis@1 with direct workspace was rejected: %v", err)
	}
	if err := resolved.ValidateStageWorkspace(direct, resolved.StageResultContract{}, workspaceAgents("taint-annotations")); err != nil {
		t.Fatalf("taint-annotations@1 with direct workspace was rejected: %v", err)
	}
	if err := resolved.ValidateStageWorkspace(direct, resolved.StageResultContract{}, workspaceAgents("workspace-changes")); err == nil {
		t.Fatal("workspace-changes@1 with direct mode was accepted")
	}
	if err := resolved.ValidateStageWorkspace(direct, resolved.StageResultContract{}, workspaceAgents("security-findings-trace")); err == nil {
		t.Fatal("trace findings with direct mode were accepted")
	}
	for _, name := range []string{"state", "diff"} {
		missing := resolved.StageResultContract{Artifacts: resolved.CloneArtifactSlots(validResult.Artifacts)}
		delete(missing.Artifacts, name)
		if err := resolved.ValidateStageWorkspace(overlay, missing, workspaceAgents("workspace-changes")); err == nil || !strings.Contains(err.Error(), "export."+name) {
			t.Fatalf("missing export %s: %v", name, err)
		}
		slot := validResult.Artifacts[name]
		slot.From = &resolved.ArtifactBinding{Namespace: "worker", Name: "file"}
		missing.Artifacts[name] = slot
		if err := validateStageResultBindings(missing, overlay.Workspace, nil); err == nil || !strings.Contains(err.Error(), "Runtime-owned") {
			t.Fatalf("export with producer %s: %v", name, err)
		}
	}
	badResult := validResult
	badResult.Artifacts = resolved.CloneArtifactSlots(validResult.Artifacts)
	badResult.Artifacts["state"] = resolved.ArtifactSlot{MediaTypes: []string{"application/json"}}
	if err := resolved.ValidateStageWorkspace(overlay, badResult, workspaceAgents("workspace-changes")); err == nil {
		t.Fatal("overlay export with incorrect result media type was accepted")
	}
	if err := resolved.ValidateStageWorkspace(overlay, validResult, workspaceAgents("workspace-changes")); err != nil {
		t.Fatalf("valid workspace Toolset/result contract: %v", err)
	}
}

func TestWorkflowPublicationRequiresWorkspaceForCodeTools(t *testing.T) {
	t.Parallel()
	for _, test := range []struct{ ref, tool string }{
		{"code-analysis@1", "search_def"},
		{"taint-annotations@1", "annotate_trace"},
	} {
		t.Run(test.ref, func(t *testing.T) {
			t.Parallel()
			root := copyCoreFixture(t)
			path := filepath.Join(root, "agent-templates/artifact_builder.yaml")
			replaceFile(t, path, `    - ref: run-artifacts@1
      tools:
        - list_artifacts
        - read_artifact
        - write_artifact`, "    - ref: "+test.ref+"\n      tools: ["+test.tool+"]")
			snapshot, err := LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed"))
			if err == nil || snapshot != nil || !strings.Contains(err.Error(), "workspace-dependent Toolsets require context.workspace") {
				t.Fatalf("Load() = (%v, %v), want workspace error", snapshot, err)
			}
		})
	}
}

func workspaceAgents(toolsetID string) map[string]resolved.ResolvedAgentBinding {
	return map[string]resolved.ResolvedAgentBinding{
		"worker": {Template: contracts.ResolvedAgentTemplate{Toolsets: []contracts.ToolsetSelection{{
			Ref: contracts.ToolsetRef{ToolsetID: toolsetID, Version: "1"}, Tools: []string{"tool"},
		}}}},
	}
}
