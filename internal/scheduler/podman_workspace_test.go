package scheduler

import (
	"path/filepath"
	"testing"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/configload"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/runstore"
)

func TestPodmanWorkspaceRequirementsStayBindingSpecific(t *testing.T) {
	snapshot, _, err := configload.LoadUnionReadOnly("../../testdata/configs", filepath.Join(t.TempDir(), "managed"))
	if err != nil {
		t.Fatal(err)
	}
	workflow, err := snapshot.Workflow("artifact-copy@1")
	if err != nil {
		t.Fatal(err)
	}
	stage := workflow.Stages[workflow.EntryStage]
	ordinary := stage.Agents["builder"]
	container := ordinary
	container.Namespace = "executor"
	container.Template.SandboxProfile = contracts.SandboxProfileRef{SandboxProfileID: "podman", Version: "1"}
	stage.SandboxEnvironment = resolved.SandboxEnvironment{Ref: "python@1", ARM64: "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}
	stage.Agents["executor"] = container
	stage.ExecutionConfig.Agents["executor"] = stage.ExecutionConfig.Agents["builder"]
	stage.Context.Workspace = &resolved.WorkspaceContext{Mode: contracts.WorkspaceModeDirect, Sources: []resolved.WorkspaceSource{{Artifact: "source", Target: ""}}}
	revision := "revision-source"
	context := runstore.StageContextSnapshot{Artifacts: map[string]runstore.PinnedContextArtifact{
		"source": {Required: true, Artifact: &contracts.ArtifactRef{Namespace: "inputs", Name: "source", Revision: &revision}},
	}}
	bindings, err := bindingRequirements(stage, nil, context)
	if err != nil {
		t.Fatal(err)
	}
	if len(bindings) != 2 {
		t.Fatalf("bindings = %d", len(bindings))
	}
	memory := &contracts.WorkspaceCapabilities{Storage: contracts.WorkspaceStorageMemory, Modes: []contracts.WorkspaceMode{contracts.WorkspaceModeDirect}}
	local := *memory
	local.Storage = contracts.WorkspaceStorageLocal
	for _, binding := range bindings {
		if binding.Workspace == nil || *binding.Workspace.Sources[0].Artifact.Revision != revision {
			t.Fatal("workspace pin lost")
		}
		podman := binding.AgentTemplate.SandboxProfile.SandboxProfileID == "podman"
		if (binding.SandboxEnvironment == stage.SandboxEnvironment) != podman {
			t.Fatal("environment escaped its binding")
		}
		if resolved.SandboxWorkspaceCompatible(binding.AgentTemplate, binding.Workspace, memory) == podman {
			t.Fatal("incorrect memory placement")
		}
		if !resolved.SandboxWorkspaceCompatible(binding.AgentTemplate, binding.Workspace, &local) {
			t.Fatal("local placement rejected")
		}
	}
}
