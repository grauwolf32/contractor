package config

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
)

func TestSharedWorkflowProjectMaterial(t *testing.T) {
	for _, tc := range contractstest.ProjectMaterialCases(t) {
		t.Run(tc.Name, func(t *testing.T) {
			root := copyCoreFixture(t)
			path := filepath.Join(root, "workflows/artifact_copy.yaml")
			writeFile(t, path, []byte(tc.Manifest(t, string(readFile(t, path)))))
			catalog, err := LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed"))
			if (err == nil) != tc.Valid {
				t.Fatalf("load: %v", err)
			}
			if !tc.Valid {
				return
			}
			w, err := catalog.Workflow("artifact-copy@1")
			if err != nil || w.Outputs["result"].IsProjectMaterial() != tc.Eligible {
				t.Fatalf("eligibility: %v %v", w.Outputs, err)
			}
			raw, err := json.Marshal(w)
			if err != nil {
				t.Fatal(err)
			}
			pinned, err := resolved.DecodeResolvedWorkflowSnapshot(raw)
			if err != nil || pinned.Outputs["result"].IsProjectMaterial() != tc.Eligible {
				t.Fatalf("pinned: %v %v", pinned.Outputs, err)
			}
		})
	}
}

func TestWorkflowProjectMaterialRejectsConflictingMappings(t *testing.T) {
	root := copyCoreFixture(t)
	path := filepath.Join(root, "workflows/artifact_copy.yaml")
	replaceFile(t, path, "  outputs:\n", "  outputs:\n    alias: {required: true, projectMaterial: true, mediaTypes: [text/plain]}\n")
	replaceFile(t, path, "      workflowOutputs:\n", "      workflowOutputs:\n        alias: copied\n")
	w, err := LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed"))
	if err == nil || w != nil || !strings.Contains(err.Error(), "conflicting alias") {
		t.Fatalf("expected conflicting alias rejection: %v", err)
	}
}

func TestWorkspaceDirectoryRunOutput(t *testing.T) {
	root := filepath.Join(t.TempDir(), "config")
	if err := os.CopyFS(root, os.DirFS(coreFixtureRoot)); err != nil {
		t.Fatal(err)
	}
	template := filepath.Join(root, "agent-templates/artifact_builder.yaml")
	replaceFile(t, template, "tools: [list_artifacts, read_artifact, write_artifact]", "tools: [write_directory_artifact]")
	path := filepath.Join(root, "workflows/artifact_copy.yaml")
	replaceFile(t, path, "      context:\n", "      context:\n        workspace:\n          mode: direct\n          sources: [{artifact: source, target: \"\"}]\n")
	replaceFile(t, path, "source: {required: true, mediaTypes: [text/plain]}", "source: {required: true, mediaTypes: [application/zip]}")
	replaceFile(t, path, "primary: true, mediaTypes: [text/plain]", "primary: true, mediaTypes: [application/zip]")
	replaceFile(t, path, "copied: {required: true, mediaTypes: [text/plain]", "copied: {required: true, mediaTypes: [application/zip]")
	catalog, err := LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed"))
	if err != nil {
		t.Fatal(err)
	}
	w, err := catalog.Workflow("artifact-copy@1")
	if err != nil {
		t.Fatal(err)
	}
	output := w.Outputs["result"]
	if !output.Required || !equalStrings(output.MediaTypes, []string{"application/zip"}) || output.ProjectMaterial != nil {
		t.Fatalf("expected an ordinary Run archive: %+v", output)
	}
}
