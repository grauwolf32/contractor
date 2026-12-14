package config

import (
	"encoding/json"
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
