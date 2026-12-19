package config

import (
	"encoding/json"
	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
	"path/filepath"
	"testing"
)

func TestSharedMCPCatalogSelections(t *testing.T) {
	var cases struct {
		Selections []struct {
			Name, Ref string
			Tools     []string
			Valid     bool
		}
	}
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "mcp-gateway", "selection-and-capability-cases.json"), &cases); err != nil {
		t.Fatal(err)
	}
	l := &loader{}
	for _, c := range cases.Selections {
		t.Run(c.Name, func(t *testing.T) {
			source := []toolsetSelectionSource{{Ref: c.Ref, Tools: c.Tools}}
			got, err := l.resolveToolsets(&source)
			if (err == nil) != c.Valid {
				t.Fatalf("accepted=%v want=%v: %v", err == nil, c.Valid, err)
			}
			if c.Valid && len(got) != 1 {
				t.Fatal("lost exact selection")
			}
		})
	}
	source := []toolsetSelectionSource{{Ref: "mcp@1", Tools: []string{"read_artifact"}}, {Ref: "run-artifacts@1", Tools: []string{"read_artifact"}}}
	if _, err := l.resolveToolsets(&source); err == nil {
		t.Fatal("native collision accepted")
	}
	root := copyCoreFixture(t)
	replaceFile(t, filepath.Join(root, "agent-templates/artifact_builder.yaml"), "ref: run-artifacts@1", "ref: mcp@1")
	replaceFile(t, filepath.Join(root, "agent-templates/artifact_builder.yaml"), "tools:\n        - list_artifacts\n        - read_artifact\n        - write_artifact", "tools: [docs-lookup]")
	if _, err := LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed")); err != nil {
		t.Fatal(err)
	}
}
