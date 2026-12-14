package contractstest

import (
	"encoding/json"
	"strings"
	"testing"
)

// ProjectMaterialCase is shared with the UI reader of Workflow outputs.
type ProjectMaterialCase struct {
	Name, Location  string
	Fields          map[string]any
	Valid, Eligible bool
}

func ProjectMaterialCases(t *testing.T) []ProjectMaterialCase {
	t.Helper()
	var cases []ProjectMaterialCase
	if err := json.Unmarshal(ReadFile(t, "api", "testdata", "project-material.json"), &cases); err != nil || len(cases) == 0 {
		t.Fatalf("project material cases: %v", err)
	}
	return cases
}

// Manifest inserts the case into the multiline artifact-copy test Workflow.
func (tc ProjectMaterialCase) Manifest(t *testing.T, data string) string {
	t.Helper()
	anchor := map[string]string{"output": "    result:", "input": "    source:", "result": "          copied:"}[tc.Location]
	target := "\n" + anchor + "\n"
	if anchor == "" || strings.Count(data, target) != 1 {
		t.Fatalf("missing unique target %q", anchor)
	}
	replacement := target
	for k, v := range tc.Fields {
		text, err := json.Marshal(v)
		if err != nil {
			t.Fatal(err)
		}
		replacement += strings.Repeat(" ", len(anchor)-len(strings.TrimSpace(anchor))+2) + k + ": " + string(text) + "\n"
	}
	return strings.Replace(data, target, replacement, 1)
}
