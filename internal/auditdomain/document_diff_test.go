package auditdomain

import (
	"encoding/json"
	"testing"
)

func TestDocumentComparisonUsesResolvedContent(t *testing.T) {
	before := []byte(`{"openapi":"3.1.0","paths":{"/a":{"get":{"responses":{}}},"/b":{"post":{"operationId":"old"}},"/gone":{"put":{}}}}`)
	after := []byte("openapi: 3.1.0\npaths:\n  /b:\n    post: {operationId: new}\n  /a:\n    get: {responses: {}}\n  /new:\n    get: {}\n")
	raw, report, err := CompareOpenAPI(t.Context(), before, "application/json", after, "application/yaml")
	var diff documentComparison
	if err != nil || json.Unmarshal(raw, &diff) != nil || len(diff.Added) != 1 || len(diff.Removed) != 1 || len(diff.Changed) != 1 || diff.Changed[0] != "POST /b" || diff.Unchanged != 1 || len(report) == 0 {
		t.Fatalf("%s %v", raw, err)
	}
	raw, _, err = CompareOpenAPI(t.Context(), nil, "", after, "application/yaml")
	if err != nil || json.Unmarshal(raw, &diff) != nil || diff.Baseline || len(diff.Added) != 0 {
		t.Fatalf("no baseline: %s %v", raw, err)
	}
	if _, _, err := CompareOpenAPI(t.Context(), []byte("{}"), "application/json", after, "application/yaml"); err == nil {
		t.Fatal("invalid baseline")
	}
}
