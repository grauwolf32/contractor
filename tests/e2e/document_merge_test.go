//go:build e2e

package e2e

import (
	"bytes"
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

// Exercise the shipped Workflow through the public API without a Runtime or
// model. Only ordinary Project artifacts cross the boundary between Runs.
func TestDocumentMergeAcrossProjectRuns(t *testing.T) {
	if testing.Short() || os.Getenv("CONTRACTOR_TEST_DATABASE_URL") == "" {
		t.Fatal("document merge process gate requires PostgreSQL and a full run")
	}
	root := repoRoot(t)
	h := startPlacementStackWithConfiguration(t, func(target string) {
		const name = "document_merge.yaml"
		data, err := os.ReadFile(filepath.Join(root, "configs", "workflows", name))
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(target, "workflows", name), data, 0600); err != nil {
			t.Fatal(err)
		}
	})
	var project projectResourceResponse
	h.decode(t, h.operations.request(http.MethodPost, "/v1/projects", map[string]any{
		"kind": "project", "name": "Documents", "description": "Independent edits",
	}, http.StatusCreated, map[string]string{"Idempotency-Key": "merge-project"}), &project)
	const media = "text/markdown"
	upload := func(name, content string) artifactRef {
		t.Helper()
		return uploadProjectScopeArtifact(t, h.operations.client, h.operations.baseURL, project.ProjectID, "docs", name, media, []byte(content))
	}
	base := upload("shared", "alpha\nmiddle\nomega\n")
	start := func(key string, current, proposal artifactRef) string {
		t.Helper()
		body, err := json.Marshal(map[string]any{
			"workflow": "document-merge@1", "parameters": map[string]string{},
			"artifacts": map[string]artifactRef{"base": base, "left": current, "right": proposal},
		})
		if err != nil {
			t.Fatal(err)
		}
		return postProjectRun(t, h.operations.client, h.operations.baseURL, project.ProjectID, key, body, false)
	}
	output := func(id, name string) string {
		t.Helper()
		return string(h.operations.request(http.MethodGet, "/v1/runs/"+id+"/artifacts/outputs/"+name, nil, http.StatusOK, nil))
	}
	result := func(id, want string) string {
		t.Helper()
		status := h.terminal(t, id, "succeeded")
		if len(status.Attempts) != 2 {
			t.Fatalf("got %d attempts, expected merge and review", len(status.Attempts))
		}
		for _, attempt := range status.Attempts {
			if attempt.PlannerStartedAt != nil || len(attempt.Resources) != 0 {
				t.Fatal("unexpected Planner or resources")
			}
		}
		got := output(id, "merged_document")
		if got != want {
			t.Fatalf("got %q, want %q", got, want)
		}
		return got
	}
	const shared = "/artifacts/docs/shared"
	path := "/v1/projects/" + project.ProjectID + shared
	adopt := func(current artifactRef, content string, expected int) artifactRef {
		t.Helper()
		r, err := http.NewRequest(http.MethodPut, h.operations.baseURL+path, bytes.NewBufferString(content))
		if err != nil {
			t.Fatal(err)
		}
		r.Header.Set("Authorization", "Bearer "+publicToken)
		r.Header.Set("Content-Type", media)
		r.Header.Set("If-Match", strconv.Quote(*current.Revision))
		resp := do(t, h.operations.client, r, expected)
		defer resp.Body.Close()
		if expected != http.StatusOK {
			return artifactRef{}
		}
		var payload struct {
			Artifact  artifactRef `json:"artifact"`
			MediaType string      `json:"mediaType"`
			Size      int64       `json:"size"`
		}
		decodeResponse(t, resp, &payload)
		if payload.MediaType != media || payload.Size != int64(len(content)) || payload.Artifact.Revision == nil || *payload.Artifact.Revision == *current.Revision {
			t.Fatal("adoption did not advance revision")
		}
		return payload.Artifact
	}

	// Both independent Runs select the same exact ancestor before adoption.
	const a, b = "ALPHA\nmiddle\nomega\n", "alpha\nmiddle\nOMEGA\n"
	proposalA := upload("proposal-a", a)
	first := start("first", base, proposalA)
	second := start("second", base, upload("proposal-b", b))
	left := adopt(base, result(first, a), http.StatusOK)
	right := result(second, b)
	adopt(base, right, http.StatusConflict)

	// Reconcile against the advanced head using the retained original base.
	id := start("combine", left, upload("second-result", right))
	both := result(id, "ALPHA\nmiddle\nOMEGA\n")
	if patch := output(id, "merge_patch"); !strings.Contains(patch, "+OMEGA") || strings.Contains(patch, "+ALPHA") {
		t.Fatalf("patch should show only the second change: %q", patch)
	}
	current := adopt(left, both, http.StatusOK)

	// A repeated contribution is a successful no-op, including the review.
	repeat := start("already-applied", current, proposalA)
	result(repeat, both)
	if output(repeat, "merge_patch") != "" {
		t.Fatal("applying the same change twice produced a patch")
	}

	conflict := start("overlap", current, upload("proposal-c", "different\nmiddle\nomega\n"))
	h.terminal(t, conflict, "failed")
	stages, err := h.store.ListStageExecutions(h.ctx, conflict)
	if err != nil || len(stages) != 1 || stages[0].Termination == nil {
		t.Fatalf("expected a single terminated merge stage: %v", err)
	}
	if failure := stages[0].Termination; failure.Code != "conflict" || failure.Retryable || !strings.Contains(failure.Message, "line 1") {
		t.Fatalf("wrong conflict outcome: %+v", failure)
	}
	h.operations.request(http.MethodGet, "/v1/runs/"+conflict+"/artifacts/merge/document", nil, http.StatusNotFound, nil)
	if got := h.operations.request(http.MethodGet, path, nil, http.StatusOK, nil); string(got) != both {
		t.Fatal("conflict changed the shared document")
	}
}
