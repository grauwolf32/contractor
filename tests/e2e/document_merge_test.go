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

	publicapi "github.com/grauwolf32/contractor/internal/publicclient/generated"
)

// Exercise a private selection of document Workflow outputs without a Runtime or
// model. Only ordinary Project artifacts cross the boundary between Runs.
func TestDocumentMergeAcrossProjectRuns(t *testing.T) {
	if testing.Short() || os.Getenv("CONTRACTOR_TEST_DATABASE_URL") == "" {
		t.Fatal("document merge process gate requires PostgreSQL and a full run")
	}
	root := repoRoot(t)
	h := startPlacementStackWithConfiguration(t, func(target string) {
		for _, name := range []string{"document_merge_v2.yaml", "document_merge_v3.yaml", "document_apply.yaml", "document_rebase_v2.yaml"} {
			data, err := os.ReadFile(filepath.Join(root, "configs", "workflows", name))
			if err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(target, "workflows", name), data, 0600); err != nil {
				t.Fatal(err)
			}
			if name == "document_merge_v3.yaml" {
				handler := strings.Replace(string(data), "name: document-merge", "name: document-handler", 1)
				handler = strings.Replace(handler, "conflict: {fail: {}}", "conflict: {next: inspect}", 1)
				handler += `    inspect:
      objective: Collect the exact conflict report
      operation: {ref: artifact-copy@1, arguments: {}}
      context:
        artifacts:
          source: {namespace: merge, name: report, required: true}
      result:
        artifacts:
          copied:
            required: true
            mediaTypes: [application/json]
            from: {namespace: inspect, name: received}
      workflowOutputs: {}
      on:
        succeeded: {fail: {}}
        failed: {fail: {}}
        interrupted: {fail: {}}
`
				if err := os.WriteFile(filepath.Join(target, "workflows", "document_handler.yaml"), []byte(handler), 0600); err != nil {
					t.Fatal(err)
				}
			}
		}
	})
	// Reading this via the generated public client exercises the optional
	// branch independently of the scheduler's private persisted snapshot.
	var definition publicapi.WorkflowResource
	if err := json.Unmarshal(h.operations.request(http.MethodGet, "/v1/workflows/document-handler/versions/3", nil, http.StatusOK, nil), &definition); err != nil {
		t.Fatal(err)
	}
	branch := definition.Stages["merge"].On.Conflict
	if branch == nil {
		t.Fatal("missing public conflict handler")
	}
	next, err := branch.AsWorkflowNextTransition()
	if err != nil || next.NextStage != "inspect" {
		t.Fatal("wrong public conflict handler", err)
	}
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
			"workflow": "document-merge@2", "parameters": map[string]string{},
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
		if len(status.OutputPublications) != 0 {
			t.Fatal("private review Workflow auto-published")
		}
		if len(status.Attempts) != 2 {
			t.Fatalf("got %d attempts, expected merge and review", len(status.Attempts))
		}
		for _, attempt := range status.Attempts {
			if attempt.PlannerStartedAt != nil || len(attempt.Resources) != 0 {
				t.Fatal("unexpected Planner or resources")
			}
		}
		if !strings.Contains(output(id, "merge_report"), `"status":"clean"`) {
			t.Fatal("missing clean review")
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
	diagnostic := h.operations.request(http.MethodGet, "/v1/runs/"+conflict+"/artifacts/merge/report", nil, http.StatusOK, nil)
	if !bytes.Contains(diagnostic, []byte(`"status":"conflict"`)) {
		t.Fatal("missing Run conflict report")
	}
	if got := h.operations.request(http.MethodGet, path, nil, http.StatusOK, nil); string(got) != both {
		t.Fatal("conflict changed the shared document")
	}

	// Two proposals are still frozen in their producing Runs even when
	// create-only publication of outputs/merged_document was already taken.
	base = upload("guide", "alpha\nmiddle\nomega\n")
	proposalB := upload("alt-b", b)
	proposalC := upload("alt-c", "other\nmiddle\nomega\n")
	submit := func(key, workflow string, arguments map[string]string, inputs map[string]artifactRef) string {
		t.Helper()
		raw, err := json.Marshal(map[string]any{"workflow": workflow, "parameters": arguments, "artifacts": inputs})
		if err != nil {
			t.Fatal(err)
		}
		return postProjectRun(t, h.operations.client, h.operations.baseURL, project.ProjectID, key, raw, false)
	}
	merge := func(key, wf string, left, right artifactRef) string {
		t.Helper()
		return submit(key, wf, map[string]string{}, map[string]artifactRef{"base": base, "left": left, "right": right})
	}
	startA := merge("first-v3", "document-merge@3", base, proposalA)
	startB := merge("second-v3", "document-merge@3", base, proposalB)
	startC := merge("third-v3", "document-merge@3", base, proposalC)
	source := func(id, name string) map[string]string {
		t.Helper()
		status := h.terminal(t, id, "succeeded")
		r := status.Outputs[name]
		if r.Revision == nil {
			t.Fatal("missing exact output", name)
		}
		return map[string]string{"source_run": id, "source_output": name, "source_revision": *r.Revision}
	}
	aSource, bSource, cSource := source(startA, "merged_document"), source(startB, "merged_document"), source(startC, "merged_document")
	if !strings.Contains(output(startA, "merge_report"), `"status":"clean"`) {
		t.Fatal("missing clean review")
	}
	apply := func(key string, current artifactRef, proposal map[string]string) string {
		t.Helper()
		return submit(key, "document-apply@1", proposal, map[string]artifactRef{"current": current})
	}
	published := func(id string, expected artifactRef) artifactRef {
		t.Helper()
		if status := h.terminal(t, id, "succeeded"); len(status.OutputPublications) != 0 {
			t.Fatal("apply confirmation escaped its Run")
		}
		var report struct{ Previous, Published artifactRef }
		if err := json.Unmarshal([]byte(output(id, "apply_report")), &report); err != nil {
			t.Fatal(err)
		}
		if report.Previous.Revision == nil || *report.Previous.Revision != *expected.Revision || report.Published.Name != expected.Name || report.Published.Revision == nil || *report.Published.Revision == *expected.Revision {
			t.Fatal("invalid application receipt")
		}
		return report.Published
	}
	head := published(apply("apply-a", base, aSource), base)
	failed := func(id, code string) {
		t.Helper()
		status := h.terminal(t, id, "failed")
		stages, err := h.store.ListStageExecutions(h.ctx, id)
		if err != nil || len(stages) != 1 || stages[0].Termination == nil || stages[0].Termination.Code != code || stages[0].Termination.Retryable || len(status.OutputPublications) != 0 {
			t.Fatalf("want permanent %s without publication, got %+v %v", code, status.Attempts, err)
		}
	}
	failed(apply("stale-head", base, bSource), "conflict")
	failed(apply("stale-proposal", head, bSource), "conflict")
	rebase := func(key string, proposal map[string]string) string {
		t.Helper()
		return submit(key, "document-rebase@2", proposal, map[string]artifactRef{"current": head})
	}
	private := source(startA, "merge_report")
	failed(apply("private-apply", head, private), "invalid_request")
	failed(rebase("private-rebase", private), "invalid_request")
	for _, id := range []string{startA, startB, startC} {
		status := h.terminal(t, id, "succeeded")
		if len(status.Outputs) != 3 || len(status.OutputPublications) != 2 {
			t.Fatalf("expected three results and two material outcomes, got %+v", status.OutputPublications)
		}
		for _, pub := range status.OutputPublications {
			if pub.Output != "merged_document" && pub.Output != "merge_patch" {
				t.Fatalf("private publication: %+v", pub)
			}
		}
	}
	h.operations.request(http.MethodGet, "/v1/projects/"+project.ProjectID+"/artifacts/outputs/merge_report", nil, http.StatusNotFound, nil)
	// Require an explicit slot only when the producer had multiple different
	// versions of the target. An arbitrary slot in that Run is insufficient.
	ambiguous := source(merge("many-bases", "document-merge@3", head, proposalB), "merged_document")
	failed(rebase("ambiguous", ambiguous), "invalid_request")
	ambiguous["base_input"] = "right"
	failed(rebase("wrong-slot", ambiguous), "invalid_request")
	ambiguous["base_input"] = "left"
	resolved := rebase("chosen-slot", ambiguous)
	h.terminal(t, resolved, "succeeded")
	if output(resolved, "rebased_document") != both {
		t.Fatal("wrong explicit base")
	}

	var other projectResourceResponse
	h.decode(t, h.operations.request(http.MethodPost, "/v1/projects", map[string]any{"kind": "project", "name": "Other documents", "description": "Separate Project"}, http.StatusCreated, map[string]string{"Idempotency-Key": "other-merge-project"}), &other)
	otherDoc := uploadProjectScopeArtifact(t, h.operations.client, h.operations.baseURL, other.ProjectID, "docs", "guide", media, []byte("separate\n"))
	for _, wf := range []string{"document-apply@1", "document-rebase@2"} {
		raw, err := json.Marshal(map[string]any{"workflow": wf, "parameters": bSource, "artifacts": map[string]artifactRef{"current": otherDoc}})
		if err != nil {
			t.Fatal(err)
		}
		failed(postProjectRun(t, h.operations.client, h.operations.baseURL, other.ProjectID, "foreign-"+strings.Split(wf, "@")[0], raw, false), "invalid_request")
	}
	if got := h.operations.request(http.MethodGet, "/v1/projects/"+other.ProjectID+"/artifacts/docs/guide", nil, http.StatusOK, nil); string(got) != "separate\n" {
		t.Fatal("foreign target was changed")
	}
	reconciled := rebase("rebase-b", bSource)
	accepted := source(reconciled, "rebased_document")
	if output(reconciled, "rebased_document") != both || !strings.Contains(output(reconciled, "rebase_patch"), "+OMEGA") {
		t.Fatal("lost independent proposal")
	}
	conflicted := rebase("rebase-c", cSource)
	failed(conflicted, "conflict")
	checkConflict := func(id, stage string) []byte {
		t.Helper()
		prefix := "/v1/runs/" + id + "/artifacts/" + stage + "/"
		data := h.operations.request(http.MethodGet, prefix+"report", nil, http.StatusOK, nil)
		var report struct {
			Status    string
			Conflicts []struct {
				Left, Right struct {
					Text      string
					StartLine int
				}
			}
		}
		if err := json.Unmarshal(data, &report); err != nil || report.Status != "conflict" || len(report.Conflicts) != 1 || report.Conflicts[0].Left.Text != "ALPHA\n" || report.Conflicts[0].Right.Text != "other\n" || report.Conflicts[0].Left.StartLine != 1 {
			t.Fatalf("invalid conflict report %s: %v", data, err)
		}
		h.operations.request(http.MethodGet, prefix+"document", nil, http.StatusNotFound, nil)
		return data
	}
	checkConflict(conflicted, "rebase")
	overlap := merge("merge-conflict", "document-merge@3", head, proposalC)
	failed(overlap, "conflict")
	checkConflict(overlap, "merge")
	handler := merge("handle", "document-handler@3", head, proposalC)
	handled := h.terminal(t, handler, "failed")
	if len(handled.Attempts) != 2 || handled.Attempts[1].Stage != "inspect" {
		t.Fatal("conflict edge was not followed")
	}
	if data := checkConflict(handler, "merge"); !bytes.Equal(data, h.operations.request(http.MethodGet, "/v1/runs/"+handler+"/artifacts/inspect/received", nil, http.StatusOK, nil)) {
		t.Fatal("handler did not receive exact report")
	}
	failed(merge("invalid", "document-handler@3", head, upload("binary", "invalid\x00")), "invalid_request")
	published(apply("adopt-rebase", head, accepted), head)
	if got := h.operations.request(http.MethodGet, "/v1/projects/"+project.ProjectID+"/artifacts/docs/guide", nil, http.StatusOK, nil); string(got) != both {
		t.Fatalf("wrong final document %q", got)
	}
}
