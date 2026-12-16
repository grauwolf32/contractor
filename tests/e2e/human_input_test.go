//go:build e2e

package e2e

import (
	"bytes"
	"crypto/rand"
	"encoding/base64"
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/grauwolf32/contractor/internal/settingsstore"
)

// No Runtime, Gateway, workspace or generated report exists during the wait.
func TestHumanInputOperation(t *testing.T) {
	if os.Getenv("CONTRACTOR_TEST_DATABASE_URL") == "" {
		t.Skip("requires disposable PostgreSQL")
	}
	root := repoRoot(t)
	master := filepath.Join(t.TempDir(), "master")
	key := make([]byte, 32)
	if _, err := rand.Read(key); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(master, []byte(base64.StdEncoding.EncodeToString(key)), 0600); err != nil {
		t.Fatal(err)
	}
	h := startConfiguredPlacementStack(t, func(target string) {
		raw, err := os.ReadFile(filepath.Join(root, "testdata/human-input/workflow.yaml"))
		if err != nil {
			t.Fatal(err)
		}
		if err = os.WriteFile(filepath.Join(target, "workflows", "question.yaml"), raw, 0600); err != nil {
			t.Fatal(err)
		}
		short := bytes.Replace(raw, []byte("name: choose-format"), []byte("name: short-question"), 1)
		short = bytes.Replace(short, []byte(`value: "3600"`), []byte(`value: "3"`), 1)
		if err := os.WriteFile(filepath.Join(target, "workflows", "short-question.yaml"), short, 0600); err != nil {
			t.Fatal(err)
		}
	}, map[string]string{"CONTRACTOR_CREDENTIAL_MASTER_KEY_FILE": master})
	settings := settingsstore.NewPostgresStore(h.pool)
	cfg, err := settings.GetSchedulerSettings(h.ctx)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.MaxConcurrentToolRuns != 1 {
		if _, err = settings.UpdateSchedulerSettings(h.ctx, settingsstore.UpdateSchedulerSettingsParams{ExpectedRevision: cfg.Revision, CatalogDigest: cfg.CatalogDigest, ModelLimits: cfg.ModelLimits, MaxConcurrentToolRuns: 1}); err != nil {
			t.Fatal(err)
		}
		h.server.stop(t)
		h.startServer()
	}
	op := h.operations
	headers := func(key string) map[string]string { return map[string]string{"Idempotency-Key": key} }
	var project projectResourceResponse
	h.decode(t, op.request("POST", "/v1/projects", map[string]string{"kind": "project", "name": "Formats", "description": "Owner selection"}, 201, headers("project")), &project)
	source := uploadProjectScopeArtifact(t, op.client, op.baseURL, project.ProjectID, "contracts", "source", "application/json", []byte(`{"openapi":"3.1.0","paths":{"/sample":{"get":{}}}}`))
	body, _ := json.Marshal(map[string]any{"workflow": "choose-format@1", "parameters": map[string]string{}, "artifacts": map[string]any{"source": source}})
	create := func(key string) string {
		return postProjectRun(t, op.client, op.baseURL, project.ProjectID, key, body, false)
	}
	wait := func(id string) *runstore.HumanInput {
		t.Helper()
		for {
			var d runStatus
			h.decode(t, op.request("GET", "/v1/runs/"+id, nil, 200, nil), &d)
			if d.State == "failed" || len(d.Outputs) != 0 {
				t.Fatal("unexpected output before answer", d.State)
			}
			if d.AwaitingInput {
				if d.State != "running" || d.InputAcceptance != nil || d.HumanInput == nil || d.HumanInput.Question != "Which report format?" {
					t.Fatal("invalid projection")
				}
				return d.HumanInput
			}
			select {
			case <-h.ctx.Done():
				t.Fatal(h.ctx.Err())
			case <-time.After(25 * time.Millisecond):
			}
		}
	}
	// Use public cancellation and a real short Workflow reply window.
	// Neither terminal outcome may dispatch the consumer.
	for _, end := range []string{"cancelled", "failed"} {
		input := body
		if end == "failed" {
			input = bytes.Replace(body, []byte("choose-format@1"), []byte("short-question@1"), 1)
		}
		id := postProjectRun(t, op.client, op.baseURL, project.ProjectID, "closed-"+end, input, false)
		q := wait(id)
		path := "/v1/runs/" + id
		if end == "cancelled" {
			op.request("POST", path+"/cancel", map[string]string{"reason": "Withdraw request"}, http.StatusAccepted, nil)
		}
		closed := h.terminal(t, id, end)
		if closed.AwaitingInput || closed.HumanInput != nil || len(closed.Outputs) != 0 || len(closed.Attempts) != 1 {
			t.Fatal("closed question remained actionable")
		}
		op.request("POST", path+"/input", runstore.InputReply{RequestID: q.RequestID, Choice: "both"}, 409, headers("late-"+end))
	}
	first := create("first")
	question := wait(first)
	second := create("second")
	other := wait(second)
	op.request("POST", "/v1/runs/"+second+"/input", runstore.InputReply{RequestID: other.RequestID, Choice: "json"}, 200, headers("another"))
	h.terminal(t, second, "succeeded")
	op.request("GET", "/v1/runs/"+second+"/artifacts/outputs/report", nil, 404, nil)
	op.request("GET", "/v1/runs/"+first+"/artifacts/compared/diff", nil, 404, nil)
	h.server.stop(t)
	h.startServer()
	after := wait(first)
	if after.RequestID != question.RequestID || !after.ExpiresAt.Equal(question.ExpiresAt) {
		t.Fatal("question renewed on restart")
	}
	path := "/v1/runs/" + first + "/input"
	reply := runstore.InputReply{RequestID: after.RequestID, Choice: "both"}
	op.request("POST", path, runstore.InputReply{RequestID: after.RequestID, Choice: "invalid"}, 400, headers("answer"))
	accepted := op.request("POST", path, reply, http.StatusOK, headers("answer"))
	status := h.terminal(t, first, "succeeded")
	var receipt runstore.InputAcceptance
	h.decode(t, accepted, &receipt)
	if status.AwaitingInput || status.HumanInput != nil || status.InputAcceptance == nil ||
		receipt.RequestID != question.RequestID || status.InputAcceptance.RequestID != receipt.RequestID ||
		receipt.AcceptedAt.IsZero() || !status.InputAcceptance.AcceptedAt.Equal(receipt.AcceptedAt) {
		t.Fatal("missing or stale confirmation")
	}
	if len(status.Attempts) != 2 {
		t.Fatal("unexpected attempt count", len(status.Attempts))
	}
	for _, a := range status.Attempts {
		if a.PlannerStartedAt != nil || len(a.Resources) != 0 {
			t.Fatal("unexpected planner or worker")
		}
	}
	if replay := op.request("POST", path, reply, 200, headers("answer")); !bytes.Equal(accepted, replay) {
		t.Fatal("lost response replay differs")
	}
	op.request("POST", path, reply, 409, headers("competing"))
	reply.Choice = "markdown"
	if conflict := op.request("POST", path, reply, 409, headers("answer")); !bytes.Contains(conflict, []byte("idempotency_conflict")) {
		t.Fatal("wrong replay conflict")
	}
	for _, name := range []string{"diff", "report"} {
		if len(op.request("GET", "/v1/runs/"+first+"/artifacts/outputs/"+name, nil, 200, nil)) == 0 {
			t.Fatal("empty result", name)
		}
	}
}
