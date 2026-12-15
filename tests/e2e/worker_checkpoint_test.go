//go:build e2e

package e2e

import (
	"crypto/rand"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/jackc/pgx/v5/pgxpool"
)

func TestWorkerAskHumanAcrossProductionProcesses(t *testing.T) {
	master := filepath.Join(t.TempDir(), "master")
	key := make([]byte, 32)
	if _, err := rand.Read(key); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(master, []byte(base64.StdEncoding.EncodeToString(key)), 0600); err != nil {
		t.Fatal(err)
	}
	read := toolGatewayStep("read_artifact", fixedArguments(map[string]any{"namespace": "inputs", "name": "source"}))
	question := toolGatewayStep("ask_human", fixedArguments(map[string]any{"question": "How should the river report be formatted?"}))
	write := func(text string) domainGatewayStep {
		return toolGatewayStep("write_text_artifact", fixedArguments(map[string]any{"name": "copied", "media_type": "text/plain", "text": text}))
	}
	finish := finalGatewayStep("Done", map[string]domainArtifactBinding{"copied": {namespace: "builder", name: "copied"}})
	author := []string{"ask_human", "read_artifact", "write_text_artifact"}
	const expectedReport = "# Rivers\n\nRivers run downhill.\n\n" + `{"subject":"Rivers","direction":"downhill"}`
	report := write(expectedReport)
	report.validate = func(req map[string]any) error {
		body, _ := json.Marshal(req["messages"])
		for _, want := range []string{"Rivers run downhill.", "How should the river report be formatted?", "both", "ask_human"} {
			if strings.Count(string(body), want) != 1 {
				return fmt.Errorf("expected exactly one %s", want)
			}
		}
		if strings.Contains(string(body), "conversation-") {
			return fmt.Errorf("leaked binding")
		}
		return nil
	}
	scripts := []domainGatewayStage{
		{name: "ask", tools: author, steps: []domainGatewayStep{read, question}},
		{name: "direct", tools: author, steps: []domainGatewayStep{read, write("Direct report"), finish}},
		{name: "resume", tools: []string{"read_artifact", "write_text_artifact"}, steps: []domainGatewayStep{report, finish}},
	}
	h := startDocumentHarness(t, scripts, false, 5*time.Minute, master, func(root string) {
		for dir, file := range map[string]string{"instructions": "question-writer.md", "agent-templates": "question-writer.yaml", "workflows": "author.yaml"} {
			data, err := os.ReadFile(filepath.Join(repoRoot(t), "testdata/human-input", file))
			if err != nil {
				t.Fatal(err)
			}
			if err = os.WriteFile(filepath.Join(root, dir, file), data, 0600); err != nil {
				t.Fatal(err)
			}
		}
	})
	pool, err := pgxpool.New(h.ctx, h.databaseURL)
	if err != nil {
		t.Fatal(err)
	}
	defer pool.Close()
	src := uploadProjectArtifact(t, h.client, h.baseURL, "notes", "text/plain", []byte("Rivers run downhill."))
	create := func(key string) string {
		return createWorkflowRunWithParameters(t, h.client, h.baseURL, "ask-author@1", key, src, map[string]string{})
	}
	id := create("paused")
	var state runStatus
	for {
		if err := auditProgramTryGET(h.ctx, h.client, h.baseURL+"/v1/runs/"+id, &state); err == nil {
			if state.AwaitingInput {
				break
			}
			if state.State == "failed" || state.State == "succeeded" {
				t.Fatalf("expected owner wait, got %s after %d calls", state.State, h.gateway.Calls())
			}
		}
		select {
		case <-h.ctx.Done():
			t.Fatal(h.ctx.Err())
		case <-time.After(100 * time.Millisecond):
		}
	}
	if state.HumanInput == nil || state.HumanInput.Question != "How should the river report be formatted?" || len(state.Outputs) != 0 || h.gateway.Calls() != 2 {
		t.Fatal("unexpected question or early report")
	}
	check := func(run string, count, held int) {
		t.Helper()
		var n, holds int
		if err := pool.QueryRow(h.ctx, `SELECT count(*),coalesce(sum(hold_count),0) FROM artifact_binding_revisions WHERE scope_kind='run' AND scope_id=$1 AND namespace='checkpoints'`, run).Scan(&n, &holds); err != nil || n != count || holds != held {
			t.Fatalf("revisions=%d holds=%d err=%v", n, holds, err)
		}
	}
	check(id, 1, 1)
	other := create("direct")
	waitForFindingsRun(t, h, other, "succeeded")
	check(other, 0, 0)
	h.restartRuntime()
	op := runtimeOperations{t: t, client: h.client, baseURL: h.baseURL}
	reply := runstore.InputReply{RequestID: state.HumanInput.RequestID, Choice: "both"}
	for range 2 {
		op.request("POST", "/v1/runs/"+id+"/input", reply, 200, map[string]string{"Idempotency-Key": "report-format"})
	}
	status := waitForFindingsRun(t, h, id, "succeeded")
	check(id, 1, 0)
	result, _ := download(t, h.client, h.baseURL+"/v1/runs/"+id+"/artifacts/outputs/result")
	if string(result) != expectedReport || h.gateway.Calls() != 7 || len(status.Outputs) != 1 || len(status.Attempts) != 3 {
		t.Fatal("unexpected author outcome")
	}
}
