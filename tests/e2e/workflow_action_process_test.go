//go:build e2e

package e2e

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestWorkflowActionAcrossProductionProcesses(t *testing.T) {
	check := func(want, absent []string) func(map[string]any) error {
		return func(request map[string]any) error {
			data, err := json.Marshal(request)
			if err != nil {
				return err
			}
			for _, v := range want {
				if !strings.Contains(string(data), v) {
					return fmt.Errorf("missing %s", v)
				}
			}
			for _, v := range absent {
				if strings.Contains(string(data), v) {
					return fmt.Errorf("unexpected %s", v)
				}
			}
			return nil
		}
	}
	var scripts []domainGatewayStage
	for _, agent := range []bool{false, true} {
		name, ns, key := "call_explain", "execute_c1_editor", "explanation"
		args := map[string]any{"audience": "editor", "focus": "Цены"}
		required := []string{"private-locale", "private-style", "Цены", "document"}
		forbidden := []string{"router-only", "specific-summary"}
		if agent {
			name, ns, key = "call_summarize", "execute_c2_worker", "summary"
			args = map[string]any{"task": "specific-summary"}
			required = []string{"specific-summary", "notes"}
			forbidden = []string{"router-only", "private-locale", "private-style", "Цены"}
		}
		route := toolGatewayStep(name, fixedArguments(args))
		route.validate = check([]string{"router-only", "Reader role", "What to highlight", "Explain a document.", "Summarize notes.", "developer"}, []string{"private-locale", "private-style", "explain_document@1", "note_editor@1"})
		write := toolGatewayStep("write_text_artifact", fixedArguments(map[string]any{"name": key, "media_type": "text/plain", "text": key + " complete"}))
		write.validate = check(required, forbidden)
		scripts = append(scripts, domainGatewayStage{name: "router", tools: []string{"call_explain", "call_summarize"}, steps: []domainGatewayStep{route}},
			domainGatewayStage{name: ns, tools: []string{"write_text_artifact"}, steps: []domainGatewayStep{write, finalGatewayStep("Done", map[string]domainArtifactBinding{key: {namespace: ns, name: key}})}})
	}
	h := startConfiguredFindingsHarness(t, scripts, func(root string) {
		if err := os.CopyFS(root, os.DirFS(filepath.Join(repoRoot(t), "internal/config/testdata/workflow-actions"))); err != nil {
			t.Fatal(err)
		}
	})
	src := uploadProjectArtifact(t, h.client, h.baseURL, "notes", "text/plain", []byte("One note."))
	for i, key := range []string{"explanation", "summary"} {
		run := createWorkflowRunWithParameters(t, h.client, h.baseURL, "action_caller@1", "action-"+key, src, map[string]string{"goal": "router-only", "locale": "private-locale"})
		status := waitForFindingsRun(t, h, run, "succeeded")
		if len(status.Attempts) != 4 || h.gateway.Calls() != 3*(i+1) || h.gateway.CompletedStages() != 2*(i+1) {
			t.Fatalf("attempts=%d calls=%d stages=%d", len(status.Attempts), h.gateway.Calls(), h.gateway.CompletedStages())
		}
		out, _ := download(t, h.client, h.baseURL+"/v1/runs/"+run+"/artifacts/outputs/result")
		if string(out) != key+" complete" {
			t.Fatal("wrong action result")
		}
	}
}
