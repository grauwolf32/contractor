//go:build e2e

package e2e

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/stageresult"
	"github.com/jackc/pgx/v5/pgxpool"
)

func TestWorkerResultFeedbackProductionBoundary(t *testing.T) {
	const report = "{\"answer\":42}"
	write := func(name, text, media string) domainGatewayStep {
		return toolGatewayStep("write_text_artifact", fixedArguments(map[string]any{"name": name, "text": text, "media_type": media}))
	}
	const initial = "Artifacts are ready for review."
	const corrected = "Published the corrected ledger."
	var originalReport, originalLedger, correctedLedger string
	versions := func(request map[string]any) error {
		saved := findingsToolResponses(request, "write_text_artifact")
		if len(saved) != 2 {
			return fmt.Errorf("expected two initial saves, got %d", len(saved))
		}
		for _, value := range saved {
			ref, _ := value["artifact"].(map[string]any)
			switch ref["name"] {
			case "report":
				originalReport, _ = ref["revision"].(string)
			case "progress":
				originalLedger, _ = ref["revision"].(string)
			}
		}
		if originalReport == "" || originalLedger == "" {
			return fmt.Errorf("missing original exact revisions")
		}
		return nil
	}
	firstFinish := finalGatewayStep(initial, nil)
	firstFinish.validate = versions
	fix := write("progress", "done", "text/plain")
	const reason = "Result 'progress' has media type application/json. An accepted media type is text/plain."
	fix.validate = func(request map[string]any) error {
		encoded, _ := json.Marshal(request["messages"])
		if strings.Count(string(encoded), reason) != 1 {
			return fmt.Errorf("missing or duplicate corrective feedback")
		}
		return nil
	}
	final := finalGatewayStep(corrected, nil)
	final.validate = func(request map[string]any) error {
		saved := findingsToolResponses(request, "write_text_artifact")
		if len(saved) != 3 {
			return fmt.Errorf("expected exactly one correction, observed %d saves", len(saved))
		}
		ref, _ := saved[2]["artifact"].(map[string]any)
		correctedLedger, _ = ref["revision"].(string)
		if ref["name"] != "progress" || correctedLedger == originalLedger || correctedLedger == "" {
			return fmt.Errorf("expected a corrected ledger revision")
		}
		return nil
	}
	ordinaryTools := []string{"read_artifact", "write_text_artifact", "write_memory"}
	script := []domainGatewayStage{
		{name: "ordinary", tools: ordinaryTools, steps: []domainGatewayStep{
			toolGatewayStep("read_artifact", fixedArguments(map[string]any{"namespace": "inputs", "name": "source"})),
			write("report", report, "application/json"), write("progress", "{}", "application/json"), firstFinish,
		}},
		{name: "correction", tools: []string{"read_artifact", "write_text_artifact"}, steps: []domainGatewayStep{fix, final}},
		{name: "valid", tools: ordinaryTools, steps: []domainGatewayStep{write("report", report, "application/json"), finalGatewayStep(initial, nil)}},
		{name: "missing", tools: ordinaryTools, steps: []domainGatewayStep{finalGatewayStep("Work complete.", nil)}},
		{name: "declined", tools: []string{"read_artifact", "write_text_artifact"}, steps: []domainGatewayStep{finalGatewayStep("No further changes.", nil)}},
	}
	h := startConfiguredFindingsHarness(t, script, func(root string) {
		for name, payload := range map[string]string{"agent-templates/result_feedback.yaml": feedbackFixtureTemplate, "workflows/result_feedback.yaml": feedbackFixtureWorkflow, "instructions/feedback-worker.md": "Complete the supplied artifact work.", "instructions/feedback-stage.md": "Return the factual outcome."} {
			if err := os.WriteFile(filepath.Join(root, name), []byte(payload), 0600); err != nil {
				t.Fatal(err)
			}
		}
	})
	source := uploadProjectArtifact(t, h.client, h.baseURL, "feedback-source", "text/plain", []byte("42"))
	run := createWorkflowRun(t, h.client, h.baseURL, "feedback-fixture@1", "feedback-boundary", source)
	status := waitForFindingsRun(t, h, run, "succeeded")
	observations := h.gateway.Observations()
	var calls []string
	for _, obs := range observations {
		calls = append(calls, obs.Tool)
	}
	if !slices.Equal(calls, []string{"read_artifact", "write_text_artifact", "write_text_artifact", "<final>", "write_text_artifact", "<final>", "<result-finalizer>"}) || len(status.Attempts) != 1 || status.Outputs["report"].Revision == nil {
		t.Fatalf("calls %v, attempts %d, outputs %v", calls, len(status.Attempts), status.Outputs)
	}
	var selected stageresult.StageContentResult
	if err := json.Unmarshal(status.Attempts[0].Result, &selected); err != nil {
		t.Fatal(err)
	}
	for name, want := range map[string]string{"report": originalReport, "progress": correctedLedger} {
		ref := selected.Artifacts[name]
		if ref.Revision == nil || *ref.Revision != want || ref.Namespace != "builder" || ref.Name != name {
			t.Fatalf("accepted %s reference = %+v, want original binding at %s", name, ref, want)
		}
	}
	content, media := download(t, h.client, h.baseURL+"/v1/runs/"+run+"/outputs/report")
	if string(content) != report || media != "application/json" {
		t.Fatalf("published report = %q, %q", content, media)
	}
	pool, err := pgxpool.New(h.ctx, h.databaseURL)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(pool.Close)
	execution := loadSummarizerProcessReport(t, h.ctx, pool, run).Report.Worker
	metrics := execution.Metrics
	if !execution.Complete || metrics.ModelCalls == nil || *metrics.ModelCalls != 7 ||
		metrics.InputTokens == nil || *metrics.InputTokens != 77 || metrics.OutputTokens == nil || *metrics.OutputTokens != 35 ||
		metrics.TotalTokens == nil || *metrics.TotalTokens != 112 || metrics.ModelPhases == nil ||
		metrics.ModelPhases.Main.ModelCalls != 6 || metrics.ModelPhases.Finalization.ModelCalls != 1 ||
		metrics.Tools["read_artifact"].Calls == nil || *metrics.Tools["read_artifact"].Calls != 1 ||
		metrics.Tools["write_text_artifact"].Calls == nil || *metrics.Tools["write_text_artifact"].Calls != 3 {
		t.Fatalf("Worker execution complete=%v metrics=%+v", execution.Complete, metrics)
	}
	validRun := createWorkflowRun(t, h.client, h.baseURL, "feedback-fixture@1", "feedback-already-valid", source)
	valid := waitForFindingsRun(t, h, validRun, "succeeded")
	if len(valid.Attempts) != 1 || valid.Attempts[0].Metrics == nil || valid.Attempts[0].Metrics.ModelCalls != 3 {
		t.Fatalf("valid candidate: %+v", valid.Attempts)
	}
	declinedRun := createWorkflowRun(t, h.client, h.baseURL, "feedback-fixture@1", "feedback-declined", source)
	declined := waitForFindingsRun(t, h, declinedRun, "failed")
	if len(declined.Attempts) != 1 || declined.Attempts[0].State != "interrupted" || !strings.Contains(string(declined.Attempts[0].Termination), "result_contract_violation") || len(declined.OutputPublications) != 0 {
		t.Fatalf("declined correction result: attempts=%+v publications=%+v", declined.Attempts, declined.OutputPublications)
	}
	if got := len(h.gateway.Observations()); got != 13 {
		t.Fatalf("Gateway model calls across three Runs=%d, want 13", got)
	}
}

const feedbackFixtureTemplate = `apiVersion: contractor/v1alpha1
kind: AgentTemplate
metadata: {name: feedback-worker, version: "1"}
spec:
  description: Read a source and publish a report and progress ledger
  runtime: adk@1
  instructions: {ref: instructions/feedback-worker.md}
  toolsets:
    - {ref: run-artifacts@1, tools: [read_artifact]}
    - {ref: text-artifacts@1, tools: [write_text_artifact]}
    - {ref: memory-tools@1, tools: [write_memory]}
  sandboxProfile: local-workdir@1
`

const feedbackFixtureWorkflow = `apiVersion: contractor/v1alpha1
kind: Workflow
metadata: {name: feedback-fixture, version: "1"}
spec:
  parameters: {}
  inputs: {source: {required: true, mediaTypes: [text/plain]}}
  outputs: {report: {required: true, mediaTypes: [application/json]}}
  executionConfig:
    workers: {llmGateway: local-litellm@1, credential: development-worker, modelPolicy: worker@1}
  entryStage: publish
  stages:
    publish:
      objective: Read the source and publish a report
      instructions: {ref: instructions/feedback-stage.md}
      planner: passthrough@1
      agents: {builder: {template: feedback-worker@1, namespace: builder}}
      context:
        artifacts: {source: {namespace: inputs, name: source, required: true}}
      result:
        artifacts:
          report: {required: true, mediaTypes: [application/json], from: {namespace: builder, name: report}}
          progress: {required: false, mediaTypes: [text/plain], from: {namespace: builder, name: progress}}
      workflowOutputs: {report: report}
      on:
        succeeded: {succeed: {}}
        failed: {fail: {}}
        interrupted: {fail: {}}
`
