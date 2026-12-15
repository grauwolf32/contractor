//go:build e2e

package e2e

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func exerciseArtifactPagesAcrossProcesses(t *testing.T) {
	next := func(request map[string]any) (map[string]any, error) {
		reads := findingsToolResponses(request, "read_artifact")
		if len(reads) != 1 || reads[0]["nextOffset"] == nil {
			return nil, fmt.Errorf("missing first page position")
		}
		return map[string]any{"namespace": "reader", "name": "report", "offset": reads[0]["nextOffset"]}, nil
	}
	finish := finalGatewayStep("Current reads observe changes", nil)
	finish.validate = func(request map[string]any) error {
		reads := findingsToolResponses(request, "read_artifact")
		if len(reads) != 3 || reads[0]["text"] != "old-head\n" || reads[1]["text"] != "new-tail\n" {
			return fmt.Errorf("named read did not see the updated page")
		}
		original, _ := reads[0]["artifact"].(map[string]any)
		current, _ := reads[1]["artifact"].(map[string]any)
		if original["revision"] == current["revision"] {
			return fmt.Errorf("current read reused old revision")
		}
		failure, _ := reads[2]["error"].(map[string]any)
		if failure["code"] != "tool_input_invalid" {
			return fmt.Errorf("unassigned input was accepted")
		}
		return nil
	}
	stage := domainGatewayStage{name: "page/reader", tools: []string{"read_artifact", "write_text_artifact"}, steps: []domainGatewayStep{
		toolGatewayStep("write_text_artifact", fixedArguments(map[string]any{"name": "report", "text": "old-head\nold-tail\n", "media_type": "text/plain"})),
		toolGatewayStep("read_artifact", fixedArguments(map[string]any{"namespace": "reader", "name": "report", "limit": 1})),
		toolGatewayStep("write_text_artifact", fixedArguments(map[string]any{"name": "report", "text": "new-head\nnew-tail\n", "media_type": "text/plain"})),
		toolGatewayStep("read_artifact", next),
		toolGatewayStep("read_input", fixedArguments(map[string]any{"name": "report"})), finish,
	}}
	h := startConfiguredFindingsHarness(t, []domainGatewayStage{stage}, func(root string) {
		template := strings.ReplaceAll(imageFixtureTemplate, "artifact_image_fixture", "page_reader_fixture")
		template = strings.ReplaceAll(template, "- {ref: run-artifacts@1, tools: [read_artifact]}", "- {ref: run-artifacts@1, tools: [read_artifact]}\n    - {ref: text-artifacts@1, tools: [write_text_artifact]}")
		workflow := strings.ReplaceAll(imageFixtureWorkflow, "artifact-image-fixture", "page-reader-fixture")
		workflow = strings.ReplaceAll(workflow, "artifact_image_fixture@1", "page_reader_fixture@1, namespace: reader")
		workflow = strings.ReplaceAll(workflow, "mediaTypes: [image/png]", "mediaTypes: [text/plain]")
		workflow = strings.ReplaceAll(workflow, "modelPolicy: image-fixture@1", "modelPolicy: worker@1")
		for name, data := range map[string]string{
			"agent-templates/page_reader_fixture.yaml":       template,
			"workflows/page_reader_fixture.yaml":             workflow,
			"instructions/artifact-image-fixture.md":         "Read the current artifact after an update. Reject an unassigned input.",
			"instructions/artifact-image-planner-fixture.md": "Exercise the prepared reader.",
		} {
			if err := os.WriteFile(filepath.Join(root, name), []byte(data), 0600); err != nil {
				t.Fatal(err)
			}
		}
	})
	source := uploadProjectArtifact(t, h.client, h.baseURL, "page-source", "text/plain", []byte("source\n"))
	run := createWorkflowRun(t, h.client, h.baseURL, "page-reader-fixture@1", "page-matching", source)
	waitForFindingsRun(t, h, run, "succeeded")
	if h.gateway.CompletedStages() != 1 || len(h.gateway.Failures()) != 0 {
		t.Fatal("page process scenario incomplete", h.gateway.Failures())
	}
}
