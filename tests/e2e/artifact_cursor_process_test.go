//go:build e2e

package e2e

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func exerciseArtifactCursorMatchingSelectorsAcrossProcesses(t *testing.T) {
	next := func(conflict bool) func(map[string]any) (map[string]any, error) {
		return func(request map[string]any) (map[string]any, error) {
			responses := findingsToolResponses(request, "read_artifact")
			if len(responses) == 0 {
				return nil, fmt.Errorf("missing first page")
			}
			ref, _ := responses[0]["artifact"].(map[string]any)
			name := ref["name"]
			if conflict {
				name = "other"
			}
			return map[string]any{"cursor": responses[0]["nextCursor"], "namespace": ref["namespace"], "name": name}, nil
		}
	}
	finish := finalGatewayStep("Cursor preserved the selected version", nil)
	finish.validate = func(request map[string]any) error {
		reads := findingsToolResponses(request, "read_artifact")
		if len(reads) != 3 {
			return fmt.Errorf("read results=%d, want 3", len(reads))
		}
		original, _ := reads[0]["artifact"].(map[string]any)
		continued, _ := reads[1]["artifact"].(map[string]any)
		if reads[1]["text"] != "old-tail\n" || original["revision"] != continued["revision"] {
			return fmt.Errorf("continuation selected current or wrong window")
		}
		failure, _ := reads[2]["error"].(map[string]any)
		if failure["code"] != "tool_input_invalid" || !strings.Contains(fmt.Sprint(failure["message"]), "name conflicts with cursor") {
			return fmt.Errorf("missing safe selector conflict: %v", failure["code"])
		}
		return nil
	}
	stage := domainGatewayStage{name: "cursor/reader", tools: []string{"read_artifact", "write_text_artifact"}, steps: []domainGatewayStep{
		toolGatewayStep("write_text_artifact", fixedArguments(map[string]any{"name": "report", "text": "old-head\nold-tail\n", "media_type": "text/plain"})),
		toolGatewayStep("read_artifact", fixedArguments(map[string]any{"namespace": "reader", "name": "report", "max_lines": 1})),
		toolGatewayStep("write_text_artifact", fixedArguments(map[string]any{"name": "report", "text": "new-head\nnew-tail\n", "media_type": "text/plain"})),
		toolGatewayStep("read_artifact", next(false)),
		toolGatewayStep("read_artifact", next(true)), finish,
	}}
	h := startConfiguredFindingsHarness(t, []domainGatewayStage{stage}, func(root string) {
		template := strings.ReplaceAll(imageFixtureTemplate, "artifact_image_fixture", "cursor_reader_fixture")
		template = strings.ReplaceAll(template, "- {ref: run-artifacts@1, tools: [read_artifact]}", "- {ref: run-artifacts@1, tools: [read_artifact]}\n    - {ref: text-artifacts@1, tools: [write_text_artifact]}")
		workflow := strings.ReplaceAll(imageFixtureWorkflow, "artifact-image-fixture", "cursor-reader-fixture")
		workflow = strings.ReplaceAll(workflow, "artifact_image_fixture@1", "cursor_reader_fixture@1, namespace: reader")
		workflow = strings.ReplaceAll(workflow, "mediaTypes: [image/png]", "mediaTypes: [text/plain]")
		workflow = strings.ReplaceAll(workflow, "modelPolicy: image-fixture@1", "modelPolicy: worker@1")
		for name, data := range map[string]string{
			"agent-templates/cursor_reader_fixture.yaml":     template,
			"workflows/cursor_reader_fixture.yaml":           workflow,
			"instructions/artifact-image-fixture.md":         "Exercise exact cursor continuation and conflicting selectors.",
			"instructions/artifact-image-planner-fixture.md": "Exercise the prepared reader.",
		} {
			if err := os.WriteFile(filepath.Join(root, name), []byte(data), 0600); err != nil {
				t.Fatal(err)
			}
		}
	})
	source := uploadProjectArtifact(t, h.client, h.baseURL, "cursor-source", "text/plain", []byte("source\n"))
	run := createWorkflowRun(t, h.client, h.baseURL, "cursor-reader-fixture@1", "cursor-matching", source)
	waitForFindingsRun(t, h, run, "succeeded")
	if h.gateway.CompletedStages() != 1 || len(h.gateway.Failures()) != 0 {
		t.Fatal("cursor process scenario incomplete", h.gateway.Failures())
	}
}
