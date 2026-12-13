//go:build e2e

package e2e

import (
	"bytes"
	"encoding/json"
	"fmt"
	"image"
	"image/png"
	"net/http"
	"slices"
	"strings"
	"testing"
)

// Exercise the shipped profile through config, scheduling, private wire,
// Runtime hydration, the model boundary and ordinary output publication.
func testWorkspaceMaterials(t *testing.T) {
	const report = "The selected report mentions cobalt widgets."
	const private = "private-baseline-extension"
	tools := []string{
		"ls", "glob", "read_file", "grep", "view_image", "read_context_history",
		"load_openapi", "get_openapi_info", "set_openapi_info", "list_openapi_servers", "set_openapi_servers",
		"list_openapi_tags", "set_openapi_tags", "list_openapi_paths", "get_openapi_path", "upsert_openapi_path",
		"list_openapi_components", "get_openapi_component", "upsert_openapi_component", "upsert_openapi_paths",
		"check_openapi_coverage", "validate_openapi",
	}
	stage := workspaceBuildStage(openAPIBuildGatewayStage(tools))
	stage.steps[0] = toolGatewayStep("read_file", fixedArguments(map[string]any{"path": ".materials/dependencies.md"}))
	stage.steps[1] = toolGatewayStep("view_image", fixedArguments(map[string]any{"path": ".materials/architecture.png"}))
	stage.steps = slices.Insert(stage.steps, 4, toolGatewayStep("set_openapi_info", fixedArguments(map[string]any{
		"title": "Widget Service", "description": "Widget availability by ID.",
	})))
	stage.steps = slices.Insert(stage.steps, len(stage.steps)-1, toolGatewayStep("check_openapi_coverage", fixedArguments(nil)))
	for index := range stage.steps {
		stage.steps[index].validate = func(request map[string]any) error {
			data, err := json.Marshal(request["messages"])
			if err != nil {
				return err
			}
			if bytes.Contains(data, []byte(private)) || bytes.Contains(data, []byte("existing_openapi")) {
				return fmt.Errorf("private document or construction reference reached the model")
			}
			if index == 1 && !bytes.Contains(data, []byte(report)) {
				return fmt.Errorf("report was not read by path")
			}
			if index == 2 {
				results := findingsToolResponses(request, "view_image")
				if len(results) != 1 || results[0]["imageDelivery"] != "inline" && results[0]["imageDelivery"] != "unavailable" {
					return fmt.Errorf("no image delivery result")
				}
			}
			if index == 4 {
				results := findingsToolResponses(request, "get_openapi_info")
				if len(results) != 1 || !strings.Contains(fmt.Sprint(results[0]["info"]), "Widget Service") {
					return fmt.Errorf("prepared document did not use the exact seed")
				}
			}
			if index == len(stage.steps)-1 {
				results := findingsToolResponses(request, "check_openapi_coverage")
				if len(results) != 1 || results[0]["ready"] != true {
					return fmt.Errorf("latest document revision did not pass coverage and validation")
				}
			}
			return nil
		}
	}
	h := startConfiguredFindingsHarness(t, []domainGatewayStage{stage}, nil)
	project := createProjectResource(t, h.client, h.baseURL)
	upload := func(name, media string, data []byte) artifactRef {
		return uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "fixture", name, media, data)
	}
	var diagram bytes.Buffer
	if err := png.Encode(&diagram, image.NewRGBA(image.Rect(0, 0, 8, 6))); err != nil {
		t.Fatal(err)
	}
	inputs := map[string]artifactRef{
		"source":            upload("source", "application/zip", projectSourceArchive(t)),
		"existing_openapi":  upload("baseline", "application/yaml", []byte(openAPISeed+"x-note: "+private+"\n")),
		"dependency_report": upload("dependencies", "text/markdown", []byte(report)),
		"architecture":      upload("diagram", "image/png", diagram.Bytes()),
	}
	h.gateway.blockNextRequest()
	defer h.gateway.releaseBlockedRequest()
	rid := postProjectRun(t, h.client, h.baseURL, project.ProjectID, "workspace-materials", projectRunRequest("openapi-from-materials@1", inputs), false)
	select {
	case <-h.gateway.blockedRequest():
	case <-h.ctx.Done():
		t.Fatal("Run did not reach gateway", h.ctx.Err())
	}
	// Advance both Project bindings after preparation and before the first
	// tool call. Neither a read by path nor the output may follow current.
	for _, change := range []struct{ input, media, body string }{
		{"dependency_report", "text/markdown", "A later report."},
		{"existing_openapi", "application/yaml", strings.Replace(openAPISeed, "Widget Service", "Changed title", 1)},
	} {
		ref := inputs[change.input]
		request, err := http.NewRequestWithContext(h.ctx, http.MethodPut, h.baseURL+"/v1/projects/"+project.ProjectID+"/artifacts/fixture/"+ref.Name, strings.NewReader(change.body))
		if err != nil {
			t.Fatal(err)
		}
		request.Header.Set("Authorization", "Bearer "+publicToken)
		request.Header.Set("Content-Type", change.media)
		request.Header.Set("If-Match", fmt.Sprintf("%q", *ref.Revision))
		response := do(t, h.client, request, http.StatusOK)
		response.Body.Close()
	}
	h.gateway.releaseBlockedRequest()
	waitForFindingsRun(t, h, rid, "succeeded")
	data, _ := download(t, h.client, h.baseURL+"/v1/runs/"+rid+"/outputs/openapi")
	if !bytes.Contains(data, []byte("Widget availability by ID.")) || !bytes.Contains(data, []byte("getWidget")) || !bytes.Contains(data, []byte(private)) || h.gateway.CompletedStages() != 1 || len(h.gateway.Failures()) != 0 {
		t.Fatal("missing preserved seed or checked edits", h.gateway.Failures())
	}
}
