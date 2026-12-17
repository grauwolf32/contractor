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

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
	publicapi "github.com/grauwolf32/contractor/internal/publicclient/generated"
)

// Exercise the shipped profile through config, scheduling, private wire,
// Runtime hydration, the model boundary and ordinary output publication.
func testWorkspaceMaterials(t *testing.T) {
	t.Run("openapi", testOpenAPIMaterials)
	t.Run("likec4", testLikeC4Materials)
}

func testOpenAPIMaterials(t *testing.T) {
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

func testLikeC4Materials(t *testing.T) {
	const draft = "Document the widget service."
	const revision = "The widget service calls inventory."
	const reference = "Reference for the selected inventory interface."
	stage := domainGatewayStage{name: "likec4/likec4_build", tools: []string{
		"ls", "glob", "read_file", "grep", "view_image", "save_file", "read_context_history",
		"load_likec4", "read_likec4", "append_likec4", "replace_likec4", "validate_likec4", "check_likec4_views",
	}, steps: []domainGatewayStep{
		toolGatewayStep("read_file", fixedArguments(map[string]any{"path": "notes.md"})),
		toolGatewayStep("ls", fixedArguments(map[string]any{"path": "references"})),
		toolGatewayStep("read_file", func(request map[string]any) (map[string]any, error) {
			results := findingsToolResponses(request, "ls")
			if len(results) != 1 {
				return nil, fmt.Errorf("missing reference directory")
			}
			entries, _ := results[0]["entries"].([]any)
			if len(entries) != 1 {
				return nil, fmt.Errorf("unexpected number of mounted references %d", len(entries))
			}
			item, _ := entries[0].(map[string]any)
			path, _ := item["path"].(string)
			if !strings.HasPrefix(path, "references/material-") || !strings.HasSuffix(path, ".txt") {
				return nil, fmt.Errorf("unexpected material path")
			}
			return map[string]any{"path": path}, nil
		}),
		toolGatewayStep("read_likec4", fixedArguments(nil)),
		toolGatewayStep("save_file", fixedArguments(map[string]any{"path": "notes.md", "text": revision})),
		toolGatewayStep("read_file", fixedArguments(map[string]any{"path": "notes.md"})),
		toolGatewayStep("append_likec4", fixedArguments(map[string]any{"content": likeC4ModelBlock + likeC4ViewsBlock})),
		toolGatewayStep("check_likec4_views", fixedArguments(nil)),
		finalGatewayStep("Updated model and notes", map[string]domainArtifactBinding{"architecture": {namespace: "builder", name: "architecture"}, "revised": {namespace: "builder", name: "revised"}}),
	}}
	stage.steps[6].validate = func(request map[string]any) error {
		reads := findingsToolResponses(request, "read_file")
		model := findingsToolResponses(request, "read_likec4")
		if len(reads) != 3 || !strings.Contains(fmt.Sprint(reads[0]), draft) || !strings.Contains(fmt.Sprint(reads[1]), reference) || !strings.Contains(fmt.Sprint(reads[2]), revision) || len(model) != 1 || !strings.Contains(fmt.Sprint(model[0]), "element actor") {
			return fmt.Errorf("expected draft, selected reference, revised text and exact diagram seed")
		}
		return nil
	}
	stage.steps[8].validate = func(request map[string]any) error {
		checks := findingsToolResponses(request, "check_likec4_views")
		if len(checks) != 1 || checks[0]["ready"] != true {
			return fmt.Errorf("views were not ready: %v", checks)
		}
		return nil
	}
	blank := domainGatewayStage{name: stage.name, tools: stage.tools, steps: []domainGatewayStep{
		stage.steps[0], stage.steps[3], stage.steps[4],
		toolGatewayStep("append_likec4", fixedArguments(map[string]any{"content": likeC4Seed + likeC4ModelBlock + likeC4ViewsBlock})),
		stage.steps[7], stage.steps[8],
	}}
	blank.steps[3].validate = func(request map[string]any) error {
		model := findingsToolResponses(request, "read_likec4")
		if len(model) != 1 || model[0]["text"] != "" {
			return fmt.Errorf("unseeded diagram must begin empty")
		}
		return nil
	}
	h := startConfiguredFindingsHarness(t, []domainGatewayStage{stage, blank}, nil)
	project := createProjectResource(t, h.client, h.baseURL)
	upload := func(name, media string, data []byte) artifactRef {
		return uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "fixture", name, media, data)
	}
	selected := upload("reference", "text/plain", []byte(reference))
	raw, err := json.Marshal(contracts.MaterialSet{Schema: contracts.MaterialSetSchema, Materials: []contracts.MaterialDescriptor{{
		ScopeKind: "project", ScopeID: project.ProjectID, Ref: contracts.ArtifactRef{Namespace: selected.Namespace, Name: selected.Name, Revision: selected.Revision}, Digest: contentdigest.Bytes([]byte(reference)), MediaType: "text/plain", SizeBytes: int64(len(reference)),
	}}})
	if err != nil {
		t.Fatal(err)
	}
	inputs := map[string]artifactRef{"references": upload("selection", "application/json", raw), "draft": upload("draft", "text/markdown", []byte(draft)), "existing_likec4": upload("seed", "text/vnd.likec4", []byte(likeC4Seed))}
	for i, materials := range []map[string]artifactRef{inputs, {"draft": inputs["draft"]}} {
		rid := postProjectRun(t, h.client, h.baseURL, project.ProjectID, fmt.Sprintf("likec4-materials-%d", i), projectRunRequest("likec4-from-materials@1", materials), false)
		waitForFindingsRun(t, h, rid, "succeeded")
		for slot, want := range map[string]string{"architecture": likeC4Seed + likeC4ModelBlock + likeC4ViewsBlock, "revised": revision} {
			data, _ := download(t, h.client, h.baseURL+"/v1/runs/"+rid+"/outputs/"+slot)
			if string(data) != want {
				t.Errorf("unexpected output %s", slot)
			}
		}
	}
	if h.gateway.CompletedStages() != 2 || len(h.gateway.Failures()) > 0 {
		t.Fatal(h.gateway.Failures())
	}
}

func TestProjectMaterialSelectionAcrossProductionProcesses(t *testing.T) {
	const draft = "Describe the widget service."
	const revision = "Inventory receives the order."
	member := func(i int) domainGatewayStep {
		return toolGatewayStep("read_file", func(request map[string]any) (map[string]any, error) {
			results := findingsToolResponses(request, "ls")
			if len(results) != 1 {
				return nil, fmt.Errorf("missing file list")
			}
			items, _ := results[0]["entries"].([]any)
			if len(items) != 2 {
				return nil, fmt.Errorf("expected exactly two selected files, got %d", len(items))
			}
			entry, _ := items[i].(map[string]any)
			return map[string]any{"path": entry["path"]}, nil
		})
	}
	save := toolGatewayStep("save_file", fixedArguments(map[string]any{"path": "notes.md", "text": revision}))
	save.validate = func(req map[string]any) error {
		reads := findingsToolResponses(req, "read_file")
		if len(reads) != 3 || !strings.Contains(fmt.Sprint(reads[0]), draft) {
			return fmt.Errorf("draft was not mounted")
		}
		for _, want := range []string{"original north", "original south"} {
			if !strings.Contains(fmt.Sprint(reads[1:]), want) {
				return fmt.Errorf("missing %s", want)
			}
		}
		if strings.Contains(fmt.Sprint(req["messages"]), "outside selection") {
			return fmt.Errorf("unselected text disclosed")
		}
		return nil
	}
	stage := domainGatewayStage{name: "likec4_build", tools: []string{"ls", "glob", "read_file", "grep", "view_image", "save_file", "read_context_history", "load_likec4", "read_likec4", "append_likec4", "replace_likec4", "validate_likec4", "check_likec4_views"}, steps: []domainGatewayStep{
		toolGatewayStep("read_file", fixedArguments(map[string]any{"path": "notes.md"})),
		toolGatewayStep("ls", fixedArguments(map[string]any{"path": "references"})), member(0), member(1), save,
		toolGatewayStep("append_likec4", fixedArguments(map[string]any{"content": likeC4Seed + likeC4ModelBlock + likeC4ViewsBlock})),
		toolGatewayStep("check_likec4_views", fixedArguments(nil)),
		finalGatewayStep("Updated model and notes", map[string]domainArtifactBinding{"architecture": {namespace: "builder", name: "architecture"}, "revised": {namespace: "builder", name: "revised"}}),
	}}
	h := startConfiguredFindingsHarness(t, []domainGatewayStage{stage, stage}, nil)
	p := createProjectResource(t, h.client, h.baseURL).ProjectID
	upload := func(name, media, content string) artifactRef {
		return uploadProjectScopeArtifact(t, h.client, h.baseURL, p, "docs", name, media, []byte(content))
	}
	d := upload("draft", "text/markdown", draft)
	a := upload("north", "text/plain", "original north")
	b := upload("south", "text/plain", "original south")
	upload("private", "text/plain", "outside selection")
	body, err := json.Marshal(map[string]any{"workflow": "likec4-from-materials@2", "artifacts": map[string]artifactRef{"draft": d}, "materialSets": map[string][]artifactRef{"references": {b, a, b}}})
	if err != nil {
		t.Fatal(err)
	}
	for i := range 2 {
		rid := postProjectRun(t, h.client, h.baseURL, p, fmt.Sprintf("selected-%d", i), body, false)
		waitForFindingsRun(t, h, rid, "succeeded")
		if i == 0 {
			r, err := http.NewRequest(http.MethodPut, h.baseURL+"/v1/projects/"+p+"/artifacts/docs/north", strings.NewReader("outside selection"))
			if err != nil {
				t.Fatal(err)
			}
			r.Header.Set("Authorization", "Bearer "+publicToken)
			r.Header.Set("Content-Type", "text/plain")
			r.Header.Set("If-Match", fmt.Sprintf("%q", *a.Revision))
			response := do(t, h.client, r, http.StatusOK)
			response.Body.Close()
		}
		var result publicapi.RunRepeatDraftResponse
		getAuthenticatedJSON(t, h.client, h.baseURL+"/v1/runs/"+rid+"/repeat-draft", &result)
		if result.Draft == nil || result.Draft.Inputs["references"].Members == nil {
			t.Fatal("missing repeat", result.Notices)
		}
		refs := *result.Draft.Inputs["references"].Members
		if len(refs) != 2 {
			t.Fatal("missing verified selection")
		}
		wanted := map[string]bool{*a.Revision: true, *b.Revision: true}
		next := []publicapi.ExactArtifactRef{}
		for _, m := range refs {
			delete(wanted, string(m.Artifact.Revision))
			next = append(next, m.Artifact)
		}
		if len(wanted) != 0 {
			t.Fatal("repeat retargeted")
		}
		if i == 0 {
			body, err = json.Marshal(map[string]any{"workflow": "likec4-from-materials@2", "artifacts": map[string]artifactRef{"draft": d}, "materialSets": map[string][]publicapi.ExactArtifactRef{"references": next}})
			if err != nil {
				t.Fatal(err)
			}
		}
		deleteASVSBacktraceRun(t, h.ctx, h.client, h.baseURL, rid)
	}
	if h.gateway.CompletedStages() != 2 || len(h.gateway.Failures()) > 0 {
		t.Fatal(h.gateway.Failures())
	}
}
