//go:build e2e

package e2e

import (
	"bytes"
	"fmt"
	"net/http"
	"strings"
	"testing"

	publicapi "github.com/grauwolf32/contractor/internal/publicclient/generated"
)

// Exercise the actual prepared bindings, Worker checks, repeat rewrite and
// terminal publication with a scripted model. No application is executed.
func testIncrementalDocuments(t *testing.T) {
	for _, tc := range []struct {
		kind, workflow string
		draft          bool
	}{
		{"openapi", "openapi-from-workspace@10", false},
		{"likec4", "likec4-from-workspace@9", false},
		{"openapi", "openapi-from-workspace@10", true},
		{"openapi", "openapi-with-groups@1", false},
		{"likec4", "likec4-with-groups@1", false},
		{"openapi", "openapi-with-reminder@1", false},
		{"likec4", "likec4-with-groups@1", true},
		{"openapi", "openapi-from-workspace@11", false},
		{"likec4", "likec4-from-workspace@10", false},
		{"openapi", "openapi-with-groups@2", false},
	} {
		groups := strings.Contains(tc.workflow, "-groups")
		scoped := groups || strings.Contains(tc.workflow, "-reminder")
		resume := !tc.draft && !scoped
		slot := tc.kind
		if tc.draft {
			slot = "draft_" + slot
		}
		name := slot
		checkpoint := tc.workflow == "openapi-from-workspace@11" || tc.workflow == "likec4-from-workspace@10" || tc.workflow == "openapi-with-groups@2"
		if scoped || checkpoint {
			name = tc.workflow + "-" + slot
		}
		t.Run(name, func(t *testing.T) {
			tools := []string{"ls", "glob", "read_file", "grep", "read_context_history"}
			var first, second []domainGatewayStep
			var want string
			finish := "finish_" + tc.kind + "_pass"
			if tc.kind == "openapi" {
				tools = append(tools, "load_openapi", "get_openapi_info", "set_openapi_info", "list_openapi_servers", "set_openapi_servers", "list_openapi_tags", "set_openapi_tags", "list_openapi_paths", "get_openapi_path", "upsert_openapi_path", "list_openapi_components", "get_openapi_component", "upsert_openapi_component", "upsert_openapi_paths", "validate_openapi", finish)
				first = append(first, toolGatewayStep("set_openapi_info", fixedArguments(map[string]any{
					"title": "Widget Service", "description": "Widget availability by ID.",
				})))
				for _, step := range openAPIBuildGatewayStage(nil).steps {
					if step.tool == "upsert_openapi_component" || step.tool == "upsert_openapi_path" {
						first = append(first, step)
					}
				}
				second = []domainGatewayStep{toolGatewayStep("upsert_openapi_component", fixedArguments(map[string]any{
					"section": "schemas", "name": "WidgetStatus", "component": map[string]any{"type": "string"}, "evidence_files": []any{"app.py"},
				}))}
				want = "WidgetStatus"
			} else {
				tools = append(tools, "load_likec4", "read_likec4", "append_likec4", "replace_likec4", "validate_likec4", finish)
				first = []domainGatewayStep{toolGatewayStep("append_likec4", fixedArguments(map[string]any{"content": likeC4Seed + likeC4ModelBlock + likeC4ViewsBlock}))}
				second = []domainGatewayStep{toolGatewayStep("append_likec4", fixedArguments(map[string]any{"content": "\nviews { view services { include * } }\n"}))}
				want = "view services"
			}
			count := 3
			if tc.draft {
				count = 9
			}
			read := map[string]string{"openapi": "get_openapi_info", "likec4": "read_likec4"}[tc.kind]
			if groups {
				second = nil // An unchanged first extension must still carry both open groups.
				if tc.kind == "openapi" {
					want = "Widget Service"
				} else {
					want = "model"
				}
			}
			var scripts []domainGatewayStage
			for i := range count {
				var steps []domainGatewayStep
				steps = append(steps, toolGatewayStep("read_file", fixedArguments(map[string]any{"path": "app.py"})))
				if scoped && i > 0 {
					steps = append(steps, toolGatewayStep(read, fixedArguments(map[string]any{})))
				}
				switch i {
				case 0:
					steps = append(steps, first...)
				case 1:
					steps = append(steps, second...)
				}
				remaining := ""
				if tc.draft && !groups {
					remaining = "manual review pending"
				}
				if scoped && !groups && i == 0 {
					remaining = "inspect billing"
				}
				args := map[string]any{"reviewed": "app.py", "remaining": remaining}
				if groups {
					args["opened"], args["resolved"] = []any{}, []any{}
					if i == 0 {
						args["opened"] = []any{"billing", "shipping"}
					}
					if i == 2 && !tc.draft {
						args["resolved"] = []any{
							map[string]any{"group": "billing", "outcome": "checked", "reason": "billing.py only defines a value object"},
							map[string]any{"group": "shipping", "outcome": "excluded", "reason": "shipping.py is a test helper"},
						}
					}
				}
				end := finalGatewayStep("Checked this batch.", nil)
				end.validate = func(req map[string]any) error {
					if scoped && i > 0 {
						reads := findingsToolResponses(req, read)
						if len(reads) != 1 {
							return fmt.Errorf("missing document read %s", read)
						}
						view, ok := reads[0]["previousPass"].(map[string]any)
						if !ok || view["reviewed"] != "app.py" || len(view) != map[bool]int{true: 3, false: 2}[groups] {
							return fmt.Errorf("unexpected scope projection %v", view)
						}
						if groups && fmt.Sprint(view["openGroups"]) != "[billing shipping]" {
							return fmt.Errorf("lost unfinished groups %v", view)
						}
						if !groups && i == 1 && view["remaining"] != "inspect billing" {
							return fmt.Errorf("missing reminder")
						}
					}
					responses := findingsToolResponses(req, finish)
					decision := "continue"
					if i == 2 && !tc.draft {
						decision = "stop"
					}
					if len(responses) != 1 || responses[0]["ready"] != true || responses[0]["decision"] != decision {
						return fmt.Errorf("pass %d expected %s, got %.400v", i, decision, responses)
					}
					return nil
				}
				steps = append(steps, toolGatewayStep(finish, fixedArguments(args)), end)
				if i == 1 && resume {
					// Fail after both the edit and progress have committed. Resume
					// must compare to the original seed and update progress by CAS.
					steps[len(steps)-1].modelFail = true
					scripts = append(scripts, domainGatewayStage{name: slot + "-interrupted", tools: tools, steps: steps})
					steps = []domainGatewayStep{toolGatewayStep(finish, fixedArguments(map[string]any{"reviewed": "app.py after resume", "remaining": ""})), end}
				}
				scripts = append(scripts, domainGatewayStage{name: fmt.Sprintf("%s-pass-%d", slot, i), tools: tools, steps: steps})
			}
			h := startConfiguredFindingsHarness(t, scripts, nil)
			project := createProjectResource(t, h.client, h.baseURL)
			archive := projectSourceArchive(t)
			if scoped {
				archive = workerObservationArchive(t, map[string]string{"app.py": projectSource, "billing.py": "class Bill: pass", "shipping.py": "# test helper"})
			}
			source := uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "fixture", "source", "application/zip", archive)
			inputs := map[string]artifactRef{"source": source}
			path := "outputs/" + tc.kind
			versions := count
			if checkpoint && groups {
				path = "design/pet-api"
				inputs["existing_openapi"] = uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "design", "pet-api", "application/yaml", []byte("openapi: 3.1.0\ninfo: {title: Example, version: 1.0.0}\npaths: {}\n"))
				versions++
			}
			endpoint := h.baseURL + "/v1/projects/" + project.ProjectID + "/artifacts/" + path
			checkVersions := func(expected int) {
				t.Helper()
				var history publicapi.ArtifactPage
				getAuthenticatedJSON(t, h.client, endpoint+"/versions?limit=20", &history)
				if len(history.Items) != expected {
					t.Fatalf("Project document revisions = %d, want %d", len(history.Items), expected)
				}
				seen := map[publicapi.Revision]bool{}
				for i, item := range history.Items {
					if item.Artifact.Revision == "" || seen[item.Artifact.Revision] || item.Current != (i == 0) {
						t.Fatal("missing or duplicate Project revision")
					}
					seen[item.Artifact.Revision] = true
				}
			}
			rid := postProjectRun(t, h.client, h.baseURL, project.ProjectID, "incremental-"+slot, projectRunRequest(tc.workflow, inputs), false)
			if resume {
				failed := waitForFindingsRun(t, h, rid, "failed")
				if checkpoint {
					checkVersions(1)
				}
				if failed.ResumeStageExecutionID == nil || h.gateway.CompletedStages() != 2 {
					t.Fatal("missing continuation after saved progress")
				}
				basicAuditRequest(t, h, http.MethodPost, "/v1/runs/"+rid+"/resume", map[string]string{"stageExecutionId": *failed.ResumeStageExecutionID}, "", 0, http.StatusAccepted)
			}
			waitForFindingsRun(t, h, rid, "succeeded")
			data, _ := download(t, h.client, h.baseURL+"/v1/runs/"+rid+"/outputs/"+slot)
			if checkpoint {
				checkVersions(versions)
				current, _ := download(t, h.client, endpoint)
				if !bytes.Equal(current, data) {
					t.Fatal("Project document differs from final checked revision")
				}
			}
			if !bytes.Contains(data, []byte(want)) || h.gateway.CompletedStages() != len(scripts) || len(h.gateway.Failures()) > 0 {
				t.Fatal("missing cumulative output or wrong iteration count", h.gateway.Failures())
			}
		})
	}
}
