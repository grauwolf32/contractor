//go:build e2e

package e2e

import (
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
)

func testInvestigationDocuments(t *testing.T) {
	for _, c := range []struct {
		name, mode, namespace, output string
		source                        bool
	}{
		{"taint-trace-from-workspace@3", "absent", "analysis", "taint_report", true},
		{"taint-trace-from-workspace-compact@3", "set", "analysis", "taint_report", true},
		{"project-findings-review@2", "single", "findings-review", "report", false},
	} {
		t.Run(c.name, func(t *testing.T) {
			const document = "Pinned supporting policy; it grants no target authority and proves no implementation property."
			tools := withMemoryTools([]string{"list_project_findings", "read_project_finding", "select_project_findings", "read_finding_selection", "read_artifact", "write_text_artifact"})
			if c.source {
				tools = withMemoryTools([]string{"fact", "ls", "glob", "read_file", "grep", "search_def", "list_symbols", "graph_summary", "find_symbol", "find_callers", "find_callees", "paths_between", "entrypoint_paths_to", "attack_surface", "complexity_hotspots", "functions_that_raise", "finding", "annotate_trace", "annotate_validate", "annotate_sink", "changed_paths", "diff", "rollback_changes", "write_text_artifact", "read_artifact", "list_skills", "load_skill", "load_skill_resource"})
			}
			if c.name == "taint-trace-from-workspace-compact@3" {
				tools = append(tools, "read_context_history")
			}
			stage := domainGatewayStage{name: c.name, tools: tools}
			if c.mode == "single" {
				stage.steps = append(stage.steps, toolGatewayStep("read_artifact", stageReadArguments("material", nil)))
			}
			if c.mode == "set" {
				stage.steps = append(stage.steps, toolGatewayStep("read_artifact", stageReadArguments("materials", nil)), toolGatewayStep("read_artifact", func(request map[string]any) (map[string]any, error) {
					reads := findingsToolResponses(request, "read_artifact")
					if len(reads) != 1 {
						return nil, fmt.Errorf("missing set descriptor")
					}
					raw, err := artifactTextBytes(reads[0]["text"])
					if err != nil {
						return nil, err
					}
					set, err := contracts.DecodeMaterialSet(raw)
					if err != nil {
						return nil, err
					}
					if len(set.Materials) != 1 || set.Materials[0].Digest != contentdigest.Bytes([]byte(document)) || set.Materials[0].ScopeKind != "run" {
						return nil, fmt.Errorf("wrong exact local member")
					}
					ref := set.Materials[0].Ref
					return map[string]any{"namespace": ref.Namespace, "name": ref.Name}, nil
				}))
			}
			if c.source {
				stage.steps = append(stage.steps, toolGatewayStep("read_file", fixedArguments(map[string]any{"path": "app.py", "start_line": 1, "max_lines": 10})))
			} else {
				stage.steps = append(stage.steps, toolGatewayStep("list_project_findings", fixedArguments(map[string]any{"limit": 100})))
			}
			stage.steps = append(stage.steps, toolGatewayStep("write_text_artifact", func(request map[string]any) (map[string]any, error) {
				report := "Inspected the fixture; no model-quality or security conclusion is inferred."
				if c.mode == "absent" {
					if _, ok := stageArtifact(request, "material"); ok {
						return nil, fmt.Errorf("unexpected singleton")
					}
					if _, ok := stageArtifact(request, "materials"); ok {
						return nil, fmt.Errorf("unexpected set")
					}
				} else {
					reads := findingsToolResponses(request, "read_artifact")
					if len(reads) == 0 {
						return nil, fmt.Errorf("document was not read")
					}
					raw, err := artifactTextBytes(reads[len(reads)-1]["text"])
					if err != nil || string(raw) != document {
						return nil, fmt.Errorf("selected old document changed: %v", err)
					}
					report += "\nSelected supporting document: " + string(raw)
				}
				return map[string]any{"name": "report", "media_type": "text/markdown", "text": report}, nil
			}), finalGatewayStep("Investigation report retained", map[string]domainArtifactBinding{"report": {namespace: c.namespace, name: "report"}}))
			h := startConfiguredFindingsHarness(t, []domainGatewayStage{stage}, nil)
			project := createProjectResource(t, h.client, h.baseURL)
			inputs := map[string]artifactRef{}
			body := map[string]any{"workflow": c.name, "artifacts": inputs}
			if c.source {
				inputs["source"] = uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "fixture", "source", "application/zip", auditProgramZip(t, map[string][]byte{"app.py": []byte("def target(value):\n    return value\n")}))
				body["parameters"] = map[string]string{"target": "target"}
			}
			var selected artifactRef
			if c.mode != "absent" {
				selected = uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "fixture", "policy", "text/plain", []byte(document))
				if c.mode == "single" {
					inputs["material"] = selected
				} else {
					raw, err := json.Marshal(contracts.MaterialSet{Schema: contracts.MaterialSetSchema, Materials: []contracts.MaterialDescriptor{{ScopeKind: "project", ScopeID: project.ProjectID, Ref: contracts.ArtifactRef{Namespace: selected.Namespace, Name: selected.Name, Revision: selected.Revision}, Digest: contentdigest.Bytes([]byte(document)), MediaType: "text/plain", SizeBytes: int64(len(document))}}})
					if err != nil {
						t.Fatal(err)
					}
					inputs["materials"] = uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "fixture", "selection", "application/json", raw)
				}
				h.gateway.blockNextRequest()
			}
			encoded, err := json.Marshal(body)
			if err != nil {
				t.Fatal(err)
			}
			rid := postProjectRun(t, h.client, h.baseURL, project.ProjectID, "investigation-documents", encoded, false)
			if c.mode != "absent" {
				select {
				case <-h.gateway.blockedRequest():
				case <-h.ctx.Done():
					t.Fatal("No first model request", h.ctx.Err())
				}
				request, err := http.NewRequestWithContext(h.ctx, http.MethodPut, h.baseURL+"/v1/projects/"+project.ProjectID+"/artifacts/fixture/policy", strings.NewReader("New unselected policy must not replace the frozen document."))
				if err != nil {
					t.Fatal(err)
				}
				request.Header.Set("Authorization", "Bearer "+publicToken)
				request.Header.Set("Content-Type", "text/plain")
				request.Header.Set("If-Match", fmt.Sprintf("%q", *selected.Revision))
				response := do(t, h.client, request, http.StatusOK)
				response.Body.Close()
				h.gateway.releaseBlockedRequest()
			}
			waitForFindingsRun(t, h, rid, "succeeded")
			report, _ := download(t, h.client, h.baseURL+"/v1/runs/"+rid+"/outputs/"+c.output)
			if c.mode != "absent" && !strings.Contains(string(report), document) {
				t.Fatal("Exact selected document missing from report")
			}
			if h.gateway.CompletedStages() != 1 || len(h.gateway.Failures()) != 0 {
				t.Fatal("Investigation document proof failed", h.gateway.Failures())
			}
		})
	}
}
