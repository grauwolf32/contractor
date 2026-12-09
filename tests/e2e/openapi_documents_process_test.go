//go:build e2e

package e2e

import (
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/auditcontract"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
)

func testOpenAPIDocuments(t *testing.T) {
	for _, c := range []struct{ mode, documents string }{{"observe", "absent"}, {"observe", "single"}, {"trace", "set"}} {
		t.Run(c.mode+"-"+c.documents, func(t *testing.T) {
			const document = "Pinned architecture policy describes intent; source and deployment observations still require evidence."
			tools := []string{"list_skills", "load_skill", "load_skill_resource", "ls", "glob", "read_file", "grep", "search_def", "list_symbols", "graph_summary", "find_symbol", "find_callers", "find_callees", "paths_between", "entrypoint_paths_to", "attack_surface", "complexity_hotspots", "functions_that_raise", "read_audit_task", "submit_result", "submit_results", "evidence", "finding", "fact", "read_artifact"}
			if c.mode == "trace" {
				tools = append(tools, "write_text_artifact", "annotate_trace", "annotate_validate", "annotate_sink", "changed_paths", "diff", "rollback_changes")
			}
			stage := domainGatewayStage{name: "openapi-documents/" + c.mode, tools: withMemoryTools(tools), steps: []domainGatewayStep{toolGatewayStep("read_audit_task", fixedArguments(map[string]any{}))}}
			if c.documents == "single" {
				stage.steps = append(stage.steps, toolGatewayStep("read_artifact", stageReadArguments("material", nil)))
			}
			if c.documents == "set" {
				stage.steps = append(stage.steps, toolGatewayStep("read_artifact", stageReadArguments("materials", nil)), toolGatewayStep("read_artifact", func(request map[string]any) (map[string]any, error) {
					reads := findingsToolResponses(request, "read_artifact")
					if len(reads) != 1 {
						return nil, fmt.Errorf("missing exact set descriptor")
					}
					raw, err := artifactTextBytes(reads[0]["text"])
					if err != nil {
						return nil, err
					}
					set, err := contracts.DecodeMaterialSet(raw)
					if err != nil || len(set.Materials) != 1 || set.Materials[0].ScopeKind != "run" || set.Materials[0].Digest != contentdigest.Bytes([]byte(document)) {
						return nil, fmt.Errorf("wrong local exact member: %v", err)
					}
					return map[string]any{"namespace": set.Materials[0].Ref.Namespace, "name": set.Materials[0].Ref.Name}, nil
				}))
			}
			stage.steps = append(stage.steps, toolGatewayStep("graph_summary", fixedArguments(map[string]any{})), toolGatewayStep("read_file", fixedArguments(map[string]any{"path": "app.py", "start_line": 1, "max_lines": 100})), toolGatewayStep("evidence", func(request map[string]any) (map[string]any, error) {
				keys, err := assignedAuditKeys(request)
				if err != nil {
					return nil, err
				}
				if len(keys) != 1 {
					return nil, fmt.Errorf("wrong assigned operation count")
				}
				sources := []any{map[string]any{"kind": "code", "file": "app.py", "start_line": 8, "end_line": 17, "workspace": true}}
				if c.documents == "absent" {
					for _, slot := range []string{"material", "materials"} {
						if _, ok := stageArtifact(request, slot); ok {
							return nil, fmt.Errorf("unexpected optional document")
						}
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
					namespace, name := "inputs", "material"
					if c.documents == "set" {
						raw, err = artifactTextBytes(reads[0]["text"])
						if err != nil {
							return nil, err
						}
						set, err := contracts.DecodeMaterialSet(raw)
						if err != nil {
							return nil, err
						}
						namespace, name = set.Materials[0].Ref.Namespace, set.Materials[0].Ref.Name
					}
					sources = append(sources, map[string]any{"kind": "artifact", "namespace": namespace, "name": name})
				}
				return map[string]any{"item_key": keys[0], "sources": sources, "interpretation": "Inspected one assigned operation in pinned source and relevant declared policy.", "tested_conditions": []string{"Static one-operation fixture; no target request"}, "limitations": []string{"Scripted model; no deployment observations"}}, nil
			}), toolGatewayStep("submit_result", auditResultArguments(map[string]any{"rationale": "The assigned source operation and available exact document were inspected; this fixture makes no security-quality claim.", "limitations": []string{"Scripted model; no active target check"}})), finalGatewayStep("Recorded operation exploration", nil))
			h := startConfiguredFindingsHarness(t, []domainGatewayStage{stage}, nil)
			project := createProjectResource(t, h.client, h.baseURL)
			source := uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "fixture", "source", "application/zip", projectSourceArchive(t))
			contract := []byte(`{"openapi":"3.1.0","info":{"title":"Widget fixture","version":"1"},"paths":{"/widgets/{widget_id}":{"get":{"operationId":"getWidget","parameters":[{"name":"widget_id","in":"path","required":true,"schema":{"type":"string"}}],"responses":{"200":{"description":"Widget availability"}}}}}}`)
			api := uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "fixture", "openapi", "application/json", contract)
			inputs := map[string]artifactRef{"source": source, "openapi": api}
			var selected artifactRef
			if c.documents != "absent" {
				selected = uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "fixture", "policy", "text/plain", []byte(document))
				if c.documents == "single" {
					inputs["material"] = selected
				} else {
					raw, err := json.Marshal(contracts.MaterialSet{Schema: contracts.MaterialSetSchema, Materials: []contracts.MaterialDescriptor{{ScopeKind: "project", ScopeID: project.ProjectID, Ref: contracts.ArtifactRef{Namespace: selected.Namespace, Name: selected.Name, Revision: selected.Revision}, Digest: contentdigest.Bytes([]byte(document)), MediaType: "text/plain", SizeBytes: int64(len(document))}}})
					if err != nil {
						t.Fatal(err)
					}
					inputs["materials"] = uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "fixture", "selection", "application/json", raw)
				}
			}
			draft, _ := basicAuditRequest(t, h, http.MethodPost, "/v1/projects/"+project.ProjectID+"/audits", map[string]any{"profile": map[string]string{"name": "openapi-operation-" + c.mode, "version": "3"}, "inputs": inputs, "scope": map[string]string{"objective": "Explore one exact operation against source and selected policy"}}, "draft", 0, http.StatusCreated)
			if c.documents != "absent" {
				request, err := http.NewRequestWithContext(h.ctx, http.MethodPut, h.baseURL+"/v1/projects/"+project.ProjectID+"/artifacts/fixture/policy", strings.NewReader("A newer unselected policy must not replace the exact old input."))
				if err != nil {
					t.Fatal(err)
				}
				request.Header.Set("Authorization", "Bearer "+publicToken)
				request.Header.Set("Content-Type", "text/plain")
				request.Header.Set("If-Match", fmt.Sprintf("%q", *selected.Revision))
				response := do(t, h.client, request, http.StatusOK)
				response.Body.Close()
			}
			id := draft["auditId"].(string)
			basicAuditRequest(t, h, http.MethodPost, "/v1/audits/"+id+"/start", nil, "start", uint64(draft["revision"].(float64)), http.StatusOK)
			tasks := waitBasicTask(t, h, id, 2, "settled")
			if tasks[0].Document.Workflow != "prepare" || tasks[1].Document.Workflow != "trace" || tasks[1].GapCode != nil || tasks[1].Result == nil || tasks[1].Document.Hypothesis != nil {
				t.Fatal("Original preparation/check flow changed", tasks)
			}
			var result auditcontract.ResultDocument
			if err := json.Unmarshal(basicTaskArtifact(t, h, id, tasks[1], "result"), &result); err != nil || len(result.Items) != 1 {
				t.Fatal("Canonical result missing", err)
			}
			item := result.Items[0]
			if item.Verdict != nil || item.Origin.TaskID != tasks[1].Document.TaskID || len(item.TestedConditions) != 1 || len(item.Evidence) == 0 {
				t.Fatal("Runtime exploratory result changed")
			}
			retained := false
			for _, e := range item.Evidence {
				if e.Digest == contentdigest.Bytes([]byte(document)) {
					if e.ScopeKind != "audit" || e.ScopeID != id || e.Ref.Revision == nil || e.SizeBytes != int64(len(document)) {
						t.Fatal("Document lost exact Audit evidence provenance")
					}
					retained = true
				}
			}
			if retained != (c.documents != "absent") {
				t.Fatal("Retained document differs from selected input")
			}
			for {
				current := basicAuditGet(t, h, id)
				if current["state"] == "completed" {
					if int(current["submittedRunCount"].(float64)) != 2 {
						t.Fatal("Preparation or operation duplicated")
					}
					break
				}
				basicPoll(t, h)
			}
			if h.gateway.CompletedStages() != 1 || len(h.gateway.Failures()) != 0 {
				t.Fatal("Unexpected model activity", h.gateway.Failures())
			}
		})
	}
}
