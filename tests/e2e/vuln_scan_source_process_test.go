//go:build e2e

package e2e

import (
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/auditstandards"
	"github.com/grauwolf32/contractor/internal/contracts/auditcontract"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
	"go.yaml.in/yaml/v4"
)

func testVulnScanSourceCallers(t *testing.T) {
	for _, c := range []struct {
		name, version, standardFile string
		textWriter, graph           bool
	}{
		{"source-checklist", "8", "", true, false},
		{"source-checklist-graph", "2", "", true, true},
		{"owasp-wstg-4-2-fast-source-review", "7", "owasp_wstg_4_2_fast_source_review_v7.yaml", true, false},
		{"owasp-asvs-5-0-l1-source-pilot", "7", "owasp_asvs_5_0_l1_source_pilot_v7.yaml", false, false},
		{"owasp-top10-2025-source-risk", "7", "owasp_top10_2025_source_risk_v7.yaml", false, false},
	} {
		t.Run(c.name, func(t *testing.T) {
			const policy = "Pinned policy: only staff can delegate access."
			const sourceCode = "def delegate(actor):\n    if not actor['staff']:\n        raise PermissionError('staff required')\n    return 'delegated'\n"
			tools := withMemoryTools([]string{"fact", "ls", "glob", "read_file", "grep", "read_artifact", "finding", "read_audit_task", "submit_result", "submit_results", "evidence", "list_skills", "load_skill", "load_skill_resource"})
			if c.textWriter {
				tools = append(tools, "write_text_artifact")
			}
			if c.graph {
				tools = append(tools, "graph_summary", "find_symbol", "find_callers", "find_callees", "paths_between", "entrypoint_paths_to")
			}
			stage := domainGatewayStage{name: "vulnerability-source-review", tools: tools}
			stage.steps = []domainGatewayStep{
				toolGatewayStep("read_audit_task", fixedArguments(map[string]any{})),
				toolGatewayStep("load_skill", fixedArguments(map[string]any{"skill_name": "source-review-evidence"})),
				{tool: "load_skill", validate: requireToolOutput("# Source review evidence"), arguments: fixedArguments(map[string]any{"skill_name": "trace-evidence-v2"})},
				{tool: "load_skill_resource", validate: requireToolOutput("# Evidence-bound source tracing"), arguments: fixedArguments(map[string]any{"skill_name": "trace-evidence-v2", "file_path": "references/controls.md"})},
				{tool: "load_skill", validate: requireToolOutput("# Controls and unresolved premises"), arguments: fixedArguments(map[string]any{"skill_name": "vuln-scan-v2"})},
				{tool: "load_skill_resource", validate: requireToolOutput("# Evidence-grounded vulnerability review"), arguments: fixedArguments(map[string]any{"skill_name": "vuln-scan-v2", "file_path": "references/control-absence.md"})},
				{tool: "read_file", validate: requireToolOutput("# Required controls and unseen premises"), arguments: fixedArguments(map[string]any{"path": "app.py", "start_line": 1, "max_lines": 20})},
				toolGatewayStep("read_artifact", stageReadArguments("material", nil)),
			}
			if c.graph {
				stage.steps = append(stage.steps, toolGatewayStep("graph_summary", fixedArguments(map[string]any{})))
			}
			stage.steps = append(stage.steps, toolGatewayStep("evidence", func(request map[string]any) (map[string]any, error) {
				keys, err := assignedAuditKeys(request)
				if err != nil || len(keys) != 1 {
					return nil, fmt.Errorf("wrong immutable task denominator: %v", err)
				}
				reads := findingsToolResponses(request, "read_artifact")
				if len(reads) != 1 {
					return nil, fmt.Errorf("selected policy not read")
				}
				raw, err := artifactTextBytes(reads[0]["text"])
				if err != nil || string(raw) != policy {
					return nil, fmt.Errorf("exact selected policy changed: %v", err)
				}
				code := findingsToolResponses(request, "read_file")
				if len(code) != 1 || !strings.Contains(fmt.Sprint(code[0]), "PermissionError") || c.graph && !hasGraphSummary(request) {
					return nil, fmt.Errorf("source/graph evidence not inspected")
				}
				return map[string]any{"item_key": keys[0], "sources": []any{map[string]any{"kind": "code", "file": "app.py", "start_line": 1, "end_line": 4, "workspace": true}, map[string]any{"kind": "artifact", "namespace": "inputs", "name": "material"}}, "interpretation": "Inspected exact caller, rejecting guard and selected policy; structural process proof only.", "tested_conditions": []string{"Static source and exact selected document"}, "limitations": []string{"Scripted Gateway; no live deployment or semantic model-quality assessment"}}, nil
			}), toolGatewayStep("submit_result", auditResultArguments(map[string]any{"verdict": "inconclusive", "rationale": "The process retained exact source and policy; no model-quality conclusion is claimed.", "limitations": []string{"Scripted Gateway"}})), finalGatewayStep("Retained source and policy evidence", nil))
			h := startConfiguredFindingsHarness(t, []domainGatewayStage{stage}, func(root string) {
				if c.standardFile == "" {
					return
				}
				path := filepath.Join(root, "audit-profiles", c.standardFile)
				raw, err := os.ReadFile(path)
				if err != nil {
					t.Fatal(err)
				}
				var doc map[string]any
				if err := yaml.Unmarshal(raw, &doc); err != nil {
					t.Fatal(err)
				}
				seed := doc["spec"].(map[string]any)["seed_source"].(map[string]any)
				standard := seed["standard"].(map[string]any)
				_, pkg, err := auditstandards.PackageDirectory(filepath.Join(root, "audit-standards", standard["scheme"].(string)+"-"+standard["version"].(string)))
				if err != nil {
					t.Fatal(err)
				}
				if ids, ok := seed["entry_ids"].([]any); ok && len(ids) > 0 {
					seed["entry_ids"] = ids[:1]
				} else {
					seed["entry_ids"] = []string{pkg.Document.Entries[0].ID}
				}
				raw, err = yaml.Marshal(doc)
				if err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(path, raw, 0600); err != nil {
					t.Fatal(err)
				}
			})
			project := createProjectResource(t, h.client, h.baseURL)
			source := uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "fixture", "source", "application/zip", auditProgramZip(t, map[string][]byte{"app.py": []byte(sourceCode)}))
			material := uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "fixture", "policy", "text/plain", []byte(policy))
			inputs := map[string]artifactRef{"source": source, "material": material}
			if c.standardFile == "" {
				inputs["checklist"] = uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "fixture", "checklist", "application/json", mustBasicJSON(t, map[string]any{"schema": "contractor.audit.assertions.v1", "items": []any{map[string]any{"key": "delegation", "version": "1", "statement": "Delegation enforces the declared authorization policy", "scope": map[string]string{"mode": "static"}, "grounds": "Inspect the actual guard and selected policy", "applicability": "supplied source", "allowed_methods": []string{"static"}, "required_evidence": []string{"Exact caller, guard and policy"}}}}))
			}
			draft, _ := basicAuditRequest(t, h, http.MethodPost, "/v1/projects/"+project.ProjectID+"/audits", map[string]any{"profile": map[string]string{"name": c.name, "version": c.version}, "inputs": inputs}, "evidence-draft", 0, http.StatusCreated)
			id := draft["auditId"].(string)
			basicAuditRequest(t, h, http.MethodPost, "/v1/audits/"+id+"/start", nil, "evidence-start", uint64(draft["revision"].(float64)), http.StatusOK)
			tasks := waitBasicTask(t, h, id, 1, "settled")
			if tasks[0].Result == nil || tasks[0].GapCode != nil || len(h.gateway.Failures()) != 0 || h.gateway.CompletedStages() != 1 {
				t.Fatal("source/Skill process failed", h.gateway.Failures())
			}
			var result auditcontract.ResultDocument
			if err := json.Unmarshal(basicTaskArtifact(t, h, id, tasks[0], "result"), &result); err != nil || len(result.Items) != 1 {
				t.Fatal("Runtime result not assembled", err)
			}
			item := result.Items[0]
			if item.Origin.TaskID != tasks[0].Document.TaskID || len(item.TestedConditions) == 0 {
				t.Fatal("assigned task/evidence lost")
			}
			retained := false
			for _, e := range item.Evidence {
				if e.Digest == contentdigest.Bytes([]byte(policy)) {
					if e.ScopeKind != "audit" || e.ScopeID != id || e.Ref.Revision == nil {
						t.Fatal("exact policy ownership lost")
					}
					retained = true
				}
			}
			if !retained {
				t.Fatal("selected policy not retained in native result")
			}
		})
	}
}
