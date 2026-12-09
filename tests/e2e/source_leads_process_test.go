//go:build e2e

package e2e

import (
	"encoding/json"
	"fmt"
	"net/http"
	"os/exec"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/contracts/auditcontract"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/grauwolf32/contractor/internal/telemetry"
	"github.com/jackc/pgx/v5/pgxpool"
)

func testSourceLeads(t *testing.T) {
	t.Run("graph", testSourceGraphLead)
	t.Run("semgrep-review", testSemgrepReviewLeads)
}

func testSourceGraphLead(t *testing.T) {
	stage := domainGatewayStage{name: "source-graph-lead", tools: withMemoryTools([]string{"fact", "ls", "glob", "read_file", "grep", "write_text_artifact", "read_artifact", "finding", "read_audit_task", "submit_result", "submit_results", "evidence", "list_skills", "load_skill", "load_skill_resource", "graph_summary", "find_symbol", "find_callers", "find_callees", "paths_between", "entrypoint_paths_to"})}
	stage.steps = []domainGatewayStep{
		toolGatewayStep("read_audit_task", fixedArguments(map[string]any{})),
		toolGatewayStep("graph_summary", fixedArguments(map[string]any{})),
		{tool: "find_symbol", validate: func(request map[string]any) error {
			if !hasGraphSummary(request) {
				return fmt.Errorf("no actual graph")
			}
			return nil
		}, arguments: fixedArguments(map[string]any{"query": "require_staff", "limit": 5})},
		toolGatewayStep("find_callers", func(request map[string]any) (map[string]any, error) {
			id, ok := graphSymbolID(request, "require_staff")
			if !ok {
				return nil, fmt.Errorf("no exact guard symbol")
			}
			return map[string]any{"symbol_id": id, "limit": 5}, nil
		}),
		{tool: "read_file", validate: func(request map[string]any) error {
			if !hasCollectionItem(request, "delegate", true) {
				return fmt.Errorf("cross-file caller was not resolved")
			}
			return nil
		}, arguments: fixedArguments(map[string]any{"path": "app.py", "start_line": 1, "max_lines": 20})},
		toolGatewayStep("read_file", fixedArguments(map[string]any{"path": "guards.py", "start_line": 1, "max_lines": 20})),
		toolGatewayStep("evidence", func(request map[string]any) (map[string]any, error) {
			reads := findingsToolResponses(request, "read_file")
			if len(reads) != 2 || !strings.Contains(fmt.Sprint(reads[0]), "require_staff(actor)") || !strings.Contains(fmt.Sprint(reads[1]), "PermissionError") {
				return nil, fmt.Errorf("actual caller and guard not inspected")
			}
			keys, err := assignedAuditKeys(request)
			if err != nil || len(keys) != 1 {
				return nil, fmt.Errorf("wrong assigned task")
			}
			return map[string]any{"item_key": keys[0], "sources": []any{map[string]any{"kind": "code", "file": "app.py", "start_line": 1, "end_line": 4, "workspace": true}, map[string]any{"kind": "code", "file": "guards.py", "start_line": 1, "end_line": 3, "workspace": true}}, "interpretation": "Inspected caller and rejecting guard before effect", "tested_conditions": []string{"Exact source path with non-staff actor; static inspection only"}, "limitations": []string{"Other entry points and deployment remain untested"}}, nil
		}),
		toolGatewayStep("submit_result", auditResultArguments(map[string]any{"verdict": "refuted", "rationale": "The shown guard rejects non-staff before the selected effect", "limitations": []string{"Scripted fixture; source scope only"}})), finalGatewayStep("Source graph check recorded", nil),
	}
	h := startConfiguredFindingsHarness(t, []domainGatewayStage{stage}, nil)
	project := createProjectResource(t, h.client, h.baseURL)
	source := uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "fixture", "source", "application/zip", auditProgramZip(t, map[string][]byte{"app.py": []byte("from guards import require_staff\ndef delegate(actor):\n    require_staff(actor)\n    return 'delegated'\n"), "guards.py": []byte("def require_staff(actor):\n    if not actor['staff']:\n        raise PermissionError('staff required')\n")}))
	checklist := uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "fixture", "checklist", "application/json", mustBasicJSON(t, map[string]any{"schema": "contractor.audit.assertions.v1", "items": []any{map[string]any{"key": "delegation", "version": "1", "statement": "A non-staff actor can delegate through this exact entry point", "scope": map[string]string{"mode": "static"}, "grounds": "Inspect guard order", "applicability": "supplied source", "allowed_methods": []string{"static"}, "required_evidence": []string{"Exact caller and guard"}}}}))
	draft, _ := basicAuditRequest(t, h, http.MethodPost, "/v1/projects/"+project.ProjectID+"/audits", map[string]any{"profile": map[string]string{"name": "source-checklist-graph", "version": "1"}, "inputs": map[string]artifactRef{"source": source, "checklist": checklist}}, "graph-draft", 0, http.StatusCreated)
	id := draft["auditId"].(string)
	basicAuditRequest(t, h, http.MethodPost, "/v1/audits/"+id+"/start", nil, "graph-start", uint64(draft["revision"].(float64)), http.StatusOK)
	tasks := waitBasicTask(t, h, id, 1, "settled")
	if tasks[0].Result == nil || tasks[0].GapCode != nil {
		t.Fatal("Graph task failed", tasks)
	}
	var result auditcontract.ResultDocument
	if err := json.Unmarshal(basicTaskArtifact(t, h, id, tasks[0], "result"), &result); err != nil || len(result.Items) != 1 {
		t.Fatal("Source evidence missing from graph conclusion", err)
	}
	proofs := 0
	for _, selected := range result.Items[0].Evidence {
		if selected.ScopeKind != "audit" || selected.ScopeID != id || selected.Ref.Revision == nil {
			t.Fatal("Source evidence lost exact Audit ownership")
		}
		if selected.MediaType == "application/json" {
			proofs++
		}
	}
	// The same receipt also retains its shared workspace snapshot.
	if proofs < 2 {
		t.Fatal("Both exact code-region proofs must be retained", proofs)
	}
	if len(h.gateway.Failures()) != 0 || h.gateway.CompletedStages() != 1 {
		t.Fatal("Graph proof failed", h.gateway.Failures())
	}
}

func testSemgrepReviewLeads(t *testing.T) {
	if _, err := exec.LookPath("semgrep"); err != nil {
		t.Fatal("Pinned real Semgrep is required")
	}
	const matched = "def allowed(value):\n    if value != '2 + 2':\n        raise ValueError('not allowlisted')\n    return eval(value)\n\ndef unrestricted(value):\n    return eval(value)\n"
	const empty = "def allowed(value):\n    return str(value)\n"
	reviewer := func(wantMatches int, code string) domainGatewayStage {
		stage := domainGatewayStage{name: fmt.Sprint("semgrep-review/", wantMatches), tools: []string{"fact", "open_source_archive", "list_source_files", "read_source", "search_source", "finding", "write_text_artifact", "read_artifact", "list_skills", "load_skill", "load_skill_resource"}}
		stage.steps = []domainGatewayStep{
			toolGatewayStep("read_artifact", stageReadArguments("scan_report", nil)),
			toolGatewayStep("open_source_archive", fixedArguments(map[string]any{"namespace": "inputs", "name": "source"})),
			toolGatewayStep("read_source", fixedArguments(map[string]any{"path": "app.py", "start_line": 1, "max_lines": 30})),
			toolGatewayStep("write_text_artifact", func(request map[string]any) (map[string]any, error) {
				reads := findingsToolResponses(request, "read_artifact")
				if len(reads) != 1 {
					return nil, fmt.Errorf("no scanner report")
				}
				raw, err := artifactTextBytes(reads[0]["text"])
				if err != nil {
					return nil, err
				}
				var report scanProcessReport
				if json.Unmarshal(raw, &report) != nil || report.Tool != "scan_semgrep" || report.Observation["scanComplete"] != true {
					return nil, fmt.Errorf("scan outcome not retained")
				}
				matches, ok := report.Observation["results"].([]any)
				if !ok || len(matches) != wantMatches {
					return nil, fmt.Errorf("unexpected native matches %v", report.Observation["results"])
				}
				source := findingsToolResponses(request, "read_source")
				if len(source) != 1 || !strings.Contains(fmt.Sprint(source[0]), strings.TrimSpace(code)) {
					return nil, fmt.Errorf("review did not inspect exact original source")
				}
				return map[string]any{"name": "report", "media_type": "text/markdown", "text": "# Bounded source review\nInspected exact scan report and original source. Both guarded and unrestricted matches require separate source reasoning. No exploit was executed. Empty matches do not certify safety; other rules and deployment remain untested."}, nil
			}), finalGatewayStep("Source scan review recorded", map[string]domainArtifactBinding{"report": {namespace: "source-findings", name: "report"}}),
		}
		return stage
	}
	h := startConfiguredFindingsHarness(t, []domainGatewayStage{reviewer(2, matched), reviewer(0, empty)}, nil)
	pool, err := pgxpool.New(h.ctx, h.databaseURL)
	if err != nil {
		t.Fatal(err)
	}
	defer pool.Close()
	store := runstore.NewPostgresStore(pool, artifactpgtest.NewStorage())
	project := createProjectResource(t, h.client, h.baseURL)
	rules := uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "fixture", "rules", "application/yaml", []byte("rules:\n- id: python-eval\n  languages: [python]\n  severity: WARNING\n  message: Evaluation lead only\n  pattern: eval(...)\n"))
	for _, c := range []struct {
		name, code, state string
		invalid           bool
	}{{"matched", matched, "succeeded", false}, {"empty", empty, "succeeded", false}, {"invalid", matched, "failed", true}} {
		t.Run(c.name, func(t *testing.T) {
			zip := auditProgramZip(t, map[string][]byte{"app.py": []byte(c.code)})
			source := uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "fixture", "source-"+c.name, "application/zip", zip)
			selected := rules
			if c.invalid {
				selected = uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "fixture", "bad-rules", "application/yaml", []byte("rules: []\n"))
			}
			// Advance current bytes before launch; both Stages must use the exact old input.
			request, err := http.NewRequest(http.MethodPut, h.baseURL+"/v1/projects/"+project.ProjectID+"/artifacts/fixture/"+source.Name, strings.NewReader("newer invalid ZIP must not be used"))
			if err != nil {
				t.Fatal(err)
			}
			request.Header.Set("Authorization", "Bearer "+publicToken)
			request.Header.Set("Content-Type", "application/zip")
			request.Header.Set("If-Match", fmt.Sprintf("%q", *source.Revision))
			response := do(t, h.client, request, http.StatusOK)
			response.Body.Close()
			body := mustBasicJSON(t, map[string]any{"workflow": "semgrep-source-review@1", "artifacts": map[string]artifactRef{"source": source, "rulepack": selected}})
			id := postProjectRun(t, h.client, h.baseURL, project.ProjectID, "semgrep-review-"+c.name, body, false)
			status := waitForFindingsRun(t, h, id, c.state)
			executions, err := store.ListStageExecutions(h.ctx, id)
			want := 2
			if c.invalid {
				want = 1
			}
			if err != nil || len(executions) != want {
				t.Fatal("Scanner/review Stage count changed", len(executions), err)
			}
			scans := 0
			for _, execution := range executions {
				if execution.StageName != "scan" {
					continue
				}
				scans++
				reports, err := telemetry.NewRepository(pool).ListAllocationReports(h.ctx, execution.StageExecutionID)
				if err != nil || len(reports) != 1 {
					t.Fatal("Missing scanner telemetry", err)
				}
				metrics := reports[0].Report.Worker.Metrics
				if metrics.ModelCalls != nil && *metrics.ModelCalls != 0 {
					t.Fatal("Scanner used a model")
				}
				counter := metrics.Tools["scan_semgrep"].Calls
				if counter == nil || *counter != 1 {
					t.Fatal("Scan was not invoked exactly once")
				}
			}
			if scans != 1 {
				t.Fatal("Repeated full-project scan")
			}
			raw, _ := download(t, h.client, h.baseURL+"/v1/runs/"+id+"/artifacts/scanner/report")
			var report scanProcessReport
			if json.Unmarshal(raw, &report) != nil || report.Observation["sourceDigest"] != contentdigest.Bytes(zip) {
				t.Fatal("Scanner followed current instead of exact original source")
			}
			if c.invalid {
				if !strings.Contains(string(raw), "semgrep_rulepack_invalid") {
					t.Fatal("Invalid rules did not fail explicitly")
				}
				if _, ok := status.Outputs["report"]; ok {
					t.Fatal("Failed preparation produced review")
				}
			} else {
				if len(status.Outputs) != 2 {
					t.Fatal("Missing exact scanner/review outputs")
				}
			}
		})
	}
	if h.gateway.CompletedStages() != 2 || len(h.gateway.Failures()) != 0 {
		t.Fatal("Unexpected review/model calls", h.gateway.Failures())
	}
	page, _ := basicAuditRequest(t, h, http.MethodGet, "/v1/projects/"+project.ProjectID+"/findings?limit=100", nil, "", 0, http.StatusOK)
	if len(page["items"].([]any)) != 0 {
		t.Fatal("Scanner matches published Findings automatically")
	}
}
