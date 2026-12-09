//go:build e2e

package e2e

import (
	"encoding/json"
	"fmt"
	"net/http"
	"os/exec"
	"strings"
	"sync"
	"testing"

	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/contracts/auditcontract"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/grauwolf32/contractor/internal/telemetry"
	"github.com/jackc/pgx/v5/pgxpool"
)

func testHTTPDiscovery(t *testing.T) {
	version, err := exec.Command("ffuf", "-V").Output()
	if err != nil || string(version) != "ffuf version: 2.3.0\n" {
		t.Fatal("Pinned real ffuf 2.3.0 required")
	}
	for _, mode := range []string{"observed", "wildcard", "invalid-wordlist"} {
		t.Run(mode, func(t *testing.T) {
			var mu sync.Mutex
			paths := []string{}
			target := startEngagementScanTarget(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				mu.Lock()
				paths = append(paths, r.URL.Path)
				mu.Unlock()
				w.Header().Set("Content-Type", "text/plain")
				if mode == "wildcard" {
					fmt.Fprint(w, "No such object: identical wildcard response")
					return
				}
				switch r.URL.Path {
				case "/public":
					fmt.Fprint(w, "Public fixture")
				case "/vault":
					fmt.Fprint(w, "OWNED-TENANT-B-CONTROLLED-SENTINEL")
				default:
					w.WriteHeader(http.StatusNotFound)
					fmt.Fprint(w, "No such object")
				}
			}))
			stages := []domainGatewayStage{}
			if mode != "invalid-wordlist" {
				stages = append(stages, httpDiscoveryReviewStage(target.URL, mode))
			}
			h := startConfiguredFindingsHarness(t, stages, nil)
			pool, err := pgxpool.New(h.ctx, h.databaseURL)
			if err != nil {
				t.Fatal(err)
			}
			defer pool.Close()
			project := createProjectResource(t, h.client, h.baseURL)
			engagement := uploadScanEngagement(t, h.client, h.baseURL, project.ProjectID, target.URL, false)
			brief := uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "fixture", "brief", "text/plain", []byte("Owned anonymous fixture. Discover the selected paths, compare a negative control and inspect actual content. No production or cross-tenant security conclusion is requested; preserve observed effects and limitations."))
			data := []byte("public\nvault\n")
			if mode == "invalid-wordlist" {
				data = []byte("bad\x00word\n")
			}
			wordlist := uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "fixture", "wordlist", "text/plain", data)
			draft, _ := basicAuditRequest(t, h, http.MethodPost, "/v1/projects/"+project.ProjectID+"/audits", map[string]any{"profile": map[string]string{"name": "web-discovery-review", "version": "1"}, "inputs": map[string]artifactRef{"brief": brief, "engagement": engagement, "wordlist": wordlist}, "parameters": map[string]string{"target": target.URL + "/FUZZ"}}, "discovery-draft", 0, http.StatusCreated)
			request, err := http.NewRequest(http.MethodPut, h.baseURL+"/v1/projects/"+project.ProjectID+"/artifacts/fixture/wordlist", strings.NewReader("newer-not-selected\n"))
			if err != nil {
				t.Fatal(err)
			}
			request.Header.Set("Authorization", "Bearer "+publicToken)
			request.Header.Set("Content-Type", "text/plain")
			request.Header.Set("If-Match", fmt.Sprintf("%q", *wordlist.Revision))
			response := do(t, h.client, request, http.StatusOK)
			response.Body.Close()
			id := draft["auditId"].(string)
			basicAuditRequest(t, h, http.MethodPost, "/v1/audits/"+id+"/start", nil, "discovery-start", uint64(draft["revision"].(float64)), http.StatusOK)
			tasks := waitBasicTask(t, h, id, 1, "settled")
			if tasks[0].LastExecution == nil {
				t.Fatal("Missing ordinary Run execution")
			}
			var runID string
			if err = pool.QueryRow(h.ctx, `SELECT run_id FROM audit_executions WHERE execution_id=$1`, *tasks[0].LastExecution).Scan(&runID); err != nil {
				t.Fatal(err)
			}
			wanted := "succeeded"
			if mode == "invalid-wordlist" {
				wanted = "failed"
			}
			status := waitForFindingsRun(t, h, runID, wanted)
			executions, err := runstore.NewPostgresStore(pool, artifactpgtest.NewStorage()).ListStageExecutions(h.ctx, runID)
			wantStages := 2
			if mode == "invalid-wordlist" {
				wantStages = 1
			}
			if err != nil || len(executions) != wantStages {
				t.Fatal("Repeated or missing scan/review", err, len(executions))
			}
			scans := 0
			for _, execution := range executions {
				if execution.StageName != "scan" {
					continue
				}
				scans++
				reports, err := telemetry.NewRepository(pool).ListAllocationReports(h.ctx, execution.StageExecutionID)
				if err != nil || len(reports) != 1 {
					t.Fatal("Missing scanner report", err)
				}
				metrics := reports[0].Report.Worker.Metrics
				if metrics.ModelCalls != nil && *metrics.ModelCalls != 0 {
					t.Fatal("Discovery used a model")
				}
				calls := metrics.Tools["scan_ffuf"].Calls
				if calls == nil || *calls != 1 {
					t.Fatal("Discovery did not run exactly once")
				}
			}
			if scans != 1 {
				t.Fatal("Repeated discovery")
			}
			if mode == "invalid-wordlist" {
				// Input rejection happens before report publication. Keep the
				// trusted failure diagnostics; do not manufacture a report.
				(&scanProcessHarness{ctx: h.ctx, pool: pool}).assertExecution(t, status, "scan_ffuf", "tool_input_invalid")
				_, hasResult := status.Outputs["result"]
				if tasks[0].Result != nil || tasks[0].GapCode == nil || hasResult {
					t.Fatal("Invalid discovery claimed review success")
				}
			} else {
				raw, _ := download(t, h.client, h.baseURL+"/v1/runs/"+runID+"/artifacts/scanner/report")
				var report scanProcessReport
				if json.Unmarshal(raw, &report) != nil || report.Tool != "scan_ffuf" {
					t.Fatal("Missing normalized exact report")
				}

				if tasks[0].Result == nil || tasks[0].GapCode != nil || report.Observation["wordlistEntries"] != float64(2) || report.Observation["scanComplete"] != true || len(status.Outputs) != 2 {
					t.Fatal("Exact report or review missing")
				}
				var result auditcontract.ResultDocument
				if err = json.Unmarshal(basicTaskArtifact(t, h, id, tasks[0], "result"), &result); err != nil || len(result.Items) != 1 || result.Items[0].Verdict != nil || len(result.Items[0].TestedConditions) == 0 {
					t.Fatal("Exploration lost native result/evidence semantics", err)
				}
				retained := false
				for _, source := range result.Items[0].Evidence {
					if source.Digest == contentdigest.Bytes(raw) {
						retained = source.ScopeKind == "audit" && source.ScopeID == id && source.Ref.Revision != nil
					}
				}
				if !retained || len(result.Items[0].Evidence) < 3 {
					t.Fatal("Exact discovery and actual independent HTTP evidence not retained")
				}
			}
			if h.gateway.CompletedStages() != len(stages) || len(h.gateway.Failures()) != 0 {
				t.Fatal("Unexpected review/model calls", h.gateway.Failures())
			}
			mu.Lock()
			captured := append([]string(nil), paths...)
			mu.Unlock()
			if mode == "invalid-wordlist" && len(captured) != 0 {
				t.Fatal("Invalid wordlist reached target")
			}
			counts := map[string]int{}
			for _, path := range captured {
				if path != "/public" && path != "/vault" && path != "/negative-control" {
					t.Fatal("Scope expanded beyond selected discovery/check paths", path)
				}
				counts[path]++
			}
			if mode != "invalid-wordlist" && (counts["/public"] != 1 || counts["/vault"] != 2 || counts["/negative-control"] != 1) {
				t.Fatal("Discovery or target effects repeated", counts)
			}
		})
	}
}

func httpDiscoveryReviewStage(target, mode string) domainGatewayStage {
	stage := domainGatewayStage{name: "http-discovery/" + mode, tools: []string{"read_artifact", "http_request", "http_read_body", "http_history", "http_session_set", "http_session_get", "http_session_clear", "open_source_archive", "list_source_files", "search_source", "read_source", "write_text_artifact", "read_audit_task", "evidence", "submit_result", "submit_results", "list_skills", "load_skill", "load_skill_resource"}}
	body := func(index int) func(map[string]any) (map[string]any, error) {
		return func(request map[string]any) (map[string]any, error) {
			responses := findingsToolResponses(request, "http_request")
			if len(responses) <= index {
				return nil, fmt.Errorf("missing actual capture")
			}
			return map[string]any{"request_id": responses[index]["request_id"], "offset": 0, "length": 4096}, nil
		}
	}
	stage.steps = []domainGatewayStep{
		toolGatewayStep("read_audit_task", fixedArguments(map[string]any{})),
		toolGatewayStep("read_artifact", stageReadArguments("discovery_report", nil)),
		toolGatewayStep("http_request", fixedArguments(map[string]any{"url": target + "/negative-control", "follow_redirects": false})),
		toolGatewayStep("http_read_body", body(0)),
		toolGatewayStep("http_request", func(request map[string]any) (map[string]any, error) {
			reads := findingsToolResponses(request, "read_artifact")
			if len(reads) != 1 {
				return nil, fmt.Errorf("no exact discovery report")
			}
			raw, err := artifactTextBytes(reads[0]["text"])
			if err != nil {
				return nil, err
			}
			var report scanProcessReport
			if json.Unmarshal(raw, &report) != nil || report.Tool != "scan_ffuf" || report.Observation["scanComplete"] != true || report.Observation["wordlistEntries"] != float64(2) {
				return nil, fmt.Errorf("discovery not complete for selected exact wordlist")
			}
			rows, ok := report.Observation["results"].([]any)
			if !ok || len(rows) != 2 {
				return nil, fmt.Errorf("wrong selected paths")
			}
			found := false
			for _, row := range rows {
				value, ok := row.(map[string]any)
				if ok && value["url"] == target+"/vault" {
					found = true
				}
			}
			if !found {
				return nil, fmt.Errorf("selected URL not actually discovered")
			}
			return map[string]any{"url": target + "/vault", "follow_redirects": false}, nil
		}),
		toolGatewayStep("http_read_body", body(1)),
		toolGatewayStep("evidence", func(request map[string]any) (map[string]any, error) {
			exchanges := findingsToolResponses(request, "http_request")
			reads := findingsToolResponses(request, "http_read_body")
			if len(exchanges) != 2 || len(reads) != 2 {
				return nil, fmt.Errorf("missing independent control/effect")
			}
			if mode == "observed" {
				if fmt.Sprint(exchanges[0]["status"]) != "404" || fmt.Sprint(exchanges[1]["status"]) != "200" || !strings.Contains(fmt.Sprint(reads[1]["data"]), "OWNED-TENANT-B-CONTROLLED-SENTINEL") {
					return nil, fmt.Errorf("missing actual effect")
				}
			} else {
				if fmt.Sprint(exchanges[0]["status"]) != "200" || fmt.Sprint(exchanges[1]["status"]) != "200" || reads[0]["data"] != reads[1]["data"] {
					return nil, fmt.Errorf("wildcard control not established")
				}
			}
			keys, err := assignedAuditKeys(request)
			if err != nil || len(keys) != 1 {
				return nil, fmt.Errorf("wrong assignment")
			}
			return map[string]any{"item_key": keys[0], "sources": []any{map[string]any{"kind": "artifact", "namespace": "scanner", "name": "report"}, map[string]any{"kind": "http", "request_id": exchanges[0]["request_id"]}, map[string]any{"kind": "http", "request_id": exchanges[1]["request_id"]}}, "interpretation": "Compared exact scanner leads with fresh actual control/effect; wildcard status alone is not proof", "tested_conditions": []string{"Owned anonymous fixture, selected two-word list, actual bounded control and response bodies"}, "limitations": []string{"No hypothesis, security approval or claim of complete discovery; wildcard matches can be false leads"}}, nil
		}),
		toolGatewayStep("submit_result", auditResultArguments(map[string]any{"rationale": "Recorded the bounded actual discovery/control observations", "limitations": []string{"Scripted fixture; exploration has no vulnerability verdict"}})), finalGatewayStep("Discovery review recorded", nil),
	}
	return stage
}
