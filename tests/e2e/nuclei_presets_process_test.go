//go:build e2e

package e2e

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	plannersession "github.com/grauwolf32/contractor/internal/planner/session"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/jackc/pgx/v5/pgxpool"
	"go.yaml.in/yaml/v4"
)

func testNucleiPresets(t *testing.T) {
	const pin = "sha256:51a3bd4eef14e95bdeb0bad14ca4bd9bd455479a7044b244b76dee8f6dba5014"
	root := os.Getenv("CONTRACTOR_TEST_NUCLEI_TEMPLATES_DIR")
	if root == "" {
		t.Fatal("Set CONTRACTOR_TEST_NUCLEI_TEMPLATES_DIR to the provisioned immutable full package; this external-engine opt-in gate never downloads rules")
	}
	if _, err := os.Stat(root); err != nil {
		t.Fatal("Provisioned pinned installed package required", err)
	}
	t.Setenv("NUCLEI_TEMPLATES_DIR", root)
	for _, mode := range []string{"response-policy", "http-methods", "denied-methods", "package-mismatch"} {
		t.Run(mode, func(t *testing.T) {
			var mu sync.Mutex
			requests := []string{}
			target := startEngagementScanTarget(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				mu.Lock()
				requests = append(requests, r.Method+" "+r.URL.Path)
				mu.Unlock()
				w.Header().Set("Content-Security-Policy", "script-src *; object-src *")
				w.Header().Set("Allow", "GET, TRACE, OPTIONS")
				if r.Method == "TRACE" {
					fmt.Fprint(w, "TRACE / HTTP/1.1\r\n\r\n")
					return
				}
				fmt.Fprint(w, "Owned informational scanner fixture")
			}))
			configure := func(root string) {
				if mode == "package-mismatch" {
					installMismatchedPreset(t, root)
				}
			}
			h := startConfiguredFindingsHarness(t, nil, configure)
			pool, err := pgxpool.New(h.ctx, h.databaseURL)
			if err != nil {
				t.Fatal(err)
			}
			defer pool.Close()
			sh := &scanProcessHarness{ctx: h.ctx, client: h.client, baseURL: h.baseURL, pool: pool, server: h.server, runtime: h.runtimeProcess}
			project := createProjectResource(t, h.client, h.baseURL)
			parsed, err := url.Parse(target.URL)
			if err != nil {
				t.Fatal(err)
			}
			methods := []string{"GET", "TRACE", "OPTIONS"}
			if mode == "denied-methods" {
				methods = []string{"GET"}
			}
			engagement := uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "fixture", "engagement", "application/vnd.contractor.engagement+json", mustBasicJSON(t, map[string]any{"schema": "contractor.engagement.v1", "egress": map[string]any{"routes": []any{map[string]any{"origin": target.URL, "methods": methods, "pathPrefixes": []string{"/"}, "addressRanges": []string{parsed.Hostname() + "/32"}}}, "exclusions": []any{}}, "identities": []any{map[string]any{"id": "anonymous", "kind": "anonymous", "origins": []string{target.URL}}}}))
			profile := "web-nuclei-http-methods"
			inputs := map[string]artifactRef{"engagement": engagement}
			parameters := map[string]string{}
			if mode == "response-policy" {
				profile = "openapi-nuclei-response-policy"
				doc := map[string]any{"openapi": "3.0.3", "info": map[string]string{"title": "Owned scanner fixture", "version": "1"}, "servers": []any{map[string]string{"url": target.URL}}, "paths": map[string]any{"/probe": map[string]any{"get": map[string]any{"responses": map[string]any{"200": map[string]string{"description": "fixture"}}}}}}
				inputs["openapi"] = uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "fixture", "openapi", "application/json", mustBasicJSON(t, doc))
				parameters = map[string]string{"server": target.URL, "operations": "[\"#/paths/~1probe/get\"]"}
			} else {
				inputs["target"] = uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "fixture", "target", "application/json", mustBasicJSON(t, map[string]string{"schema": "contractor.audit.web-target.v1", "url": target.URL + "/"}))
			}
			if mode == "package-mismatch" {
				profile = "preset-pin-mismatch"
			}
			draft, _ := basicAuditRequest(t, h, http.MethodPost, "/v1/projects/"+project.ProjectID+"/audits", map[string]any{"profile": map[string]string{"name": profile, "version": "1"}, "inputs": inputs, "parameters": parameters}, "preset-draft", 0, http.StatusCreated)
			id := draft["auditId"].(string)
			basicAuditRequest(t, h, http.MethodPost, "/v1/audits/"+id+"/start", nil, "preset-start", uint64(draft["revision"].(float64)), http.StatusOK)
			for basicAuditGet(t, h, id)["state"] != "completed" {
				basicPoll(t, h)
			}
			var page struct {
				Items []basicTask `json:"items"`
			}
			auditProgramGET(t, h.client, h.baseURL+"/v1/audits/"+id+"/tasks?limit=64", &page)
			wantTasks := 1
			if mode == "response-policy" {
				wantTasks = 2
			}
			if len(page.Items) != wantTasks {
				t.Fatal("Unexpected task plan", page)
			}
			var task basicTask
			for _, v := range page.Items {
				if v.Document.Workflow == "scan" {
					task = v
				}
			}
			if task.LastExecution == nil || task.State != "settled" {
				t.Fatal("Scanner task not settled", task)
			}
			var runID string
			if err = pool.QueryRow(h.ctx, `SELECT run_id FROM audit_executions WHERE execution_id=$1`, *task.LastExecution).Scan(&runID); err != nil {
				t.Fatal(err)
			}
			negative := mode == "denied-methods" || mode == "package-mismatch"
			if negative {
				history, err := plannersession.ReadAuditScanHistory(h.ctx, runstore.NewPostgresStore(pool, artifactpgtest.NewStorage()), runID)
				if err != nil {
					t.Fatal(err)
				}
				codes := []string{}
				for _, attempt := range history {
					for _, job := range attempt.State.Jobs {
						codes = append(codes, job.Code)
						if job.Report != nil {
							var report scanProcessReport
							if err := json.Unmarshal(sourceScanArtifact(t, sh, runID, *job.Report), &report); err != nil {
								t.Fatal(err)
							}
							codes = append(codes, fmt.Sprint(report.Observation["errorCode"]))
						}
					}
				}
				wanted := "scan_target_denied"
				if mode == "package-mismatch" {
					wanted = "nuclei_package_mismatch"
				}
				if !strings.Contains(strings.Join(codes, ","), wanted) || task.GapCode == nil {
					t.Fatal("Native failure not retained", codes, task)
				}
			} else {
				var report retainedWebScanReport
				if err = json.Unmarshal(commonScanArtifact(t, sh, id, task), &report); err != nil || !report.ExecutionCompleted || task.GapCode != nil {
					t.Fatal("Scan incomplete", report, task, err)
				}
				found := false
				for _, a := range report.Artifacts {
					if a.Kind != "scanner-report" {
						continue
					}
					var raw scanProcessReport
					if err = json.Unmarshal(sourceScanArtifact(t, sh, runID, a.Ref), &raw); err != nil {
						t.Fatal(err)
					}
					want := float64(2)
					if mode == "response-policy" {
						want = 3
					}
					if raw.Observation["actualPackageDigest"] != pin || raw.Observation["selectedTemplateCount"] != want {
						t.Fatal("Pin/selection lost", raw.Observation)
					}
					summary, ok := raw.Observation["findingSummary"].(map[string]any)
					skipped, _ := summary["skipped"].(map[string]any)
					count, _ := skipped["informational"].(float64)
					if !ok || summary["complete"] != true || summary["candidateCount"] != float64(0) || count < 1 {
						t.Fatal("Native informational observations missing", raw.Observation)
					}
					found = true
				}
				if !found {
					t.Fatal("No retained native scanner report")
				}
			}
			status := sh.terminal(t, runID, map[bool]string{true: "failed", false: "succeeded"}[negative])
			scanObserved := false
			for _, a := range status.Attempts {
				if a.Stage != "scan" {
					continue
				}
				scanObserved = true
				if a.Metrics == nil || !a.Metrics.ReportsComplete || a.Metrics.ModelCalls != 0 {
					t.Fatal("Model-free metrics lost", a.Metrics)
				}
			}
			if !scanObserved {
				t.Fatal("No actual scan Stage")
			}
			if len(scannerFindingPage(t, sh, project.ProjectID)) != 0 {
				t.Fatal("Informational observations became Findings")
			}
			mu.Lock()
			actual := append([]string(nil), requests...)
			mu.Unlock()
			if negative && len(actual) != 0 {
				t.Fatal("Unverified/denied requests reached target", actual)
			}
			if !negative && len(actual) == 0 {
				t.Fatal("No actual target traffic")
			}
			for _, r := range actual {
				if mode == "response-policy" && r != "GET /probe" {
					t.Fatal("Operation scope widened", actual)
				}
				if mode == "http-methods" && r != "TRACE /" && r != "OPTIONS /" {
					t.Fatal("Method scope widened", actual)
				}
			}
			if len(h.gateway.Failures()) > 0 || h.gateway.CompletedStages() != 0 {
				t.Fatal("Unexpected model call", h.gateway.Failures())
			}
		})
	}
}

func installMismatchedPreset(t *testing.T, root string) {
	t.Helper()
	for _, c := range []struct{ source, dest, kind string }{{"agent-templates/audit_web_nuclei_scan.yaml", "agent-templates/preset_pin_mismatch.yaml", "template"}, {"workflows/audit_web_nuclei_scan.yaml", "workflows/preset_pin_mismatch.yaml", "workflow"}, {"audit-profiles/web_nuclei_http_methods.yaml", "audit-profiles/preset_pin_mismatch.yaml", "profile"}} {
		raw, err := os.ReadFile(filepath.Join(root, c.source))
		if err != nil {
			t.Fatal(err)
		}
		var doc map[string]any
		if err = yaml.Unmarshal(raw, &doc); err != nil {
			t.Fatal(err)
		}
		doc["metadata"].(map[string]any)["name"] = "preset-pin-mismatch"
		doc["metadata"].(map[string]any)["version"] = "1"
		spec := doc["spec"].(map[string]any)
		switch c.kind {
		case "template":
			spec["execution"].(map[string]any)["arguments"].(map[string]any)["templates_digest"] = map[string]any{"source": "literal", "value": "sha256:" + strings.Repeat("a", 64)}
		case "workflow":
			spec["stages"].(map[string]any)["scan"].(map[string]any)["agents"].(map[string]any)["scanner"].(map[string]any)["template"] = "preset-pin-mismatch@1"
		case "profile":
			spec["workflows"].(map[string]any)["scan"].(map[string]any)["ref"] = "preset-pin-mismatch@1"
		}
		if err = os.WriteFile(filepath.Join(root, c.dest), mustBasicJSON(t, doc), 0600); err != nil {
			t.Fatal(err)
		}
	}
}
