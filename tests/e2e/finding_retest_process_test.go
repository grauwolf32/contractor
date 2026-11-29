//go:build e2e

package e2e

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	pb "github.com/grauwolf32/contractor/api/v1alpha1/runtimepb"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/auditcontract"
	"github.com/grauwolf32/contractor/internal/findingintake"
)

func TestFindingHTTPRetestAfterFixAcrossProcesses(t *testing.T) {
	root := t.TempDir()
	// Both deployments execute the selected source function; the fixed one binds SQL values.
	targetScript := strings.Replace(findingValidationTarget, "count=0", "count=0\nmode='vulnerable'\nobservations=[]", 1)
	targetScript = strings.Replace(targetScript, "class Handler(BaseHTTPRequestHandler):", `class Handler(BaseHTTPRequestHandler):
 def do_POST(self):
  global mode
  mode=self.path[1:]
  self.send_response(200);self.end_headers();self.wfile.write(mode.encode())`, 1)
	targetScript = strings.Replace(targetScript, `"/stats":body=str(count).encode()`, `"/stats":body=json.dumps(observations).encode()`, 1)
	targetScript = strings.Replace(targetScript, `body=json.dumps(scope["lookup"](unquote(self.path[len("/items/"):])) .fetchall()).encode()`, `value=unquote(self.path[len("/items/"):])
   observations.append({"mode":mode,"cookie":self.headers.get("Cookie","")})
   if mode=="login":status,body=401,b"login unavailable"
   elif mode=="fixed":body=json.dumps(database.execute("SELECT * FROM items WHERE id = ?",(value,)).fetchall()).encode()
   else:body=json.dumps(scope["lookup"](value).fetchall()).encode()`, 1)
	targetScript = strings.Replace(targetScript, `self.send_header("Content-Type","application/json")`, `self.send_header("Set-Cookie","baseline=old; Path=/");self.send_header("Content-Type","application/json")`, 1)
	for name, data := range map[string]string{"app.py": findingsSource, "target.py": targetScript} {
		if err := os.WriteFile(filepath.Join(root, name), []byte(data), 0600); err != nil {
			t.Fatal(err)
		}
	}
	address := freeAddress(t)
	targetURL := "http://" + address
	target := startProcess(t, "Retest target", root, nil, filepath.Join(repoRoot(t), "runtime/.venv/bin/python"), "target.py", address, "app.py")
	waitForHTTP(t, t.Context(), target, &http.Client{}, targetURL+"/health", http.StatusOK)
	stages := []domainGatewayStage{ordinaryFindingsProducerStage("retest-source")}
	for _, mode := range []string{"vulnerable", "fixed", "vulnerable", "login", "cancelled"} {
		stages = append(stages, findingRetestStage(targetURL, mode, len(stages) > 1))
	}
	accepted, release := make(chan struct{}), make(chan struct{})
	var releaseOnce sync.Once
	defer releaseOnce.Do(func() { close(release) })
	var evidenceCalls atomic.Int32
	var lostOnce sync.Once
	h := startFindingsHarness(t, stages, func(h *findingsHarness) {
		h.proxyPrivateAPI(func(response *http.Response) error {
			if response.StatusCode != http.StatusOK {
				return nil
			}
			if response.Request.URL.Path == pb.Allocation_SubmitAuditJudgments_FullMethodName {
				lose := false
				lostOnce.Do(func() { lose = true })
				if lose {
					return errors.New("drop committed baseline result reply")
				}
			}
			if response.Request.URL.Path == pb.Allocation_SubmitAuditEvidence_FullMethodName && evidenceCalls.Add(1) == 5 {
				close(accepted)
				select {
				case <-release:
					return nil
				case <-response.Request.Context().Done():
					return response.Request.Context().Err()
				}
			}
			return nil
		})
	})
	project := createProjectResource(t, h.client, h.baseURL)
	project = updateProjectTarget(t, h.client, h.baseURL, project.ProjectID, project.Revision, map[string]any{"url": targetURL}, http.StatusOK)
	source := uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "sources", "retest-source", "application/zip", auditProgramZip(t, map[string][]byte{"app.py": []byte(findingsSource)}))
	body, _ := json.Marshal(map[string]any{"workflow": "fixture-ordinary-findings@1", "artifacts": map[string]artifactRef{"source": source}})
	seed := postProjectRun(t, h.client, h.baseURL, project.ProjectID, "retest-source", body, false)
	waitForFindingsRun(t, h, seed, "succeeded")
	receipts := findingsReceipts(t, h, seed)
	if len(receipts) != 1 || receipts[0].FindingID == nil {
		t.Fatal("no source Finding")
	}
	check := contracts.FindingCheck{FindingID: *receipts[0].FindingID, ReceiptID: receipts[0].ReceiptID, Revision: 1, Assertion: "GET /items on this explicitly mapped fixture permits SQL boolean manipulation and disclosure of item 2"}
	route := "/v1/projects/" + project.ProjectID + "/runs"
	launch := func(selection contracts.FindingCheck, workflow, key string) string {
		result, _ := basicAuditRequest(t, h, http.MethodPost, route, map[string]any{"workflow": workflow, "findingCheck": selection}, key, 0, http.StatusAccepted)
		return result["runId"].(string)
	}
	baselineRun := launch(check, "finding-http-validation@1", "baseline-validation")
	waitForFindingsRun(t, h, baselineRun, "succeeded")
	baseline := findingRetestResult(t, h, project.ProjectID, check.ReceiptID, baselineRun, "supported")
	deleteASVSBacktraceRun(t, h.ctx, h.client, h.baseURL, baselineRun)
	deleteASVSBacktraceRun(t, h.ctx, h.client, h.baseURL, seed)
	// Explicit selection keeps the original assertion but uses the current analyst revision.
	findingPath := "/v1/projects/" + project.ProjectID + "/findings/" + check.FindingID
	basicAuditRequest(t, h, http.MethodPatch, findingPath, map[string]any{"verdict": "true_positive", "severity": "high", "rationale": "Independent assessment"}, "retest-analyst", 1, http.StatusOK)
	check.Revision = 2
	check.Baseline = &baseline
	invalid := check.Clone()
	invalid.Baseline.Name = "missing"
	basicAuditRequest(t, h, http.MethodPost, route, map[string]any{"workflow": "finding-http-retest@1", "findingCheck": invalid}, "foreign-baseline", 0, http.StatusNotFound)
	invalid = check.Clone()
	invalid.Assertion += " changed"
	basicAuditRequest(t, h, http.MethodPost, route, map[string]any{"workflow": "finding-http-retest@1", "findingCheck": invalid}, "changed-claim", 0, http.StatusBadRequest)
	basicAuditRequest(t, h, http.MethodPost, route, map[string]any{"workflow": "finding-http-validation@1", "findingCheck": check}, "wrong-profile", 0, http.StatusBadRequest)
	basicAuditRequest(t, h, http.MethodPost, route, map[string]any{"workflow": "finding-http-retest@999", "findingCheck": check}, "missing-profile", 0, http.StatusBadRequest)
	runs := []string{}
	var fixedBaseline contracts.ArtifactRef
	for i, mode := range []string{"fixed", "vulnerable", "login", "cancelled"} {
		request, _ := http.NewRequestWithContext(h.ctx, http.MethodPost, targetURL+"/"+mode, nil)
		response := do(t, h.client, request, http.StatusOK)
		response.Body.Close()
		selection := check.Clone()
		if mode == "login" {
			selection.Baseline = &fixedBaseline
		}
		run := launch(selection, "finding-http-retest@1", fmt.Sprintf("retest-%d", i))
		runs = append(runs, run)
		if mode == "cancelled" {
			select {
			case <-accepted:
			case <-h.ctx.Done():
				t.Fatal("missing accepted retest evidence")
			}
			basicAuditRequest(t, h, http.MethodPost, "/v1/runs/"+run+"/cancel", map[string]any{"reason": "Cancel retest after evidence acknowledgement"}, "", 0, http.StatusAccepted)
			releaseOnce.Do(func() { close(release) })
			waitForFindingsRun(t, h, run, "cancelled")
		} else {
			waitForFindingsRun(t, h, run, "succeeded")
			verdict := map[string]string{"fixed": "refuted", "vulnerable": "supported", "login": "inconclusive"}[mode]
			result := findingRetestResult(t, h, project.ProjectID, check.ReceiptID, run, verdict)
			if mode == "fixed" {
				fixedBaseline = result
				deleteASVSBacktraceRun(t, h.ctx, h.client, h.baseURL, run)
				runs = runs[:len(runs)-1]
			}
		}
	}
	// Replay precedes mutable target/profile resolution and retains the exact parent.
	project = updateProjectTarget(t, h.client, h.baseURL, project.ProjectID, project.Revision, nil, http.StatusOK)
	replay, _ := basicAuditRequest(t, h, http.MethodPost, route, map[string]any{"workflow": "finding-http-retest@1", "findingCheck": check}, "retest-1", 0, http.StatusAccepted)
	if replay["runId"] != runs[0] {
		t.Fatal("replay created another Run")
	}
	current, _ := basicAuditRequest(t, h, http.MethodGet, findingPath, nil, "", 0, http.StatusOK)
	if current["revision"] != float64(2) || current["rationale"] != "Independent assessment" {
		t.Fatal("retest changed analyst assessment")
	}
	data, _ := download(t, h.client, targetURL+"/stats")
	var observations []struct {
		Mode   string `json:"mode"`
		Cookie string `json:"cookie"`
	}
	if json.Unmarshal(data, &observations) != nil || len(observations) != 10 {
		t.Fatalf("repeated target work: %s", data)
	}
	for i := 0; i < len(observations); i += 2 {
		if observations[i].Cookie != "" {
			t.Fatal("retest copied an old cookie/session")
		}
	}
	if len(h.gateway.Failures()) != 0 {
		t.Fatal(h.gateway.Failures())
	}
	for _, run := range runs {
		deleteASVSBacktraceRun(t, h.ctx, h.client, h.baseURL, run)
	}
	findingRetestResult(t, h, project.ProjectID, check.ReceiptID, baselineRun, "supported")
}

func findingRetestStage(target, mode string, retest bool) domainGatewayStage {
	verdict := map[string]string{"fixed": "refuted", "vulnerable": "supported", "login": "inconclusive", "cancelled": "supported"}[mode]
	limitations := []string{}
	if mode == "login" {
		limitations = []string{"Current login is unavailable; deployment and role preconditions are unverified"}
	}
	steps := []domainGatewayStep{toolGatewayStep("read_audit_task", fixedArguments(map[string]any{}))}
	if retest {
		steps = append(steps, toolGatewayStep("read_artifact", fixedArguments(map[string]any{"namespace": "inputs", "name": "baseline"})))
	}
	steps = append(steps,
		toolGatewayStep("http_request", fixedArguments(map[string]any{"url": target + "/items/1", "follow_redirects": false})),
		toolGatewayStep("http_request", fixedArguments(map[string]any{"url": target + "/items/" + url.PathEscape("x' OR '1'='1"), "follow_redirects": false})),
		toolGatewayStep("evidence", func(request map[string]any) (map[string]any, error) {
			exchanges := findingsToolResponses(request, "http_request")
			if len(exchanges) != 2 {
				return nil, fmt.Errorf("missing real control/probe")
			}
			sources := []any{}
			for i, exchange := range exchanges {
				text, _ := exchange["body_preview"].(string)
				status := json.Number("200")
				if mode == "login" {
					status = "401"
				}
				if exchange["status"] != status {
					return nil, fmt.Errorf("unexpected HTTP outcome: %v", exchange)
				}
				if mode != "login" && ((!strings.Contains(text, "alpha") && i == 0) || strings.Contains(text, "beta") != (mode != "fixed" && i == 1)) {
					return nil, fmt.Errorf("unexpected deployment probe: %s", text)
				}
				sources = append(sources, map[string]any{"kind": "http", "request_id": exchange["request_id"]})
			}
			return auditResultArguments(map[string]any{"sources": sources, "interpretation": "Exact observed control/probe responses compared with the selected accepted baseline", "tested_conditions": []string{"Explicitly mapped local fixture deployment: " + mode + "; unauthenticated GET /items; control item 1"}, "limitations": limitations})(request)
		}),
		toolGatewayStep("submit_result", auditResultArguments(map[string]any{"verdict": verdict, "rationale": "The new evidence establishes the scoped outcome compared with the exact selected baseline and its stated conditions", "limitations": limitations})),
		finalGatewayStep("Retest recorded", nil),
	)
	return domainGatewayStage{name: "http-" + mode, tools: []string{"read_audit_task", "evidence", "submit_result", "submit_results", "http_request", "http_read_body", "http_history", "http_session_set", "http_session_get", "http_session_clear", "read_artifact"}, steps: steps}
}

func findingRetestResult(t *testing.T, h *findingsHarness, project, receipt, run, verdict string) contracts.ArtifactRef {
	t.Helper()
	ref, link := findingCheckRecord(t, h, project, receipt, run, "judgment")
	result, _ := download(t, h.client, fmt.Sprintf("%s/v1/projects/%s/artifacts/%s/%s?revision=%s", h.baseURL, project, link.Link.Artifact.Ref.Namespace, link.Link.Artifact.Ref.Name, url.QueryEscape(*link.Link.Artifact.Ref.Revision)))
	var document auditcontract.ResultDocument
	if json.Unmarshal(result, &document) != nil || len(document.Items) != 1 || document.Items[0].Verdict == nil || *document.Items[0].Verdict != verdict {
		t.Fatalf("incorrect comparison result: %s", result)
	}
	return ref
}

func findingCheckRecord(t *testing.T, h *findingsHarness, project, receipt, run, kind string) (contracts.ArtifactRef, findingintake.CheckResultLink) {
	t.Helper()
	history, _ := basicAuditRequest(t, h, http.MethodGet, fmt.Sprintf("/v1/projects/%s/finding-sources/%s/history?limit=64", project, receipt), nil, "", 0, http.StatusOK)
	for _, raw := range history["items"].([]any) {
		meta := raw.(map[string]any)["artifact"].(map[string]any)
		data, _ := download(t, h.client, fmt.Sprintf("%s/v1/projects/%s/artifacts/%s/%s?revision=%s", h.baseURL, project, meta["namespace"], meta["name"], url.QueryEscape(meta["revision"].(string))))
		var link findingintake.CheckResultLink
		if json.Unmarshal(data, &link) != nil || link.Kind != kind || link.RunID != run {
			continue
		}
		revision := meta["revision"].(string)
		return contracts.ArtifactRef{Namespace: meta["namespace"].(string), Name: meta["name"].(string), Revision: &revision}, link
	}
	t.Fatalf("no accepted %s record for %s", kind, run)
	return contracts.ArtifactRef{}, findingintake.CheckResultLink{}
}
