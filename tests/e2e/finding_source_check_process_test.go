//go:build e2e

package e2e

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	pb "github.com/grauwolf32/contractor/api/v1alpha1/runtimepb"
	"github.com/grauwolf32/contractor/internal/auditdomain"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/auditcontract"
	"github.com/jackc/pgx/v5/pgxpool"
)

func TestFindingSourceValidationAndRetestAcrossProcesses(t *testing.T) {
	testFindingSourceChecks(t, false)
}

func TestFindingSourceDiscoveryRetestAcrossProcesses(t *testing.T) {
	testFindingSourceChecks(t, true)
}

func testFindingSourceChecks(t *testing.T, discovery bool) {
	var h *findingsHarness
	var findingPath string
	var editOnce sync.Once
	editFinding := func() {
		editOnce.Do(func() {
			basicAuditRequest(t, h, http.MethodPatch, findingPath, map[string]any{"verdict": "true_positive", "severity": "high", "rationale": "Independent assessment"}, "source-analyst", 1, http.StatusOK)
		})
	}
	seed := locatedFindingProducer()
	stages := []domainGatewayStage{seed}
	target := ""
	if !discovery {
		target = startFindingValidationTarget(t)
		stages = append(stages, findingRetestStage(target, "vulnerable", false), findingSourceCheckStage("supported", false, editFinding))
	}
	for _, outcome := range []string{"refuted", "supported", "inconclusive", "missing-path", "cancelled"} {
		stages = append(stages, findingSourceCheckStage(outcome, true, editFinding))
	}
	accepted, release := make(chan struct{}), make(chan struct{})
	var releaseOnce, lostOnce sync.Once
	defer releaseOnce.Do(func() { close(release) })
	var evidenceCalls, judgmentCalls atomic.Int32
	evidenceBeforeCancel, judgmentToLose := int32(4), int32(1)
	if !discovery {
		evidenceBeforeCancel, judgmentToLose = 6, 2
	}
	h = startFindingsHarness(t, stages, func(h *findingsHarness) {
		h.proxyPrivateAPI(func(response *http.Response) error {
			if response.StatusCode != http.StatusOK {
				return nil
			}
			if response.Request.URL.Path == pb.Allocation_SubmitAuditJudgments_FullMethodName && judgmentCalls.Add(1) == judgmentToLose {
				lose := false
				lostOnce.Do(func() { lose = true })
				if lose {
					return errors.New("drop committed source judgment acknowledgement")
				}
			}
			if response.Request.URL.Path == pb.Allocation_SubmitAuditEvidence_FullMethodName && evidenceCalls.Add(1) == evidenceBeforeCancel {
				close(accepted)
				select {
				case <-release:
				case <-response.Request.Context().Done():
					return response.Request.Context().Err()
				}
			}
			return nil
		})
	})
	project := createProjectResource(t, h.client, h.baseURL)
	upload := func(name, media string, data []byte) contracts.ArtifactRef {
		ref := uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "sources", name, media, data)
		return contracts.ArtifactRef{Namespace: ref.Namespace, Name: ref.Name, Revision: ref.Revision}
	}
	original := upload("original", "application/zip", auditProgramZip(t, map[string][]byte{"app.py": []byte(findingsSource)}))
	fixedCode := strings.Replace(findingsSource, `query = "SELECT * FROM items WHERE id = '" + item_id + "'"`, `query = "SELECT * FROM items WHERE id = ?"`, 1)
	fixedCode = strings.Replace(fixedCode, "database.execute(query)", "database.execute(query, (item_id,))", 1)
	fixed := upload("fixed", "application/zip", auditProgramZip(t, map[string][]byte{"app.py": []byte(fixedCode)}))
	missing := upload("missing-path", "application/zip", auditProgramZip(t, map[string][]byte{"other.py": []byte("pass\n")}))
	malformed := upload("malformed", "application/zip", []byte("invalid ZIP"))
	wrongMedia := upload("text", "text/plain", []byte(findingsSource))
	foreignProject := createProjectResource(t, h.client, h.baseURL, "foreign-source-project")
	if foreignProject.ProjectID == project.ProjectID {
		t.Fatal("foreign source fixture replayed the primary Project")
	}
	foreignRef := uploadProjectScopeArtifact(t, h.client, h.baseURL, foreignProject.ProjectID, "sources", "foreign", "application/zip", auditProgramZip(t, map[string][]byte{"app.py": []byte(findingsSource)}))
	foreign := contracts.ArtifactRef{Namespace: foreignRef.Namespace, Name: foreignRef.Name, Revision: foreignRef.Revision}
	body, _ := json.Marshal(map[string]any{"workflow": "source-findings-review@1", "artifacts": map[string]contracts.ArtifactRef{"source": original}})
	seedRun := postProjectRun(t, h.client, h.baseURL, project.ProjectID, "source-discovery", body, false)
	waitForFindingsRun(t, h, seedRun, "succeeded")
	receipts := findingsReceipts(t, h, seedRun)
	if len(receipts) != 1 || receipts[0].FindingID == nil || receipts[0].ProjectProposal == nil {
		t.Fatal("missing retained discovery")
	}
	receipt := receipts[0]
	check := contracts.FindingCheck{FindingID: *receipt.FindingID, ReceiptID: receipt.ReceiptID, Revision: 1, Assertion: receipt.Document.Title, Source: &original}
	findingPath = "/v1/projects/" + project.ProjectID + "/findings/" + check.FindingID
	route := "/v1/projects/" + project.ProjectID + "/runs"
	launch := func(t *testing.T, selection contracts.FindingCheck, retest bool, key string, status int) string {
		method := "validation"
		if retest {
			method = "retest"
		}
		value, _ := basicAuditRequest(t, h, http.MethodPost, route, map[string]any{"workflow": "finding-source-" + method + "@1", "findingCheck": selection}, key, 0, status)
		if status == http.StatusAccepted {
			return value["runId"].(string)
		}
		return ""
	}
	t.Run("admission", func(t *testing.T) {
		for _, test := range []struct {
			name   string
			edit   func(*contracts.FindingCheck)
			status int
		}{
			{"inexact-source", func(v *contracts.FindingCheck) { v.Source.Revision = nil }, 400},
			{"wrong-media", func(v *contracts.FindingCheck) { v.Source = &wrongMedia }, 400},
			{"missing-source", func(v *contracts.FindingCheck) { v.Source.Name = "unavailable" }, 404},
			{"foreign-source", func(v *contracts.FindingCheck) { v.Source = &foreign }, 404},
			{"stale-finding", func(v *contracts.FindingCheck) { v.Revision++ }, 409},
			{"foreign-baseline", func(v *contracts.FindingCheck) { v.Baseline = &fixed }, 404},
		} {
			t.Run(test.name, func(t *testing.T) {
				selection := check.Clone()
				test.edit(&selection)
				launch(t, selection, selection.Baseline != nil, test.name, test.status)
			})
		}
		basicAuditRequest(t, h, http.MethodPost, route, map[string]any{"workflow": "finding-source-validation@1", "findingCheck": check, "parameters": map[string]string{"target": "http://other.invalid"}}, "source-target-override", 0, http.StatusBadRequest)
	})
	var httpRun, httpBaseline, baselineRun string
	if discovery {
		check.Baseline = &receipt.ProjectProposal.Ref
		changed := check.Clone()
		changed.Assertion += " changed"
		launch(t, changed, true, "changed-discovery-assertion", http.StatusBadRequest)
	} else {
		project = updateProjectTarget(t, h.client, h.baseURL, project.ProjectID, project.Revision, map[string]any{"url": target}, http.StatusOK)
		httpCheck := check.Clone()
		httpCheck.Source = nil
		value, _ := basicAuditRequest(t, h, http.MethodPost, route, map[string]any{"workflow": "finding-http-validation@1", "findingCheck": httpCheck}, "http-validation", 0, http.StatusAccepted)
		httpRun = value["runId"].(string)
		waitForFindingsRun(t, h, httpRun, "succeeded")
		httpRef := findingRetestResult(t, h, project.ProjectID, check.ReceiptID, httpRun, "supported")
		httpBaseline = httpRef.Name
		mixed := check.Clone()
		mixed.Baseline = &httpRef
		launch(t, mixed, true, "http-is-not-source-baseline", http.StatusBadRequest)
		project = updateProjectTarget(t, h.client, h.baseURL, project.ProjectID, project.Revision, nil, http.StatusOK)
		baselineRun = launch(t, check, false, "source-validation", http.StatusAccepted)
		waitForFindingsRun(t, h, baselineRun, "succeeded")
		baseline := findingRetestResult(t, h, project.ProjectID, check.ReceiptID, baselineRun, "supported")
		assertFindingSourceProof(t, h, project.ProjectID, baseline, original, findingsSource)
		check.Baseline = &baseline
		deleteASVSBacktraceRun(t, h.ctx, h.client, h.baseURL, baselineRun)
	}
	deleteASVSBacktraceRun(t, h.ctx, h.client, h.baseURL, seedRun)
	if !discovery {
		check.Revision = 2
	}
	for _, outcome := range []string{"refuted", "supported", "inconclusive", "missing-path", "malformed", "cancelled"} {
		t.Run(outcome, func(t *testing.T) {
			selection, code := check.Clone(), findingsSource
			var ack contracts.ArtifactRef
			if outcome == "refuted" {
				selection.Source, code = &fixed, fixedCode
			} else if outcome == "missing-path" {
				selection.Source = &missing
			} else if outcome == "malformed" {
				selection.Source = &malformed
			}
			run := launch(t, selection, true, "source-"+outcome, http.StatusAccepted)
			if outcome == "malformed" {
				// Preparation rejects the ZIP before a model request or result.
				waitForFindingsRun(t, h, run, "failed")
			} else if outcome == "cancelled" {
				select {
				case <-accepted:
				case <-h.ctx.Done():
					t.Fatal("source evidence was not acknowledged")
				}
				basicAuditRequest(t, h, http.MethodPost, "/v1/runs/"+run+"/cancel", map[string]any{"reason": "Cancel after source evidence acknowledgement"}, "", 0, http.StatusAccepted)
				releaseOnce.Do(func() { close(release) })
				waitForFindingsRun(t, h, run, "cancelled")
			} else {
				waitForFindingsRun(t, h, run, "succeeded")
				verdict := outcome
				if outcome == "missing-path" {
					verdict = "inconclusive"
				}
				ack = findingRetestResult(t, h, project.ProjectID, check.ReceiptID, run, verdict)
				if outcome != "missing-path" {
					assertFindingSourceProof(t, h, project.ProjectID, ack, *selection.Source, code)
				}
				if outcome == "refuted" {
					// Repeat the exact retained v3 executor after its producer is purged.
					check.Baseline = &ack
					check.Revision = 2
				}
			}
			if len(findingsReceipts(t, h, run)) != 0 {
				t.Fatal("source check created another Finding")
			}
			if outcome == "supported" {
				replay := launch(t, selection, true, "source-"+outcome, http.StatusAccepted)
				if replay != run {
					t.Fatal("replay re-executed the source check")
				}
				conflict := selection.Clone()
				conflict.Source = &fixed
				launch(t, conflict, true, "source-"+outcome, http.StatusConflict)
			}
			deleteASVSBacktraceRun(t, h.ctx, h.client, h.baseURL, run)
			if outcome == "refuted" || outcome == "supported" || outcome == "inconclusive" {
				assertFindingSourceProof(t, h, project.ProjectID, ack, *selection.Source, code)
			}
		})
	}
	pool, err := pgxpool.New(h.ctx, h.databaseURL)
	if err != nil {
		t.Fatal(err)
	}
	defer pool.Close()
	var private, launches, judgments, evidence int
	if err = pool.QueryRow(h.ctx, `
SELECT (SELECT count(*) FROM artifact_binding_revisions WHERE scope_kind='project' AND scope_id=$1
            AND (namespace='finding-history' OR namespace LIKE 'audit-%')),
       count(*) FILTER(WHERE kind IN ('validation','retest')),
       count(*) FILTER(WHERE kind='judgment'),count(*) FILTER(WHERE kind='evidence')
FROM finding_source_history WHERE project_id=$1 AND receipt_id=$2`, project.ProjectID, receipt.ReceiptID).Scan(&private, &launches, &judgments, &evidence); err != nil {
		t.Fatal(err)
	}
	if private != 0 || launches < 3 || judgments < 3 || evidence < 3 {
		t.Fatalf("after producer deletion: private revisions=%d launches=%d judgments=%d evidence=%d", private, launches, judgments, evidence)
	}
	if discovery {
		// Fault injection removes only the test-owned protected provenance binding.
		name := auditdomain.FindingSourceHistoryName(check.ReceiptID, "source-discovery", seedRun)
		tx, err := pool.Begin(h.ctx)
		if err != nil {
			t.Fatal(err)
		}
		defer tx.Rollback(h.ctx)
		if _, err = tx.Exec(h.ctx, `ALTER TABLE finding_source_history DISABLE TRIGGER finding_history_project_purge`); err != nil {
			t.Fatal(err)
		}
		deleted, err := tx.Exec(h.ctx, `DELETE FROM finding_source_history WHERE project_id=$1 AND history_id=$2`, project.ProjectID, name)
		if err != nil || deleted.RowsAffected() != 1 {
			t.Fatalf("remove discovery provenance: %v %v", deleted, err)
		}
		if _, err = tx.Exec(h.ctx, `ALTER TABLE finding_source_history ENABLE TRIGGER finding_history_project_purge`); err != nil {
			t.Fatal(err)
		}
		if err = tx.Commit(h.ctx); err != nil {
			t.Fatal(err)
		}
		check.Baseline = &receipt.ProjectProposal.Ref
		launch(t, check, true, "missing-discovery-provenance", http.StatusBadRequest)
	} else {
		if stats, _ := download(t, h.client, target+"/stats"); strings.TrimSpace(string(stats)) != "2" {
			t.Fatalf("source analysis sent target traffic: %s", stats)
		}
		if findingRetestResult(t, h, project.ProjectID, check.ReceiptID, httpRun, "supported").Name != httpBaseline {
			t.Fatal("source result invalidated retained HTTP reproduction")
		}
	}
	current, _ := basicAuditRequest(t, h, http.MethodGet, findingPath, nil, "", 0, http.StatusOK)
	if current["revision"] != float64(2) || current["rationale"] != "Independent assessment" || len(h.gateway.Failures()) != 0 {
		t.Fatalf("assessment changed or source method failed: %v %v", current, h.gateway.Failures())
	}
}

func findingSourceCheckStage(outcome string, retest bool, beforeJudgment func()) domainGatewayStage {
	conditions := []string{"Selected exact archive and inspected app.py path; live deployment correspondence unknown"}
	limitations := []string{"Source-only analysis does not establish live deployment identity or remediation"}
	verdict := outcome
	if outcome == "missing-path" {
		verdict = "inconclusive"
	} else if outcome == "cancelled" {
		verdict = "supported"
	}
	steps := []domainGatewayStep{toolGatewayStep("read_audit_task", fixedArguments(nil))}
	if retest {
		steps = append(steps, toolGatewayStep("read_artifact", fixedArguments(map[string]any{"namespace": "inputs", "name": "baseline"})))
	}
	steps = append(steps, toolGatewayStep("read_source", fixedArguments(map[string]any{"path": "app.py", "start_line": 4, "max_lines": 3})))
	if outcome != "missing-path" {
		steps = append(steps, toolGatewayStep("evidence", func(request map[string]any) (map[string]any, error) {
			reads := findingsToolResponses(request, "read_source")
			if len(reads) != 1 {
				return nil, fmt.Errorf("missing actual source read")
			}
			text, _ := reads[0]["text"].(string)
			if !strings.Contains(text, "def lookup") || strings.Contains(text, "(item_id,)") != (outcome == "refuted") {
				return nil, fmt.Errorf("wrong selected source revision: %s", text)
			}
			return auditResultArguments(map[string]any{"sources": []any{map[string]any{"kind": "code", "file": "app.py", "start_line": 4, "end_line": 6}}, "interpretation": "Inspected actual lookup path and SQL parameter handling", "tested_conditions": conditions, "limitations": limitations})(request)
		}))
	}
	steps = append(steps, toolGatewayStep("submit_result", func(request map[string]any) (map[string]any, error) {
		// The first source check keeps its launch pin while the analyst advances the card.
		beforeJudgment()
		if outcome == "missing-path" {
			tool := "read_source"
			responses := findingsToolResponses(request, tool)
			if len(responses) != 1 || responses[0]["error"] == nil {
				return nil, fmt.Errorf("missing actual %s rejection: %v", tool, responses)
			}
		}
		return auditResultArguments(map[string]any{"verdict": verdict, "rationale": "Scoped source conclusion compared with the exact selected baseline; unsupported paths remain inconclusive", "limitations": limitations})(request)
	}), finalGatewayStep("Source check recorded", nil))
	return domainGatewayStage{name: "source-" + outcome, tools: []string{"list_source_files", "read_source", "search_source", "read_audit_task", "evidence", "submit_result", "submit_results", "read_artifact"}, steps: steps}
}

func assertFindingSourceProof(t *testing.T, h *findingsHarness, project string, ack, source contracts.ArtifactRef, code string) {
	t.Helper()
	read := func(ref contracts.ArtifactRef, value any) {
		data, _ := download(t, h.client, fmt.Sprintf("%s/v1/projects/%s/artifacts/%s/%s?revision=%s", h.baseURL, project, ref.Namespace, ref.Name, url.QueryEscape(*ref.Revision)))
		if err := json.Unmarshal(data, value); err != nil {
			t.Fatal(err)
		}
	}
	var result auditcontract.ResultDocument
	read(ack, &result)
	if len(result.Items) != 1 || result.Items[0].Origin.Finding == nil || result.Items[0].Origin.Finding.Source == nil || !result.Items[0].Origin.Finding.Source.SameExact(source) {
		t.Fatalf("wrong current source association: %+v", result)
	}
	original, _ := download(t, h.client, fmt.Sprintf("%s/v1/projects/%s/artifacts/%s/%s?revision=%s", h.baseURL, project, source.Namespace, source.Name, url.QueryEscape(*source.Revision)))
	digest := auditdomain.DigestBytes(original)
	archive, proof := false, false
	{
		evidence := findingCheckRecord(t, h, project, result.Items[0].Origin.Finding.ReceiptID, result.Items[0].Origin.RunID, "evidence")
		var record auditcontract.EvidenceRecord
		read(evidence, &record)
		if record.Validate() != nil {
			t.Fatal("invalid retained source evidence")
		}
		for _, retained := range record.Sources {
			if retained.MediaType == "application/zip" && retained.Digest == digest {
				data, _ := download(t, h.client, fmt.Sprintf("%s/v1/projects/%s/artifacts/%s/%s?revision=%s", h.baseURL, project, retained.Ref.Namespace, retained.Ref.Name, url.QueryEscape(*retained.Ref.Revision)))
				archive = archive || bytes.Equal(original, data)
			}
			if retained.MediaType == "application/json" {
				var document struct {
					Schema string `json:"schema"`
					Text   string `json:"text"`
					Source struct {
						Artifact  contracts.ArtifactRef `json:"artifact"`
						File      string                `json:"file"`
						StartLine int                   `json:"startLine"`
						EndLine   int                   `json:"endLine"`
					} `json:"source"`
				}
				read(retained.Ref, &document)
				selected, err := auditcontract.EvidenceSnapshotRef(document.Source.Artifact)
				linked := false
				for i, saved := range record.Sources {
					linked = linked || saved.MediaType == "application/zip" && saved.Digest == digest && record.SelectedSources[i].Ref.Namespace == selected.Namespace && record.SelectedSources[i].Ref.Name == selected.Name
				}
				proof = proof || err == nil && linked && document.Schema == "contractor.code-evidence.v1" && document.Source.File == "app.py" && document.Source.StartLine == 4 && document.Source.EndLine == 6 && document.Text == strings.Join(strings.Split(code, "\n")[3:6], "\n")+"\n"
			}
		}
	}
	if !archive || !proof || len(result.Items[0].Limitations) == 0 {
		t.Fatalf("exact current archive/code proof or deployment limitation missing: %+v", result)
	}
}
