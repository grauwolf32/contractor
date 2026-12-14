//go:build e2e

package e2e

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"reflect"
	"strings"
	"sync"
	"testing"

	pb "github.com/grauwolf32/contractor/api/v1alpha1/runtimepb"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/jackc/pgx/v5/pgxpool"
)

// Select the locked successor through the public API, with real Finding intake
// and the real ADK continuation rather than a replacement publisher.
func TestFactResponseRecoveryAcrossProcesses(t *testing.T) {
	for _, mode := range []string{"zero", "empty", "length", "replay", "exhausted", "quota", "cancelled"} {
		t.Run(mode, func(t *testing.T) {
			var h *findingsHarness
			blocked := make(chan (<-chan struct{}), 1)
			stage := domainGatewayStage{name: "facts/recovery", tools: []string{"fact", "read_artifact", "write_text_artifact"}}
			stage.steps = append(stage.steps, toolGatewayStep("read_artifact", stageReadArguments("memories", nil)))
			publish := func(index int) domainGatewayStep {
				return toolGatewayStep("fact", fixedArguments(map[string]any{
					"title": fmt.Sprintf("Reported observation %d", index), "description": "Attributed observation, not independently verified", "memory_name": "technology",
				}))
			}
			wantFacts := 0
			if mode != "zero" {
				wantFacts = 3
				for i := range wantFacts {
					stage.steps = append(stage.steps, publish(i))
				}
				reject := domainGatewayStep{}
				if mode == "length" {
					// Even syntactically complete arguments in a truncated reply
					// cannot publish a fourth observation.
					reject = publish(99)
					reject.finishReason = "length"
				}
				if mode == "cancelled" {
					reject.validate = func(map[string]any) error {
						blocked <- h.gateway.blockNextRequestLocked()
						return nil
					}
				}
				stage.steps = append(stage.steps, reject)
			}
			if mode == "exhausted" {
				stage.steps = append(stage.steps, domainGatewayStep{})
			} else {
				if mode == "replay" {
					// Same mutation after two intervening publications.
					stage.steps = append(stage.steps, publish(0))
				}
				if mode == "quota" {
					wantFacts = 8
					for i := 3; i < 9; i++ {
						stage.steps = append(stage.steps, publish(i))
					}
				}
				stage.steps = append(stage.steps,
					toolGatewayStep("write_text_artifact", func(request map[string]any) (map[string]any, error) {
						accepted := 0
						responses := findingsToolResponses(request, "fact")
						for _, result := range responses {
							if result["finding_id"] != nil {
								accepted++
							}
						}
						if mode == "replay" {
							if len(responses) != wantFacts+1 {
								return nil, fmt.Errorf("unexpected fact response count %d", len(responses))
							}
							failure, _ := responses[wantFacts]["error"].(map[string]any)
							if failure["code"] != "tool_call_not_executed" {
								return nil, errors.New("duplicate was not blocked at tool admission")
							}
						}
						if accepted != wantFacts {
							body, _ := json.Marshal(responses)
							return nil, fmt.Errorf("accepted %d facts, want %d: %s", accepted, wantFacts, body)
						}
						if mode == "quota" {
							last, _ := json.Marshal(responses[len(responses)-1])
							if len(responses) != 9 || !strings.Contains(string(last), "eight") {
								return nil, fmt.Errorf("ninth call did not retain the quota: %s", last)
							}
						}
						return map[string]any{"name": "report", "text": "Extraction complete; uncertainty retained.", "media_type": "text/markdown"}, nil
					}), finalGatewayStep("Extraction complete", map[string]domainArtifactBinding{"report": {namespace: "facts", name: "report"}}))
			}
			h = startFindingsHarness(t, []domainGatewayStage{stage}, func(prepared *findingsHarness) {
				prepared.gateway.responseCost = "0.001"
				if mode == "empty" {
					var once sync.Once
					prepared.proxyPrivateAPI(func(response *http.Response) error {
						if response.StatusCode == http.StatusOK && response.Request.URL.Path == pb.Artifact_SubmitFinding_FullMethodName {
							lose := false
							once.Do(func() { lose = true })
							if lose {
								return errors.New("fixture drops committed fact acknowledgement")
							}
						}
						return nil
					})
				}
			})
			project := createProjectResource(t, h.client, h.baseURL)
			snapshot := []byte(`{"schemaVersion":"contractor.memory-snapshot/v1","namespace":"writer","notes":[{"name":"technology","content":"A banner reports nginx. Version remains unverified.","description":"Reported technology","tags":[]}]}`)
			snapshot, err := strictjson.Canonical(json.RawMessage(snapshot))
			if err != nil {
				t.Fatal(err)
			}
			source := uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "source", "memories", "application/json", snapshot)
			body, _ := json.Marshal(map[string]any{"workflow": "project-facts-extract@5", "artifacts": map[string]any{"memories": source}})
			run := postProjectRun(t, h.client, h.baseURL, project.ProjectID, "fact-recovery", body, false)
			wanted := "succeeded"
			if mode == "exhausted" {
				wanted = "failed"
			}
			if mode == "cancelled" {
				var requestBlocked <-chan struct{}
				select {
				case requestBlocked = <-blocked:
				case <-h.ctx.Done():
					t.Fatal("recovery was not reached")
				}
				select {
				case <-requestBlocked:
				case <-h.ctx.Done():
					t.Fatal("recovery request did not block")
				}
				basicAuditRequest(t, h, http.MethodPost, "/v1/runs/"+run+"/cancel", map[string]any{"reason": "Cancel fact recovery after three accepted facts"}, "", 0, http.StatusAccepted)
				h.gateway.releaseBlockedRequest()
				wanted = "cancelled"
			}
			status := waitForFindingsRun(t, h, run, wanted)
			receipts := findingsReceipts(t, h, run)
			if len(receipts) != wantFacts {
				t.Fatalf("receipts=%d, want %d", len(receipts), wantFacts)
			}
			for _, receipt := range receipts {
				if receipt.FindingID == nil || *receipt.FindingID != *receipts[0].FindingID || receipt.Origin.InvocationID != receipts[0].Origin.InvocationID || len(receipt.Evidence) != 1 || !reflect.DeepEqual(receipt.Evidence[0].Ref, receipts[0].Evidence[0].Ref) {
					t.Fatal("continuation lost correlation, exact evidence or logical invocation")
				}
			}
			if len(status.Attempts) != 1 || status.Attempts[0].Metrics == nil {
				t.Fatal("recovery changed Stage attempt or lost usage")
			}
			if mode != "cancelled" {
				wantCalls := int64(len(stage.steps))
				if mode != "exhausted" {
					wantCalls++
				} // existing result finalizer
				metrics := status.Attempts[0].Metrics
				if !metrics.ReportsComplete || metrics.ModelCalls != wantCalls || metrics.TotalTokens != 16*wantCalls {
					t.Fatalf("usage=%+v, want %d calls/%d tokens", metrics, wantCalls, 16*wantCalls)
				}
				pool, err := pgxpool.New(h.ctx, h.databaseURL)
				if err != nil {
					t.Fatal(err)
				}
				var owner string
				if err := pool.QueryRow(h.ctx, `SELECT owner_id FROM projects WHERE project_id=$1`, project.ProjectID).Scan(&owner); err != nil {
					pool.Close()
					t.Fatal(err)
				}
				cost, _, _, err := runstore.NewPostgresStore(pool, artifactpgtest.NewStorage()).ReadLLMCost(h.ctx, owner, run)
				pool.Close()
				if err != nil || cost.Calls != fmt.Sprint(wantCalls) || cost.PricedCalls != fmt.Sprint(wantCalls) || cost.KnownAmount() == nil || *cost.KnownAmount() != fmt.Sprintf("0.%03d", wantCalls) {
					t.Fatalf("recovery cost counted incorrectly: %+v %v", cost, err)
				}
				if len(h.gateway.Failures()) != 0 || h.gateway.CompletedStages() != 1 {
					t.Fatal(h.gateway.Failures())
				}
			}
		})
	}
}
