//go:build e2e

package e2e

import (
	"bytes"
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// A real Server and PostgreSQL, without Runtime or model admission. The two
// pinned targets use different namespaces but expose the same result contract.
func TestWorkflowCallAcrossProductionProcesses(t *testing.T) {
	if os.Getenv("CONTRACTOR_TEST_DATABASE_URL") == "" {
		t.Fatal("workflow-call requires PostgreSQL")
	}
	t.Run("paid", testPaidWorkflowCall)
	t.Run("model-free", testModelFreeWorkflowCall)
}
func testModelFreeWorkflowCall(t *testing.T) {
	h := startPlacementStackWithConfiguration(t, func(root string) {
		for _, name := range []string{"caller.yaml", "order-read.yaml", "order-copy.yaml"} {
			raw, err := os.ReadFile(filepath.Join(repoRoot(t), "internal/config/testdata/workflow-call", name))
			if err != nil {
				t.Fatal(err)
			}
			if name == "caller.yaml" {
				// Dispatch the boundary alias in a second Workflow with all eight choices.
				expanded := strings.Replace(string(raw), "name: bounded-call", "name: full-call", 1)
				for _, alias := range []string{"third", "u4", "u5", "u6", "u7", "u8"} {
					expanded = strings.Replace(expanded, "  entryStage:", "    "+alias+": {workflow: order-read@1}\n  entryStage:", 1)
				}
				if err := os.WriteFile(filepath.Join(root, "workflows", "full-call.yaml"), []byte(expanded), 0600); err != nil {
					t.Fatal(err)
				}
			}
			if err := os.WriteFile(filepath.Join(root, "workflows", name), raw, 0600); err != nil {
				t.Fatal(err)
			}
		}
	})
	binary := filepath.Join(t.TempDir(), "contractor")
	runChecked(t, h.root, nil, "go", "build", "-o", binary, "./cmd/contractor")
	cli := runChecked(t, h.root, map[string]string{"CONTRACTOR_API_TOKEN": publicToken}, binary, "--server", h.operations.baseURL, "--output", "json", "workflow", "get", "bounded-call@1")
	if !strings.Contains(cli, "actionGate") || !strings.Contains(cli, "order-copy@1") || !strings.Contains(cli, "tokenBudget") {
		t.Fatal("CLI lost the selector, choices or budget")
	}
	var project projectResourceResponse
	h.decode(t, h.operations.request(http.MethodPost, "/v1/projects", map[string]any{"kind": "project", "name": "Order selection", "description": "Pinned Workflow actions"}, http.StatusCreated, map[string]string{"Idempotency-Key": "workflow-call-project"}), &project)
	for _, tc := range []struct {
		alias, branch, state string
		count                int
	}{
		{"first", "c1_read", "succeeded", 9},
		{"second", "c2_copy", "succeeded", 9},
		{"unknown", "", "failed", 1},
		{"u8", "c8_read", "succeeded", 9},
	} {
		t.Run(tc.alias, func(t *testing.T) {
			data := []byte(`{"kind":"continue","action":"` + tc.alias + `","amount":42}`)
			ref := uploadProjectScopeArtifact(t, h.operations.client, h.operations.baseURL, project.ProjectID, "orders", tc.alias, "application/json", data)
			workflow := "bounded-call@1"
			if tc.alias == "u8" {
				workflow = "full-call@1"
			}
			var restart func(string)
			if tc.alias == "first" {
				restart = holdWorkflowCallAdmission(t, h)
			}
			body, _ := json.Marshal(map[string]any{"workflow": workflow, "parameters": map[string]string{}, "artifacts": map[string]any{"source": ref}})
			run := postProjectRun(t, h.operations.client, h.operations.baseURL, project.ProjectID, tc.alias, body, false)
			if restart != nil {
				restart(run)
			}
			status := h.terminal(t, run, tc.state)
			var cost struct {
				Budget *struct {
					Version   int    `json:"version"`
					Spent     string `json:"spent"`
					Held      int64  `json:"held"`
					Available int64  `json:"available"`
				} `json:"tokenBudget"`
			}
			h.decode(t, h.operations.request(http.MethodGet, "/v1/runs/"+run+"/llm-cost", nil, http.StatusOK, nil), &cost)
			if b := cost.Budget; b == nil || b.Version != 1 || b.Spent != "0" || b.Held != 0 || b.Available != 0 {
				t.Fatalf("unexpected model-free cost: %+v", b)
			}
			stages, err := h.store.ListStageExecutions(h.ctx, run)
			if err != nil || len(stages) != tc.count || len(status.Attempts) != tc.count {
				t.Fatalf("stages=%d attempts=%d err=%v", len(stages), len(status.Attempts), err)
			}
			branches := 0
			for _, st := range stages {
				allocations, err := h.store.ListStageAllocations(h.ctx, st.StageExecutionID)
				if err != nil || len(allocations) != 0 || st.PlannerStartedAt != nil || st.Attempt != 1 {
					t.Fatalf("unexpected execution %s: %v", st.StageName, err)
				}
				if strings.Contains(st.StageName, "_execute_") && !strings.HasSuffix(st.StageName, "_join") {
					if tc.branch == "" || !strings.HasSuffix(st.StageName, tc.branch) {
						t.Fatalf("unselected Stage %s", st.StageName)
					}
					branches++
				}
			}
			if tc.state == "succeeded" {
				output := h.operations.request(http.MethodGet, "/v1/runs/"+run+"/artifacts/outputs/result", nil, http.StatusOK, nil)
				if branches != 2 || !bytes.Equal(output, data) {
					t.Fatalf("branches=%d or wrong joined bytes", branches)
				}
			}
		})
	}
}

// A latch in this test's disposable schema stops admission of the first
// selected Stage. The preceding selection must already have committed.
// No delay determines the point at which the Server is stopped.
func holdWorkflowCallAdmission(t *testing.T, h *placementProcessHarness) func(string) {
	t.Helper()
	_, err := h.pool.Exec(h.ctx, `CREATE TABLE call_latch(key int PRIMARY KEY);
 INSERT INTO call_latch VALUES(1);
 CREATE FUNCTION await_call_release() RETURNS trigger LANGUAGE plpgsql AS $$
 BEGIN
 PERFORM key FROM call_latch WHERE key=1 FOR UPDATE;
 RETURN NEW;
 END; $$;
 CREATE TRIGGER hold_call BEFORE UPDATE OF admitted_at ON stage_executions
 FOR EACH ROW WHEN(NEW.stage_name='r1_execute_c1_read') EXECUTE FUNCTION await_call_release()`)
	if err != nil {
		t.Fatal(err)
	}
	latch, err := h.pool.Begin(h.ctx)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = latch.Rollback(h.ctx) })
	if _, err = latch.Exec(h.ctx, "SELECT key FROM call_latch FOR UPDATE"); err != nil {
		t.Fatal(err)
	}
	return func(id string) {
		for {
			steps, err := h.store.ListStageExecutions(h.ctx, id)
			if err != nil {
				t.Fatal(err)
			}
			if len(steps) >= 2 {
				if len(steps) != 2 || steps[1].StageName != "r1_execute_c1_read" || steps[1].AdmittedAt != nil {
					t.Fatal("expected only the first selected call to be waiting")
				}
				break
			}
			select {
			case <-h.ctx.Done():
				t.Fatal("choice never committed")
			case <-time.After(25 * time.Millisecond):
			}
		}
		h.server.stop(t)
		if err := latch.Commit(h.ctx); err != nil {
			t.Fatal(err)
		}
		h.startServer()
	}
}

// Each paid turn makes two scripted calls and one result finalization,
// 16 provider tokens each. The
// terminal copy has to publish at exactly zero remaining tokens.
func testPaidWorkflowCall(t *testing.T) {
	const payload = `{"kind":"go","action":"first","amount":42}`
	var scripts []domainGatewayStage
	for _, namespace := range []string{"r1_execute_c1_producer", "r2_execute_c1_producer", "r1_execute_c1_producer"} {
		scripts = append(scripts, domainGatewayStage{name: namespace, tools: []string{"write_text_artifact"}, steps: []domainGatewayStep{
			toolGatewayStep("write_text_artifact", fixedArguments(map[string]any{"name": "copied", "media_type": "application/json", "text": payload})),
			finalGatewayStep("Amount verified", map[string]domainArtifactBinding{"copied": {namespace: namespace, name: "copied"}}),
		}})
	}
	h := startConfiguredFindingsHarness(t, scripts, func(root string) {
		read := func(name string) string {
			b, err := os.ReadFile(filepath.Join(repoRoot(t), name))
			if err != nil {
				t.Fatal(err)
			}
			return string(b)
		}
		write := func(name, content string) {
			if err := os.WriteFile(filepath.Join(root, name), []byte(content), 0600); err != nil {
				t.Fatal(err)
			}
		}
		const fixture = "tests/e2e/testdata/research-cycle/"
		const calls = "internal/config/testdata/workflow-call/"
		write("agent-templates/research_producer.yaml", read(fixture+"producer.yaml"))
		write("instructions/research-fixture.md", "Return the original order as JSON in the required result.")
		write("workflows/order-verify.yaml", read(fixture+"paid-order.yaml"))
		write("workflows/order-copy.yaml", read(calls+"order-copy.yaml"))
		parent := strings.Replace(read(calls+"caller.yaml"), "order-read@1", "order-verify@1", 1)
		parent = strings.Replace(parent, "maxTotalTokens: 0, verificationReserve: 0", "maxTotalTokens: 96, verificationReserve: 48", 1)
		// A second immutable pair intentionally omits the finalizer cost
		// from its grant. Accounting must retain the overrun and prevent turn two.
		under := strings.Replace(parent, "name: bounded-call", "name: under-call", 1)
		under = strings.Replace(under, "order-verify@1", "order-verify@2", 1)
		write("workflows/under-call.yaml", under)
		short := strings.Replace(read(fixture+"paid-order.yaml"), `version: "1"`, `version: "2"`, 1)
		write("workflows/under-verify.yaml", strings.Replace(short, "producer: 48", "producer: 32", 1))
		write("workflows/caller.yaml", parent)
	})
	src := uploadProjectArtifact(t, h.client, h.baseURL, "order", "application/json", []byte(payload))
	run := createWorkflowRun(t, h.client, h.baseURL, "bounded-call@1", "paid-order", src)
	status := waitForFindingsRun(t, h, run, "succeeded")
	if len(status.Attempts) != 9 || h.gateway.Calls() != 6 || h.gateway.CompletedStages() != 2 {
		t.Fatalf("attempts=%d calls=%d stages=%d", len(status.Attempts), h.gateway.Calls(), h.gateway.CompletedStages())
	}
	var cost struct {
		Budget *struct {
			Spent              string `json:"spent"`
			Held, Available    int64
			Uncertain, Overrun bool
		} `json:"tokenBudget"`
	}
	if err := auditProgramTryGET(h.ctx, h.client, h.baseURL+"/v1/runs/"+run+"/llm-cost", &cost); err != nil {
		t.Fatal(err)
	}
	if b := cost.Budget; b == nil || b.Spent != "96" || b.Held != 0 || b.Available != 0 || b.Uncertain || b.Overrun {
		t.Fatalf("wrong paid balance: %+v", b)
	}
	out, kind := download(t, h.client, h.baseURL+"/v1/runs/"+run+"/artifacts/outputs/result")
	if string(out) != payload || !strings.HasPrefix(kind, "application/json") {
		t.Fatal("model-free exit lost the paid result")
	}
	short := createWorkflowRun(t, h.client, h.baseURL, "under-call@1", "short-order", src)
	status = waitForFindingsRun(t, h, short, "failed")
	if h.gateway.Calls() != 9 || len(status.Attempts) != 6 || !bytes.Contains(status.Attempts[5].Termination, []byte("run_token_limit")) {
		t.Fatalf("unfenced overrun, calls=%d steps=%d", h.gateway.Calls(), len(status.Attempts))
	}
	cost.Budget = nil
	if err := auditProgramTryGET(h.ctx, h.client, h.baseURL+"/v1/runs/"+short+"/llm-cost", &cost); err != nil {
		t.Fatal(err)
	}
	if b := cost.Budget; b == nil || b.Spent != "48" || b.Held != 0 || b.Available != 0 || !b.Overrun {
		t.Fatalf("overrun lost: %+v", b)
	}
}
