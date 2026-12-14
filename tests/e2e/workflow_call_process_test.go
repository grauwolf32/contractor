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
)

// A real Server and PostgreSQL, without Runtime or model admission. The two
// pinned targets use different namespaces but expose the same result contract.
func TestWorkflowCallAcrossProductionProcesses(t *testing.T) {
	if os.Getenv("CONTRACTOR_TEST_DATABASE_URL") == "" {
		t.Fatal("workflow-call requires PostgreSQL")
	}
	h := startPlacementStackWithConfiguration(t, func(root string) {
		for _, name := range []string{"caller.yaml", "order-read.yaml", "order-copy.yaml"} {
			raw, err := os.ReadFile(filepath.Join(repoRoot(t), "internal/config/testdata/workflow-call", name))
			if err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(root, "workflows", name), raw, 0600); err != nil {
				t.Fatal(err)
			}
		}
	})
	var project projectResourceResponse
	h.decode(t, h.operations.request(http.MethodPost, "/v1/projects", map[string]any{"kind": "project", "name": "Order selection", "description": "Pinned Workflow actions"}, http.StatusCreated, map[string]string{"Idempotency-Key": "workflow-call-project"}), &project)
	for _, tc := range []struct {
		alias, branch, state string
		count                int
	}{
		{"first", "c1_read", "succeeded", 9},
		{"second", "c2_copy", "succeeded", 9},
		{"unknown", "", "failed", 1},
	} {
		t.Run(tc.alias, func(t *testing.T) {
			data := []byte(`{"kind":"continue","action":"` + tc.alias + `","amount":42}`)
			ref := uploadProjectScopeArtifact(t, h.operations.client, h.operations.baseURL, project.ProjectID, "orders", tc.alias, "application/json", data)
			body, _ := json.Marshal(map[string]any{"workflow": "bounded-call@1", "parameters": map[string]string{}, "artifacts": map[string]any{"source": ref}})
			run := postProjectRun(t, h.operations.client, h.operations.baseURL, project.ProjectID, tc.alias, body, false)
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
