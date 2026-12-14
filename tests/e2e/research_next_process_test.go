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

// All variants see the same inputs and use the same two free Workflows.
// The latch is held after selection, before admission of the selected branch.
func TestResearchNextAcrossProductionProcesses(t *testing.T) {
	if os.Getenv("CONTRACTOR_TEST_DATABASE_URL") == "" {
		t.Fatal("research-next requires PostgreSQL")
	}
	read := func(name string) []byte {
		raw, err := os.ReadFile(filepath.Join(repoRoot(t), "internal/config/testdata/workflow-call", name))
		if err != nil {
			t.Fatal(err)
		}
		return raw
	}
	policies := []struct{ name, strategy, action, reason string }{
		{"order", "round-robin", "first", "declared_order"},
		{"split", "explore-verify", "first", "phase_cutoff"},
		{"leader", "greedy", "second", "leader"},
		{"random", "epsilon-greedy", "second", "leader"},
		{"fresh", "adaptive", "second", "challenge_leader"},
	}
	h := startPlacementStackWithConfiguration(t, func(root string) {
		write := func(name string, raw []byte) {
			if err := os.WriteFile(filepath.Join(root, "workflows", name), raw, 0600); err != nil {
				t.Fatal(err)
			}
		}
		for _, name := range []string{"order-copy.yaml", "order-read.yaml"} {
			write(name, read(name))
		}
		for _, p := range policies {
			raw := strings.Replace(string(read("research-next.yaml")), "name: research-next", "name: research-"+p.name, 1)
			raw = strings.Replace(raw, "adaptive@1", p.strategy+"@1", 1)
			if p.strategy == "epsilon-greedy" {
				raw = strings.Replace(raw, "          strategy:", "          epsilonPpm: {source: literal, value: \"0\"}\n          seed: {source: literal, value: \"42\"}\n          strategy:", 1)
			}
			write("research-"+p.name+".yaml", []byte(raw))
		}
	})
	var project projectResourceResponse
	h.decode(t, h.operations.request(http.MethodPost, "/v1/projects", map[string]any{"kind": "project", "name": "Research policies", "description": "Order rules"}, http.StatusCreated, map[string]string{"Idempotency-Key": "research-next-project"}), &project)
	source := uploadProjectScopeArtifact(t, h.operations.client, h.operations.baseURL, project.ProjectID, "orders", "source", "application/json", read("orders.json"))
	state := read("state.json")
	var empty map[string]any
	if err := json.Unmarshal(state, &empty); err != nil {
		t.Fatal(err)
	}
	empty["menu"] = []any{}
	vacant, _ := json.Marshal(empty)
	for i, p := range policies {
		t.Run(p.strategy, func(t *testing.T) {
			for _, stop := range []bool{false, true} {
				data, key, kind, want, reason := state, p.name, "execute", p.action, p.reason
				if stop {
					data, key, kind, want, reason = vacant, key+"-stop", "stop", "", "exhausted"
				}
				ref := uploadProjectScopeArtifact(t, h.operations.client, h.operations.baseURL, project.ProjectID, "orders", key, "application/json", data)
				body, _ := json.Marshal(map[string]any{"workflow": "research-" + p.name + "@1", "parameters": map[string]string{}, "artifacts": map[string]any{"state": ref, "source": source}})
				var restart func(string)
				if i == 0 && !stop {
					restart = holdWorkflowCallAdmission(t, h)
				}
				id := postProjectRun(t, h.operations.client, h.operations.baseURL, project.ProjectID, key, body, false)
				if restart != nil {
					restart(id)
				}
				h.terminal(t, id, "succeeded")
				steps, err := h.store.ListStageExecutions(h.ctx, id)
				if err != nil {
					t.Fatal(err)
				}
				for _, step := range steps {
					alloc, err := h.store.ListStageAllocations(h.ctx, step.StageExecutionID)
					if err != nil || len(alloc) != 0 || step.PlannerStartedAt != nil || step.Attempt != 1 {
						t.Fatalf("unexpected paid work or replay %s: %v", step.StageName, err)
					}
					if strings.Contains(step.StageName, "_execute_") && (stop || want == "first" && !strings.Contains(step.StageName, "_c1_") || want == "second" && !strings.Contains(step.StageName, "_c2_")) {
						t.Fatal("unselected action ran", step.StageName)
					}
				}
				out := h.operations.request(http.MethodGet, "/v1/runs/"+id+"/artifacts/outputs/result", nil, http.StatusOK, nil)
				var d struct {
					Kind, Action, Reason string
					Policy               struct{ Strategy string }
					Ranking              []json.RawMessage
				}
				if json.Unmarshal(out, &d) != nil || d.Kind != kind || d.Action != want || d.Reason != reason || d.Policy.Strategy != p.strategy+"@1" || !stop && len(d.Ranking) != 2 {
					t.Fatalf("incorrect decision %s", out)
				}
				stored := h.operations.request(http.MethodGet, "/v1/runs/"+id+"/artifacts/r1_check/decision", nil, http.StatusOK, nil)
				if !bytes.Equal(stored, out) {
					t.Fatal("selected Workflow did not preserve the exact decision")
				}
			}
		})
	}
}
