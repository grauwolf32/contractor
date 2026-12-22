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
	"time"

	"github.com/jackc/pgx/v5/pgxpool"
)

const routeDocument = "14 A\n16 B"
const routeTask = "Extract the last row."

func routeSummary(namespace string) domainGatewayStage {
	read := agentRead("notes")
	read.validate = func(req map[string]any) error {
		raw, _ := json.Marshal(req["messages"])
		if !strings.Contains(string(raw), routeTask) || strings.Contains(string(raw), "selector-only") {
			return fmt.Errorf("lost intent or inherited caller instructions")
		}
		for _, slot := range []string{"private", "catalog", "decoy"} {
			if _, visible := stageArtifact(req, slot); visible {
				return fmt.Errorf("inherited alias %s", slot)
			}
		}
		return nil
	}
	write := toolGatewayStep("write_text_artifact", func(req map[string]any) (map[string]any, error) {
		data, err := assignedText(req, "notes")
		if err != nil {
			return nil, err
		}
		if data["notes"] != routeDocument {
			return nil, fmt.Errorf("wrong document")
		}
		_, row, ok := strings.Cut(data["notes"], "\n")
		if !ok {
			return nil, fmt.Errorf("incomplete document")
		}
		return agentText("summary", row), nil
	})
	return domainGatewayStage{name: "reader", tools: []string{"read_artifact", "write_text_artifact"}, steps: []domainGatewayStep{read, write, agentFinish(namespace, "summary")}}
}

func TestAgentRoutingContracts(t *testing.T) {
	call := func(name string, args map[string]any) domainGatewayStep {
		return toolGatewayStep(name, fixedArguments(args))
	}
	choose := func(steps ...domainGatewayStep) domainGatewayStage {
		return domainGatewayStage{name: "choose", tools: []string{"read_artifact", "call_summarize", "call_unreadable", "call_verbatim"}, steps: steps}
	}
	planner := func(steps ...domainGatewayStep) domainGatewayStage {
		return domainGatewayStage{name: "planner", tools: []string{"add_subtask", "execute_current_subtask", "finish", "get_worker_tool_usage", "list_subtasks"}, steps: steps}
	}
	finish := toolGatewayStep("finish", func(req map[string]any) (map[string]any, error) {
		exact, ok := exactArtifactValue(req, "reader", "summary")
		if !ok {
			return nil, fmt.Errorf("planner never got the result")
		}
		return map[string]any{"outcome": "succeeded", "summary": "Read last row", "artifacts": map[string]any{"summary": materialSelector(exact)}, "error": nil}, nil
	})
	denied := domainGatewayStage{name: "missing-reader", tools: []string{"write_text_artifact"}, steps: []domainGatewayStep{{modelFail: true, validate: func(req map[string]any) error {
		if _, ok := stageArtifact(req, "notes"); !ok {
			return fmt.Errorf("expected notes despite missing grant")
		}
		return nil
	}}}}
	bad := domainGatewayStep{structured: true, summary: `{"decision":{"action":"summarize","arguments":{"task":"` + strings.Repeat("x", 161) + `"}}}`, validate: func(req map[string]any) error {
		values, err := assignedText(req, "catalog")
		if err != nil {
			return err
		}
		if values["catalog"] != routeDocument {
			return fmt.Errorf("wrong selector document")
		}
		return nil
	}}
	correction := domainGatewayStep{structured: true, summary: `{"task":"` + routeTask + `"}`, validate: func(req map[string]any) error {
		raw, _ := json.Marshal(req)
		if !strings.Contains(string(raw), "Maximum 160 characters") {
			return fmt.Errorf("uncorrected open argument")
		}
		return nil
	}}
	scripts := []domainGatewayStage{
		choose(call("call_verbatim", map[string]any{})),
		choose(agentRead("catalog"), domainGatewayStep{summary: "Summarize the last row."}, bad, correction),
		routeSummary("execute_c1_worker"),
		planner(call("add_subtask", map[string]any{"objective": routeTask, "instructions": "Read notes and save summary."}), call("execute_current_subtask", map[string]any{"subtask_id": "0", "worker_name": "reader"})),
		routeSummary("reader"), planner(finish),
		choose(domainGatewayStep{summary: "Unlisted action"}, domainGatewayStep{structured: true, summary: `{"decision":{"action":"outside","arguments":{}}}`}),
		choose(call("call_unreadable", map[string]any{"task": routeTask})), denied,
	}
	h := startFindingsHarnessWithBudget(t, scripts, false, 10*time.Minute, func(root string) {
		if err := os.CopyFS(root, os.DirFS(filepath.Join(repoRoot(t), "internal/config/testdata/workflow-actions"))); err != nil {
			t.Fatal(err)
		}
		installHandoff(t, root)
		for _, mode := range []string{"choice", "router"} {
			agentFixture(t, root, "agent-routing/"+mode+".yaml", "workflows/transfer_"+mode+".yaml", nil)
		}
	}, func(h *findingsHarness) {
		// Router admits both prepared Workers and the Planner together.
		h.runtimeExtraArguments = []string{"--allocation-slots", "3"}
	})
	pool, err := pgxpool.New(h.ctx, h.databaseURL)
	if err != nil {
		t.Fatal(err)
	}
	defer pool.Close()
	released := func(id string, want int) {
		t.Helper()
		for {
			var total, pending int
			err := pool.QueryRow(h.ctx, `SELECT count(*), count(*) FILTER (WHERE a.release_completed_at IS NULL)
 FROM stage_allocations a JOIN stage_executions s USING (stage_execution_id) WHERE s.run_id=$1`, id).Scan(&total, &pending)
			if err != nil {
				t.Fatal(err)
			}
			if pending == 0 {
				if total != want {
					t.Fatalf("allocations=%d want %d", total, want)
				}
				return
			}
			basicPoll(t, h)
		}
	}
	project := createProjectResource(t, h.client, h.baseURL).ProjectID
	doc := agentSource(t, h, project, "timetable", routeDocument)
	decoy := agentSource(t, h, project, "unselected", "selector-only")
	output := func(id, want string, attempts, allocations int) runStatus {
		t.Helper()
		st := waitForFindingsRun(t, h, id, "succeeded")
		if len(st.Attempts) != attempts || len(st.Outputs) != 1 {
			t.Fatalf("expected %d attempts, got %d", attempts, len(st.Attempts))
		}
		data, _ := download(t, h.client, h.baseURL+"/v1/runs/"+id+"/outputs/result")
		if string(data) != want {
			t.Fatal("wrong joined output")
		}
		released(id, allocations)
		return st
	}
	direct := agentRun(t, h, project, "direct", "preserve_note@1", map[string]artifactRef{"note": doc})
	if st := output(direct, routeDocument, 1, 0); st.Attempts[0].Metrics != nil || len(st.Attempts[0].Resources) != 0 || h.gateway.Calls() != 0 {
		t.Fatal("direct copy used a model or allocation")
	}
	request := func(inputs map[string]artifactRef) map[string]any {
		return map[string]any{"workflow": "transfer-choice@1", "parameters": map[string]string{"goal": "selector-only"}, "artifacts": inputs}
	}
	basicAuditRequest(t, h, http.MethodPost, "/v1/projects/"+project+"/runs", request(map[string]artifactRef{"decoy": decoy}), "missing-source", 0, http.StatusBadRequest)
	payload := request(map[string]artifactRef{"source": doc, "decoy": decoy})
	submit := func(key string, replay bool) string {
		t.Helper()
		value, headers := basicAuditRequest(t, h, http.MethodPost, "/v1/projects/"+project+"/runs", payload, key, 0, http.StatusAccepted)
		id, _ := value["runId"].(string)
		if id == "" || value["projectId"] != project || (headers.Get("Idempotency-Replayed") == "true") != replay || replay && value["state"] != "succeeded" {
			t.Fatal("unexpected admission or terminal replay")
		}
		return id
	}
	for _, tc := range []struct {
		alias, want        string
		turns, allocations int
	}{{"verbatim", routeDocument, 1, 1}, {"summarize", "16 B", 7, 2}} {
		before := h.gateway.Calls()
		id := submit(tc.alias, false)
		st := output(id, tc.want, 4, tc.allocations)
		decision := agentAccepted(t, st.Attempts[0], "decision")
		data, _ := download(t, h.client, h.baseURL+"/v1/runs/"+id+"/artifacts/routing/decision?revision="+*decision.Revision)
		var saved struct {
			Action, Producer, Kind string
			Arguments              map[string]string
		}
		if json.Unmarshal(data, &saved) != nil || saved.Action != tc.alias || saved.Producer != st.Attempts[0].StageExecutionID || saved.Kind != "execute" {
			t.Fatal("wrong decision")
		}
		if tc.alias == "summarize" && (len(saved.Arguments) != 1 || saved.Arguments["task"] != routeTask) {
			t.Fatal("lost repaired task")
		}
		if st.Attempts[2].Metrics != nil || st.Attempts[3].Metrics != nil || st.Attempts[3].Stage != "publish" || (st.Attempts[1].Metrics == nil) != (tc.alias == "verbatim") {
			t.Fatal("unexpected branch or join")
		}
		if submit(tc.alias, true) != id {
			t.Fatal("redelivery created a new Run")
		}
		again := waitForFindingsRun(t, h, id, "succeeded")
		if len(again.Attempts) != 4 || again.Attempts[1].StageExecutionID != st.Attempts[1].StageExecutionID || *agentAccepted(t, again.Attempts[0], "decision").Revision != *decision.Revision || h.gateway.Calls()-before != tc.turns {
			t.Fatal("redelivery changed the decision or repeated work")
		}
	}
	before := h.gateway.Calls()
	routed := agentRun(t, h, project, "router", "transfer-router@1", map[string]artifactRef{"source": doc})
	if st := output(routed, "16 B", 1, 3); st.Attempts[0].PlannerStartedAt == nil || h.gateway.Calls()-before != 6 {
		t.Fatal("expected one Planner, one subtask and returned control")
	}
	invalid := waitForFindingsRun(t, h, submit("unknown", false), "failed")
	if len(invalid.Attempts) != 1 || len(invalid.Outputs) != 0 {
		t.Fatal("unknown alias advanced")
	}
	basicAuditRequest(t, h, http.MethodGet, "/v1/runs/"+invalid.RunID+"/artifacts/routing/decision/metadata", nil, "", 0, http.StatusNotFound)
	missing := waitForFindingsRun(t, h, submit("denied", false), "failed")
	if len(missing.Attempts) != 2 || len(missing.Outputs) != 0 || missing.Attempts[1].State == "succeeded" {
		t.Fatal("unreadable assignment was joined")
	}
	agentAccepted(t, missing.Attempts[0], "decision")
	released(invalid.RunID, 1)
	released(missing.RunID, 2)
	if h.gateway.CompletedStages() != len(scripts) || len(h.gateway.Failures()) > 0 {
		t.Fatal("incomplete routes", h.gateway.Failures())
	}
}
