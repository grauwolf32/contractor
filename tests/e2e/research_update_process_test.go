//go:build e2e

package e2e

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
)

// Exercise the actual Runtime, public Run API, Server operations and
// accounting with fixed model responses. No external model is involved.
func TestResearchUpdateAcrossProductionProcesses(t *testing.T) {
	t.Run("restart", testResearchUpdateRestart)
	t.Run("paid", testResearchUpdatePaid)
}

func testResearchUpdatePaid(t *testing.T) {
	read := func(name string) []byte {
		data, err := os.ReadFile(filepath.Join(repoRoot(t), name))
		if err != nil {
			t.Fatal(err)
		}
		return data
	}
	const root = "internal/config/testdata/workflow-call/"
	var scripts []domainGatewayStage
	script := func(turn, branch int, target string, body string) {
		namespace := fmt.Sprintf("r%d_execute_c%d_producer", turn+1, branch)
		action := []string{"", "first", "second", "third"}[branch]
		text := fmt.Sprintf(`{"schema":"contractor.research.result.v1","turn":%d,"action":%q,"target":%q,"reason":"fixture",%s}`, turn, action, target, body)
		scripts = append(scripts, domainGatewayStage{name: namespace, tools: []string{"write_text_artifact"}, steps: []domainGatewayStep{
			toolGatewayStep("write_text_artifact", fixedArguments(map[string]any{"name": "copied", "media_type": "application/json", "text": text})),
			finalGatewayStep("Result recorded", map[string]domainArtifactBinding{"copied": {namespace: namespace, name: "copied"}}),
		}})
	}
	script(0, 1, "alternative@1", `"kind":"inconclusive"`)
	var rows []string
	for i := range 13 {
		rows = append(rows, fmt.Sprintf(`{"id":"q%d","question":"Check %d","group":"examples","channel":"evidence","outcomes":[0,1],"predictions":{"amount@1":{"value":0},"other":{"value":1}}}`, i, i))
	}
	script(0, 1, "alternative@1", `"kind":"candidates","candidates":[{"key":"other","rule":"Inclusive","assumptions":"fixed currency","scope":"ordinary orders","reserve":true,"predictions":{"boundary":{"value":1}}}],"checks":[`+strings.Join(rows, ",")+"]")
	script(1, 2, "boundary@1", `"kind":"reading","observed":1`)
	script(2, 3, "v1_1@1", `"kind":"activate"`)
	for i := range 13 {
		script(i+3, 2, fmt.Sprintf("q%d@1", i), `"kind":"reading","observed":1`)
	}
	// This fixture runs seventeen complete Worker allocations in sequence.
	// Keep ordinary Scheduler and Runtime deadlines for every allocation.
	h := startFindingsHarnessWithBudget(t, scripts, false, 12*time.Minute, func(dir string) {
		write := func(name string, b []byte) {
			if err := os.WriteFile(filepath.Join(dir, name), b, 0600); err != nil {
				t.Fatal(err)
			}
		}
		write("agent-templates/research_producer.yaml", read("tests/e2e/testdata/research-cycle/producer.yaml"))
		write("instructions/research-fixture.md", []byte("Return the selected proposal or observation as JSON."))
		for _, kind := range []string{"propose", "read", "update"} {
			name := "research-" + kind + ".yaml"
			data := read(root + name)
			if kind == "update" {
				data = bytes.Replace(data, []byte("  entryStage: check"), []byte("    third: {workflow: research-propose@1, kind: expand}\n  entryStage: check"), 1)
			}
			// The process harness includes installed workflows. Fixture
			// identities and grants belong exclusively to this test.
			data = bytes.ReplaceAll(data, []byte("research-cycle"), []byte("fixture-cycle"))
			data = bytes.ReplaceAll(data, []byte("research-propose"), []byte("fixture-propose"))
			data = bytes.ReplaceAll(data, []byte("research-read"), []byte("fixture-read"))
			write("workflows/"+name, data)
		}
	})
	src := uploadProjectArtifact(t, h.client, h.baseURL, "orders", "application/json", read(root+"orders.json"))
	run := func(key string, menu string) string {
		var initial map[string]json.RawMessage
		if err := json.Unmarshal(read(root+"state.json"), &initial); err != nil {
			t.Fatal(err)
		}
		initial["menu"] = json.RawMessage(menu)
		raw, err := json.Marshal(initial)
		if err != nil {
			t.Fatal(err)
		}
		state := uploadProjectArtifact(t, h.client, h.baseURL, key, "application/json", raw)
		body, _ := json.Marshal(map[string]any{"workflow": "fixture-cycle@1", "parameters": map[string]string{}, "artifacts": map[string]artifactRef{"state": state, "source": src}})
		req, err := http.NewRequestWithContext(h.ctx, http.MethodPost, h.baseURL+"/v1/runs", bytes.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		req.Header.Set("Authorization", "Bearer "+publicToken)
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("Idempotency-Key", key)
		resp := do(t, h.client, req, http.StatusAccepted)
		defer resp.Body.Close()
		var created runCreateResponse
		decodeResponse(t, resp, &created)
		waitForFindingsRun(t, h, created.RunID, "succeeded")
		return h.baseURL + "/v1/runs/" + created.RunID
	}
	check := func(url string, turns int, reason string) {
		out, _ := download(t, h.client, url+"/artifacts/outputs/result")
		var d struct {
			Kind, Reason, Outcome string
			Turn                  int
			State                 struct{ Digest string }
			Balance               struct {
				Spent     string
				Available int
			}
		}
		if json.Unmarshal(out, &d) != nil || d.Kind != "stop" || d.Outcome != "abstain" || d.Turn != turns || d.Reason != reason || d.Balance.Spent != strconv.Itoa(32*turns) || d.Balance.Available != 768-32*turns {
			t.Fatalf("incorrect terminal decision %s", out)
		}
		for i := turns; i >= 1; i-- {
			data, _ := download(t, h.client, fmt.Sprintf("%s/artifacts/r%d_update/state", url, i))
			var s struct {
				Turn         int
				Observations []json.RawMessage
				Candidates   []struct{ Reserve bool }
				History      []struct {
					Productive bool
					Trace      struct {
						State, Result struct{ Digest string }
						Balance       struct{ Spent string }
					}
				}
			}
			if contentdigest.Bytes(data) != d.State.Digest || json.Unmarshal(data, &s) != nil || s.Turn != i || len(s.History) != i {
				t.Fatalf("broken state chain on turn %d", i)
			}
			entry := s.History[i-1]
			joined, _ := download(t, h.client, fmt.Sprintf("%s/artifacts/r%d_selected/copied", url, i))
			if entry.Productive != (turns > 1) || entry.Trace.Result.Digest != contentdigest.Bytes(joined) || entry.Trace.Balance.Spent != strconv.Itoa(32*i) {
				t.Fatalf("incorrect trace at %d", i)
			}
			if turns > 1 && (len(s.Candidates) != 2 || s.Candidates[1].Reserve != (i < 3) || len(s.Observations) != i-1-min(1, max(i-2, 0))) {
				t.Fatalf("lost branch or observation at %d", i)
			}
			d.State.Digest = entry.Trace.State.Digest
		}
	}
	check(run("short-cycle", `[{"action":"first","target":"alternative@1"}]`), 1, "insufficient_evidence")
	check(run("long-cycle", `[{"action":"third","target":"v1_1@1"},{"action":"first","target":"alternative@1"},{"action":"second","target":"boundary@1"}]`), 16, "finish")
	if h.gateway.Calls() != 34 || h.gateway.CompletedStages() != 17 {
		t.Fatalf("calls=%d stages=%d", h.gateway.Calls(), h.gateway.CompletedStages())
	}
}

// Block candidate acceptance after the artifact transaction commits.
// Simulate loss of the reply and compare exact revisions after recovery.
func testResearchUpdateRestart(t *testing.T) {
	testResearchRestart(t, false)
}

func testResearchRestart(t *testing.T, coverage bool) {
	read := func(file string) []byte {
		b, err := os.ReadFile(filepath.Join(repoRoot(t), "internal/config/testdata/workflow-call", file))
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	h := startPlacementStackWithConfiguration(t, func(dir string) {
		write := func(name string, raw []byte) {
			if err := os.WriteFile(filepath.Join(dir, "workflows", name), raw, 0600); err != nil {
				t.Fatal(err)
			}
		}
		for _, name := range []string{"order-copy.yaml", "order-read.yaml"} {
			write(name, read(name))
		}
		doc := string(read("research-update.yaml"))
		if coverage {
			doc = strings.NewReplacer("research-decision", "research-cycle", "maxIterations: 8", "maxIterations: 16").Replace(string(read("research-decision.yaml")))
		}
		doc = strings.NewReplacer("maxIterations: 16", "maxIterations: 1", "maxTotalTokens: 768, verificationReserve: 48", "maxTotalTokens: 0, verificationReserve: 0", "research-propose@1", "order-read@1", "research-read@1", "order-copy@1", "  inputs:\n", "  inputs:\n    reply: {required: true, mediaTypes: [application/json]}\n").Replace(doc)
		i, j := strings.Index(doc, "    execute:\n"), strings.Index(doc, "    update:\n")
		start := strings.Index(doc[i:j], "          decision:") + i
		end := strings.Index(doc[i:j], "      result:") + i
		doc = doc[:start] + "          source: {namespace: inputs, name: reply, required: true}\n" + doc[end:]
		write("cycle.yaml", []byte(doc))
	})
	var project projectResourceResponse
	h.decode(t, h.operations.request(http.MethodPost, "/v1/projects", map[string]any{"kind": "project", "name": "Research update", "description": "Recovery"}, http.StatusCreated, map[string]string{"Idempotency-Key": "update-project"}), &project)
	inputs := map[string]any{}
	src, state := read("orders.json"), read("state.json")
	if coverage {
		src, state = read("editor.json"), read("editor-state.json")
		var init map[string]json.RawMessage
		if err := json.Unmarshal(state, &init); err != nil {
			t.Fatal(err)
		}
		init["menu"] = json.RawMessage(`[{"action":"first","target":"alternative@1"}]`)
		state, _ = json.Marshal(init)
	}
	for k, data := range map[string][]byte{"source": src, "state": state, "reply": []byte(`{"schema":"contractor.research.result.v1","turn":0,"action":"first","target":"alternative@1","kind":"inconclusive","reason":"unresolved"}`)} {
		inputs[k] = uploadProjectScopeArtifact(t, h.operations.client, h.operations.baseURL, project.ProjectID, "materials", k, "application/json", data)
	}
	body, _ := json.Marshal(map[string]any{"workflow": "research-cycle@1", "parameters": map[string]string{}, "artifacts": inputs})
	_, err := h.pool.Exec(h.ctx, `CREATE TABLE update_latch(key int PRIMARY KEY);
    INSERT INTO update_latch VALUES(1);
    CREATE FUNCTION await_update_release() RETURNS trigger LANGUAGE plpgsql AS $$
    BEGIN
    PERFORM key FROM update_latch WHERE key=1 FOR UPDATE;
    RETURN NEW;
    END; $$;
    CREATE TRIGGER hold_update BEFORE UPDATE OF candidate_stage_result ON stage_executions
    FOR EACH ROW WHEN(NEW.stage_name='r1_update') EXECUTE FUNCTION await_update_release()`)
	if err != nil {
		t.Fatal(err)
	}
	tx, err := h.pool.Begin(h.ctx)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = tx.Rollback(h.ctx) })
	if _, err = tx.Exec(h.ctx, "SELECT key FROM update_latch FOR UPDATE"); err != nil {
		t.Fatal(err)
	}
	run := postProjectRun(t, h.operations.client, h.operations.baseURL, project.ProjectID, "restart-update", body, false)
	const query = `SELECT count(*),coalesce(min(revision),'') FROM artifact_binding_revisions WHERE scope_id=$1 AND namespace='r1_update' AND name='state'`
	readRevision := func() string {
		var n int
		var rev string
		if err := h.pool.QueryRow(h.ctx, query, run).Scan(&n, &rev); err != nil || n > 1 {
			t.Fatalf("revision count %d: %v", n, err)
		}
		return rev
	}
	before := readRevision()
	for before == "" {
		stages, err := h.store.ListStageExecutions(h.ctx, run)
		if err != nil {
			t.Fatal(err)
		}
		for _, s := range stages {
			if s.State == "failed" || s.State == "interrupted" {
				t.Fatalf("stage %s failed: %v", s.StageName, s.StateReason)
			}
		}
		select {
		case <-h.ctx.Done():
			t.Fatal("no publication")
		case <-time.After(25 * time.Millisecond):
			before = readRevision()
		}
	}
	h.server.stop(t)
	if err = tx.Commit(h.ctx); err != nil {
		t.Fatal(err)
	}
	h.startServer()
	h.terminal(t, run, "succeeded")
	if before != readRevision() {
		t.Fatal("replayed update changed revision")
	}
	out := h.operations.request(http.MethodGet, "/v1/runs/"+run+"/artifacts/outputs/result", nil, http.StatusOK, nil)
	var d struct {
		Turn   int
		Reason string
		State  struct{ Ref artifactRef }
	}
	if json.Unmarshal(out, &d) != nil || d.Turn != 1 || d.Reason != "finish" || d.State.Ref.Revision == nil || *d.State.Ref.Revision != before {
		t.Fatal("finish missed recovered revision")
	}
}
