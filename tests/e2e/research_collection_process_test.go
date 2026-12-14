//go:build e2e

package e2e

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"github.com/jackc/pgx/v5/pgxpool"
	"io"
	"net/http"
	"net/http/httptest"
	"net/http/httputil"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

func researchParameters(request map[string]any) map[string]string {
	messages, _ := request["messages"].([]any)
	for _, value := range messages {
		row, _ := value.(map[string]any)
		content, _ := row["content"].(string)
		_, tail, ok := strings.Cut(content, "String parameters:\n")
		if !ok {
			continue
		}
		var params map[string]string
		if json.NewDecoder(strings.NewReader(tail)).Decode(&params) == nil {
			return params
		}
	}
	return nil
}

func researchHash(raw []byte) string { v := sha256.Sum256(raw); return hex.EncodeToString(v[:]) }

func researchCanonical(t *testing.T, value any) []byte {
	t.Helper()
	// The transport's frozen document hash uses Python's one canonical encoding.
	raw, err := json.Marshal(value)
	if err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command(filepath.Join(repoRoot(t), "runtime/.venv/bin/python"), "-c", "import sys,json; print(json.dumps(json.load(sys.stdin),sort_keys=True,separators=(',',':'),allow_nan=False),end='')")
	cmd.Stdin = bytes.NewReader(raw)
	output, err := cmd.Output()
	if err != nil {
		t.Fatal(err)
	}
	return output
}

func installResearchCollection(t *testing.T, root string) {
	t.Helper()
	for source, target := range map[string]string{"producer.yaml": "agent-templates/research_collection.yaml", "workflow.yaml": "workflows/research_collection.yaml", "selector.yaml": "workflows/research_collection_select.yaml"} {
		raw, err := os.ReadFile(filepath.Join(repoRoot(t), "tests/e2e/testdata/research-collection", source))
		if err != nil {
			t.Fatal(err)
		}
		if err = os.WriteFile(filepath.Join(root, target), raw, 0600); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(root, "instructions/research-collection.md"), []byte("Read only the assigned source. Produce the requested independent contribution. No observations, peer results or hidden answers are available."), 0600); err != nil {
		t.Fatal(err)
	}
}

func researchProducerScript(role string, generation, single bool) domainGatewayStage {
	return collectionScript(role, generation, single, false)
}
func collectionScript(role string, generation, single, seeded bool) domainGatewayStage {
	return domainGatewayStage{name: role, tools: []string{"read_artifact", "write_text_artifact"}, steps: []domainGatewayStep{
		toolGatewayStep("read_artifact", stageReadArguments("source", nil)),
		toolGatewayStep("write_text_artifact", func(request map[string]any) (map[string]any, error) {
			replies := findingsToolResponses(request, "read_artifact")
			if len(replies) != 1 {
				return nil, fmt.Errorf("missing actual source read")
			}
			raw, err := artifactTextBytes(replies[0]["text"])
			if err != nil {
				return nil, err
			}
			var source struct {
				Threshold int                   `json:"threshold"`
				Questions []struct{ ID string } `json:"questions"`
			}
			if err = json.Unmarshal(raw, &source); err != nil || !seeded && source.Threshold == 0 {
				return nil, fmt.Errorf("wrong source")
			}
			params := researchParameters(request)
			if params == nil || params["role"] != role || params["snapshot"] != researchHash(raw) {
				return nil, fmt.Errorf("source pin or role mismatch")
			}
			var output any
			if seeded {
				if bytes.Contains(raw, []byte("role_")) || bytes.Contains(raw, []byte("predictions")) || bytes.Contains(raw, []byte("truth")) {
					return nil, fmt.Errorf("non-source material")
				}
				prediction, rule := 1, "at least 100"
				if role == "role_right" {
					prediction, rule = 0, "above 100"
				}
				values := map[string]any{"amount_99": 0, "amount_100": prediction, "amount_101": 1, "amount_102": 1}
				scope := "all orders"
				if len(source.Questions) > 0 && source.Questions[0].ID == "loan_duration" {
					duration := 7
					if role == "role_right" {
						duration = 14
					}
					scope = "library loans"
					rule = fmt.Sprintf("loan period of %d days", duration)
					values = map[string]any{"loan_duration": duration, "collection": "east", "renewal": false, "display_code": "0"}
				}
				makeRow := func(id, parent string) map[string]any {
					forecasts := map[string]any{}
					for key, v := range values {
						forecasts[key] = map[string]any{"value": v}
					}
					return map[string]any{"id": id, "parent": parent, "rule": rule, "scope": scope, "assumptions": role, "snapshot": params["snapshot"], "predictions": forecasts}
				}
				output = []any{makeRow("A", ""), makeRow("B", "A")}
			} else if generation {
				if role == "role_left" {
					output = []any{map[string]any{"id": "H1", "rule": fmt.Sprintf("at least %d", source.Threshold)}, map[string]any{"id": "H2", "rule": "shared"}}
				} else {
					output = []any{map[string]any{"id": "H2", "rule": "shared"}, map[string]any{"id": "H3", "rule": fmt.Sprintf("above %d", source.Threshold)}}
				}
			} else {
				values := []int{0, 1, 1}
				rule := "inclusive"
				if role == "role_right" {
					values = []int{0, 0, 1}
					rule = "exclusive"
				}
				candidate := func(id, rule string, values []int) map[string]any {
					predictions := []any{}
					for i := 2; i >= 0; i-- {
						predictions = append(predictions, map[string]any{"id": fmt.Sprintf("amount_%d", source.Threshold+i-1), "value": values[i]})
					}
					return map[string]any{"id": id, "rule": rule, "predictions": predictions}
				}
				candidates := []any{candidate("local", rule, values)}
				if single {
					candidates = append(candidates, candidate("other", "exclusive", []int{0, 0, 1}))
				}
				output = map[string]any{"schema": "research.forecast.v1", "assignment": params["assignment"], "snapshot": params["snapshot"], "candidates": candidates}
			}
			encoded, err := json.Marshal(output)
			if err != nil {
				return nil, err
			}
			return map[string]any{"name": "result", "media_type": "application/json", "text": string(encoded)}, nil
		}),
		finalGatewayStep("Generated "+role, map[string]domainArtifactBinding{"result": {namespace: "producer", name: "result"}}),
	}}
}

type collectedResearch struct {
	Text, Digest string
	Size         int
}

func (c collectedResearch) bytes(t *testing.T) []byte {
	t.Helper()
	raw := []byte(c.Text)
	if len(raw) != c.Size || c.Size > 64<<10 || !json.Valid(raw) || researchHash(raw) != c.Digest {
		t.Fatal("invalid collected payload in the assignment journal")
	}
	return raw
}

func (c collectedResearch) assertHandoff(t *testing.T, h *findingsHarness, runID string, input artifactRef) {
	t.Helper()
	if runID == "" || input.Namespace != "handoff" || input.Name != "collected" || input.Revision == nil {
		t.Fatal("consumer did not retain the exact handoff revision")
	}
	path := h.baseURL + "/v1/runs/" + runID + "/artifacts/handoff/collected"
	actual, media := download(t, h.client, path+"?revision="+url.QueryEscape(*input.Revision))
	if media != "application/json" || !bytes.Equal(actual, c.bytes(t)) {
		t.Fatal("Run did not materialize the exact collected JSON")
	}
	pool, err := pgxpool.New(h.ctx, h.databaseURL)
	if err != nil {
		t.Fatal(err)
	}
	defer pool.Close()
	var revisions, handoffs, downstream, copies int
	err = pool.QueryRow(h.ctx, `SELECT
      (SELECT count(*) FROM artifact_binding_revisions WHERE scope_kind='run' AND scope_id=$1 AND namespace='handoff' AND name='collected'),
      count(*) FILTER (WHERE stage_name='handoff' AND stage_context_snapshot->'parameters'->>'collected'=$2),
      count(*) FILTER (WHERE stage_name<>'handoff'),
      count(*) FILTER (WHERE stage_name<>'handoff' AND stage_context_snapshot->'parameters' ? 'collected')
      FROM stage_executions WHERE run_id=$1`, runID, c.Text).Scan(&revisions, &handoffs, &downstream, &copies)
	if err != nil || revisions != 1 || handoffs != 1 || downstream < 1 || copies != 0 {
		t.Fatalf("handoff revisions=%d stages=%d downstream=%d parameter copies=%d err=%v", revisions, handoffs, downstream, copies, err)
	}
}

func TestResearchCollectionAcrossProductionProcesses(t *testing.T) {
	exerciseResearchCollection(t, false, []collectionScenario{
		{"left-first", "concurrent", "role_left", 2, false, false}, {"right-first", "concurrent", "role_right", 2, false, false},
		{"serial", "serial", "role_left", 1, false, false}, {"one-slot", "concurrent", "role_left", 1, false, false},
		{"one-producer", "serial", "role_left", 1, false, true}, {"lists", "concurrent", "role_right", 2, true, false},
		{"cancel", "concurrent", "role_left", 2, true, false},
	})
}

type collectionScenario struct {
	name, mode, first  string
	slots              int
	generation, single bool
}

func TestCollectedResearchStateAcrossProductionProcesses(t *testing.T) {
	exerciseResearchCollection(t, true, []collectionScenario{
		{"seed-left", "concurrent", "role_left", 2, true, false},
		{"seed-right", "concurrent", "role_right", 2, true, false},
	})
	exerciseResearchCollection(t, true, []collectionScenario{
		{"library", "concurrent", "role_right", 2, true, false},
	})
}

func exerciseResearchCollection(t *testing.T, seeded bool, scenarios []collectionScenario) {
	var selectionDigest string
	for _, scenario := range scenarios {
		t.Run(scenario.name, func(t *testing.T) {
			materialName, alias, want, left, right := "seed", "separate", "amount_100@1", 1, 0
			if scenario.name == "library" {
				materialName, alias, want, left, right = "library", "compare-loans", "loan_duration@1", 7, 14
			}
			roles := []string{"role_left", "role_right"}
			if scenario.single {
				roles = roles[:1]
			}
			gateways := map[string]*domainGateway{}
			entered := map[string]chan struct{}{}
			release := map[string]chan struct{}{}
			done := map[string]chan struct{}{}
			once := map[string]*sync.Once{}
			finished := map[string]*sync.Once{}
			for _, role := range roles {
				gateways[role] = &domainGateway{token: llmGatewayToken, stages: []domainGatewayStage{collectionScript(role, scenario.generation, scenario.single, seeded)}}
				entered[role] = make(chan struct{})
				release[role] = make(chan struct{})
				done[role] = make(chan struct{})
				once[role] = &sync.Once{}
				finished[role] = &sync.Once{}
			}
			h := startConfiguredFindingsHarness(t, nil, func(root string) {
				installResearchCollection(t, root)
				if seeded {
					for _, name := range []string{"order-copy.yaml", "order-read.yaml", "research-next.yaml"} {
						path := filepath.Join(repoRoot(t), "internal/config/testdata/workflow-call", name)
						if name == "research-next.yaml" {
							path = filepath.Join(repoRoot(t), "tests/e2e/testdata/research-collection/seed-workflow.yaml")
						}
						b, err := os.ReadFile(path)
						if err != nil {
							t.Fatal(err)
						}
						// Child calls declare their parent’s exact parameter set.
						b = bytes.Replace(b, []byte("parameters: {}"), []byte("parameters: {collected: {required: true}}"), 1)
						b = bytes.Replace(b, []byte("second:"), []byte(alias+":"), 1)
						if err := os.WriteFile(filepath.Join(root, "workflows", name), b, 0600); err != nil {
							t.Fatal(err)
						}
					}
				}
			}, func(h *findingsHarness) {
				h.runtimeExtraArguments = []string{"--allocation-slots", fmt.Sprint(scenario.slots)}
				h.gateway.server.Config.Handler = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					raw, err := io.ReadAll(io.LimitReader(r.Body, 4<<20))
					r.Body.Close()
					if err != nil {
						http.Error(w, "read", 500)
						return
					}
					if seeded && bytes.Contains(raw, []byte("role_left")) && bytes.Contains(raw, []byte("role_right")) {
						http.Error(w, "peer content", 400)
						return
					}
					for _, role := range roles {
						if bytes.Contains(raw, []byte(role)) {
							once[role].Do(func() { close(entered[role]) })
							select {
							case <-release[role]:
							case <-r.Context().Done():
								return
							}
							r.Body = io.NopCloser(bytes.NewReader(raw))
							gateways[role].serveHTTP(w, r)
							if gateways[role].CompletedStages() == 1 {
								finished[role].Do(func() { close(done[role]) })
							}
							return
						}
					}
					http.Error(w, "unbound producer request", 400)
				})
			})
			for _, ch := range release {
				t.Cleanup(func() {
					select {
					case <-ch:
					default:
						close(ch)
					}
				})
			}
			savedSettings, etag := getSchedulerSettings(t, h.client, h.baseURL)
			for id := range savedSettings.ModelLimits {
				savedSettings.ModelLimits[id] = 2
			}
			settingsBody, err := json.Marshal(map[string]any{"modelLimits": savedSettings.ModelLimits, "maxConcurrentToolRuns": savedSettings.ToolMaximum})
			if err != nil {
				t.Fatal(err)
			}
			request, err := http.NewRequest(http.MethodPut, h.baseURL+"/v1/operations/settings/scheduler", strings.NewReader(string(settingsBody)))
			if err != nil {
				t.Fatal(err)
			}
			request.Header.Set("Authorization", "Bearer "+publicToken)
			request.Header.Set("Content-Type", "application/json")
			request.Header.Set("If-Match", etag)
			response := do(t, h.client, request, http.StatusOK)
			response.Body.Close()
			project := createProjectResource(t, h.client, h.baseURL)
			source := []byte(`{"threshold":100}`)
			if seeded {
				source, err = os.ReadFile(filepath.Join(repoRoot(t), "tests/e2e/testdata/research-collection", materialName+".json"))
				if err != nil {
					t.Fatal(err)
				}
			}
			ref := uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "research", "source", "application/json", source)
			workflow := func(name string) map[string]any {
				var value map[string]any
				auditProgramGET(t, h.client, h.baseURL+"/v1/workflows/"+name+"/versions/1", &value)
				return value
			}
			producerContract := workflow("research-collection")
			selectorContract := workflow("research-collection-select")
			producers := []any{}
			for _, role := range roles {
				candidates := []string{"A"}
				if role == "role_right" {
					candidates = []string{"B"}
				}
				if scenario.single {
					candidates = []string{"A", "B"}
				}
				if scenario.generation {
					candidates = []string{}
				}
				producers = append(producers, map[string]any{"position": role, "workflow": "research-collection@1", "contractDigest": researchHash(researchCanonical(t, producerContract)), "role": role, "tokenAllowance": 25000000, "output": "result", "candidates": candidates})
			}
			purpose := "selection"
			checks := []string{"amount_99", "amount_100", "amount_101"}
			reserve := 1
			var selector any = map[string]any{"workflow": "research-collection-select@1", "contractDigest": researchHash(researchCanonical(t, selectorContract)), "output": "decision"}
			if scenario.generation {
				purpose = "generation"
				checks = []string{}
				selector = nil
				reserve = 0
			}
			plan := map[string]any{"schema": "research.assignment.v1", "id": "case_" + strings.ReplaceAll(scenario.name, "-", "_"), "projectId": project.ProjectID, "source": map[string]any{"ref": ref, "digest": researchHash(source)}, "purpose": purpose, "mode": scenario.mode, "deadline": time.Now().Add(180 * time.Second).Unix(), "pollLimit": 600, "requestAttempts": 3, "tokenBudget": 50000001, "measurementReserve": reserve, "producers": producers, "observations": []any{}, "checks": checks, "selector": selector, "reader": nil}
			if seeded {
				var material struct {
					Questions    []struct{ ID string }
					Observations []map[string]any
				}
				if err := json.Unmarshal(source, &material); err != nil {
					t.Fatal(err)
				}
				ids := []string{}
				for _, q := range material.Questions[:len(material.Questions)-len(material.Observations)] {
					ids = append(ids, q.ID)
				}
				plan["purpose"], plan["checks"], plan["observations"] = "seed", ids, material.Observations
				plan["selector"] = map[string]any{"workflow": "research-next@1", "output": "result", "actions": []string{alias}, "contractDigest": researchHash(researchCanonical(t, workflow("research-next")))}
			}
			work := t.TempDir()
			planPath := filepath.Join(work, "plan.json")
			encoded, err := json.Marshal(plan)
			if err != nil {
				t.Fatal(err)
			}
			if err = os.WriteFile(planPath, encoded, 0600); err != nil {
				t.Fatal(err)
			}
			driverURL := h.baseURL
			var lost sync.Once
			if scenario.name == "left-first" || seeded {
				target, err := url.Parse(h.baseURL)
				if err != nil {
					t.Fatal(err)
				}
				proxy := httputil.NewSingleHostReverseProxy(target)
				proxy.ModifyResponse = func(response *http.Response) error {
					if response.Request.Method == http.MethodPost && strings.HasSuffix(response.Request.URL.Path, "/runs") && response.StatusCode == http.StatusAccepted && (!seeded || strings.HasSuffix(response.Request.Header.Get("Idempotency-Key"), "-selector")) {
						lost.Do(func() {
							response.Body.Close()
							response.StatusCode = http.StatusServiceUnavailable
							response.Body = io.NopCloser(strings.NewReader("{}"))
							response.ContentLength = 2
							response.Header.Set("Content-Length", "2")
						})
					}
					return nil
				}
				server := httptest.NewServer(proxy)
				t.Cleanup(server.Close)
				driverURL = server.URL
			}
			driverContext, stopDriver := context.WithCancel(h.ctx)
			cmd := exec.CommandContext(driverContext, filepath.Join(repoRoot(t), "runtime/.venv/bin/python"), "-B", filepath.Join(repoRoot(t), "tools/researchcycle/assignment.py"), planPath, filepath.Join(work, "assignment"), "--url", driverURL)
			cmd.Env = mergedEnvironment(map[string]string{"CONTRACTOR_TOKEN": publicToken})
			var logs bytes.Buffer
			cmd.Stdout = &logs
			cmd.Stderr = &logs
			if err = cmd.Start(); err != nil {
				t.Fatal(err)
			}
			completed := make(chan error, 1)
			joined := make(chan struct{})
			go func() { completed <- cmd.Wait(); close(joined) }()
			t.Cleanup(func() { stopDriver(); <-joined })
			wait := func(ch <-chan struct{}) {
				t.Helper()
				select {
				case <-ch:
				case err := <-completed:
					t.Fatalf("driver stopped: %v %s", err, logs.String())
				case <-h.ctx.Done():
					t.Fatal("driver deadline")
				}
			}
			if scenario.mode == "concurrent" && scenario.slots == 2 {
				for _, role := range roles {
					wait(entered[role])
				}
			}
			if scenario.name == "cancel" {
				if err := cmd.Process.Signal(os.Interrupt); err != nil {
					t.Fatal(err)
				}
				select {
				case err := <-completed:
					if err == nil {
						t.Fatal("cancelled assignment succeeded")
					}
				case <-h.ctx.Done():
					t.Fatal("cancel did not join the driver")
				}
				raw, err := os.ReadFile(filepath.Join(work, "assignment/assignment.json"))
				if err != nil {
					t.Fatal(err)
				}
				var closed struct {
					State      string
					Unresolved []string
					Runs       map[string]struct {
						State  string
						Output any
					}
					Collected any
				}
				if err = json.Unmarshal(raw, &closed); err != nil || closed.State != "cancelled" || len(closed.Unresolved) != 0 || closed.Collected != nil || len(closed.Runs) != 2 {
					t.Fatalf("cancel closure: %s %v", raw, err)
				}
				for _, run := range closed.Runs {
					if run.State != "cancelled" || run.Output != nil {
						t.Fatalf("late result accepted: %s", raw)
					}
				}
				for {
					var snapshot struct {
						Allocations   []json.RawMessage
						RuntimeAgents []struct{ AvailableSlots int }
					}
					auditProgramGET(t, h.client, h.baseURL+"/v1/operations/snapshot", &snapshot)
					if len(snapshot.Allocations) == 0 && len(snapshot.RuntimeAgents) == 1 && snapshot.RuntimeAgents[0].AvailableSlots == scenario.slots {
						break
					}
					select {
					case <-h.ctx.Done():
						t.Fatal("cancelled allocations not released")
					case <-time.After(100 * time.Millisecond):
					}
				}
				assertProjectInventory(t, h, project.ProjectID, ref)
				return
			}
			first := scenario.first
			if scenario.slots == 1 && scenario.mode == "concurrent" {
				select {
				case <-entered["role_left"]:
					first = "role_left"
				case <-entered["role_right"]:
					first = "role_right"
				case err := <-completed:
					t.Fatalf("driver %v: %s", err, logs.String())
				case <-h.ctx.Done():
					t.Fatal("no producer")
				}
			}
			wait(entered[first])
			close(release[first])
			wait(done[first])
			for _, role := range roles {
				if role != first {
					wait(entered[role])
					close(release[role])
					wait(done[role])
				}
			}
			select {
			case err = <-completed:
				if err != nil {
					t.Fatalf("driver %v: %s", err, logs.String())
				}
			case <-h.ctx.Done():
				t.Fatal("driver did not close")
			}
			raw, err := os.ReadFile(filepath.Join(work, "assignment/assignment.json"))
			if err != nil {
				t.Fatal(err)
			}
			var log struct {
				State     string
				Collected collectedResearch
				Runs      map[string]struct {
					RunID  string
					Input  artifactRef
					Output struct{ Text string }
				}
			}
			if err = json.Unmarshal(raw, &log); err != nil || log.State != "complete" {
				t.Fatalf("unexpected assignment state %q: %v", log.State, err)
			}
			assertProjectInventory(t, h, project.ProjectID, ref)
			if seeded || !scenario.generation {
				run := log.Runs["selector"]
				log.Collected.assertHandoff(t, h, run.RunID, run.Input)
			}
			if seeded {
				actual := log.Collected.bytes(t)
				var state struct {
					Table struct {
						Versions []struct{ Key, Parent string }
					}
					Candidates   []struct{ Key, Producer string }
					Observations []json.RawMessage
				}
				if err := json.Unmarshal(actual, &state); err != nil || len(state.Candidates) != 4 || len(state.Table.Versions) != 4 || len(state.Observations) != 1 {
					t.Fatal("bad seed", err)
				}
				if state.Table.Versions[1].Parent != "P1_1" || state.Table.Versions[3].Parent != "P2_1" || state.Candidates[0].Producer != "role_left" || state.Candidates[2].Producer != "role_right" {
					t.Fatal("crossed parents", state.Candidates)
				}
				if selectionDigest != "" && selectionDigest != researchHash(actual) {
					t.Fatal("completion order affected seed")
				}
				selectionDigest = researchHash(actual)
				var d struct {
					Target, Reason, Action string
					Predictions            map[string]struct{ Value int }
				}
				if err := json.Unmarshal([]byte(log.Runs["selector"].Output.Text), &d); err != nil || d.Reason != "split_classes" || d.Action != alias || d.Target != want || len(d.Predictions) != 4 || d.Predictions["P1_1@1"].Value != left || d.Predictions["P2_1@1"].Value != right {
					t.Fatal(d, err)
				}
				var journal struct {
					Mutations map[string]struct{ Attempts int }
					Versions  []struct{ LocalId string }
				}
				if err := json.Unmarshal(raw, &journal); err != nil || len(log.Runs) != 3 || len(journal.Versions) != 4 || journal.Versions[0].LocalId != "A" || journal.Versions[2].LocalId != "A" || journal.Mutations[plan["id"].(string)+"-selector"].Attempts != 2 {
					t.Fatal("lost lineage or reconciliation", err)
				}
			} else if scenario.generation {
				actual := log.Collected.bytes(t)
				var list []map[string]any
				if err = json.Unmarshal(actual, &list); err != nil || len(list) != 4 || list[1]["id"] != "H2" || list[2]["id"] != "H2" || len(log.Runs) != 2 {
					t.Fatalf("list assembly: %s %v", actual, err)
				}
			} else {
				if selectionDigest != "" && selectionDigest != log.Collected.Digest {
					t.Fatal("equivalent deliveries changed canonical proposal bytes")
				}
				selectionDigest = log.Collected.Digest
				var decision struct{ Choice string }
				if err = json.Unmarshal([]byte(log.Runs["selector"].Output.Text), &decision); err != nil || decision.Choice != "amount_100" {
					t.Fatalf("decision %v %v", decision, err)
				}
			}
			for _, g := range gateways {
				if len(g.Failures()) != 0 || g.CompletedStages() != 1 {
					t.Fatal("producer scripts", g.Failures())
				}
			}
		})
	}
}
