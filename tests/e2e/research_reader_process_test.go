//go:build e2e

package e2e

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/http/httputil"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func installResearchReader(t *testing.T, root string) {
	t.Helper()
	installResearchCollection(t, root)
	for from, to := range map[string]string{
		"reader.yaml":          "agent-templates/research_reader.yaml",
		"reader-workflow.yaml": "workflows/research_reader.yaml",
		"reader.md":            "instructions/research-reader.md",
	} {
		raw, err := os.ReadFile(filepath.Join(repoRoot(t), "tests/e2e/testdata/research-collection", from))
		if err != nil {
			t.Fatal(err)
		}
		if err = os.WriteFile(filepath.Join(root, to), raw, 0600); err != nil {
			t.Fatal(err)
		}
	}
}

func researchReadScript(generation bool) domainGatewayStage {
	pages := 1
	if generation {
		pages = 4
	}
	steps := []domainGatewayStep{}
	for page := 0; page < pages; page++ {
		steps = append(steps, toolGatewayStep("read_file", func(request map[string]any) (map[string]any, error) {
			if page == 0 {
				messages, err := json.Marshal(request["messages"])
				if err != nil {
					return nil, err
				}
				if regexp.MustCompile(`(?:at least |above |amount_)[0-9]+`).Match(messages) {
					return nil, fmt.Errorf("input content appeared before read_file")
				}
			}
			args := map[string]any{"path": "materials/collected.json", "max_lines": 1, "with_line_numbers": false}
			replies := findingsToolResponses(request, "read_file")
			if len(replies) != page {
				return nil, fmt.Errorf("missing prior page")
			}
			if page != 0 {
				cursor, ok := replies[page-1]["nextCursor"].(string)
				if !ok || cursor == "" {
					return nil, fmt.Errorf("missing actual cursor")
				}
				args["cursor"] = cursor
			}
			return args, nil
		}))
	}
	steps = append(steps, toolGatewayStep("write_report", func(request map[string]any) (map[string]any, error) {
		replies := findingsToolResponses(request, "read_file")
		if len(replies) != pages || replies[pages-1]["nextCursor"] != nil {
			return nil, fmt.Errorf("incomplete document")
		}
		var raw bytes.Buffer
		for _, reply := range replies {
			lines, ok := reply["lines"].([]any)
			if !ok {
				return nil, fmt.Errorf("no delivered lines")
			}
			for _, value := range lines {
				row, ok := value.(map[string]any)
				if !ok {
					return nil, fmt.Errorf("bad row")
				}
				text, ok := row["text"].(string)
				if !ok {
					return nil, fmt.Errorf("no delivered text")
				}
				raw.WriteString(text)
				switch row["newline"] {
				case "lf":
					raw.WriteByte('\n')
				case "crlf":
					raw.WriteString("\r\n")
				case "cr":
					raw.WriteByte('\r')
				case "none":
				default:
					return nil, fmt.Errorf("unknown newline")
				}
			}
		}
		question := ""
		if generation {
			var rules []struct{ ID, Rule string }
			if err := json.Unmarshal(raw.Bytes(), &rules); err != nil || len(rules) != 4 || rules[1].ID != "H2" || rules[2].ID != "H2" {
				return nil, fmt.Errorf("contributions or duplicates lost")
			}
			var inclusive, exclusive int
			if _, err := fmt.Sscanf(rules[0].Rule, "at least %d", &inclusive); err != nil {
				return nil, err
			}
			if _, err := fmt.Sscanf(rules[3].Rule, "above %d", &exclusive); err != nil || inclusive != exclusive {
				return nil, fmt.Errorf("different thresholds")
			}
			question = fmt.Sprintf("amount_%d", inclusive)
		} else {
			var table struct {
				Checks []struct {
					ID          string
					Predictions []int
				}
				Hypotheses []string
			}
			if err := json.Unmarshal(raw.Bytes(), &table); err != nil || len(table.Checks) != 3 || strings.Join(table.Hypotheses, ",") != "A,B" {
				return nil, fmt.Errorf("invalid forecast table")
			}
			if len(table.Checks[0].Predictions) != 2 || table.Checks[0].Predictions[0] != 0 || table.Checks[0].Predictions[1] != 0 {
				return nil, fmt.Errorf("zero values lost")
			}
			for _, row := range table.Checks {
				if len(row.Predictions) != 2 {
					return nil, fmt.Errorf("missing forecast")
				}
				if row.Predictions[0] == 1 && row.Predictions[1] == 0 {
					question = row.ID
				}
			}
		}
		if question == "" {
			return nil, fmt.Errorf("no distinction")
		}
		return map[string]any{"text": fmt.Sprintf("Check %s: the inclusive rule predicts 1 and the exclusive rule 0.\nRead digest: %s\n", question, researchHash(raw.Bytes()))}, nil
	}), finalGatewayStep("Interpretation published", map[string]domainArtifactBinding{"report": {namespace: "reader", name: "report"}}))
	return domainGatewayStage{name: "reader", tools: []string{"read_file", "write_report"}, steps: steps}
}

func TestResearchReaderAcrossProductionProcesses(t *testing.T) {
	for _, scenario := range []struct {
		name               string
		threshold          int
		generation, cancel bool
	}{
		{"list-100", 100, true, false}, {"list-200", 200, true, false}, {"table", 100, false, false}, {"cancel", 100, true, true},
	} {
		t.Run(scenario.name, func(t *testing.T) {
			entered, release := make(chan struct{}), make(chan struct{})
			var once sync.Once
			stages := []domainGatewayStage{researchProducerScript("role_left", scenario.generation, false), researchProducerScript("role_right", scenario.generation, false), researchReadScript(scenario.generation)}
			h := startConfiguredFindingsHarness(t, stages, func(root string) { installResearchReader(t, root) }, func(h *findingsHarness) {
				handler := h.gateway.server.Config.Handler
				h.gateway.server.Config.Handler = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					raw, err := io.ReadAll(io.LimitReader(r.Body, 4<<20))
					r.Body.Close()
					if err != nil {
						http.Error(w, "read", 500)
						return
					}
					r.Body = io.NopCloser(bytes.NewReader(raw))
					var request struct {
						Tools []struct{ Function struct{ Name string } }
					}
					if err = json.Unmarshal(raw, &request); err != nil {
						http.Error(w, "json", 400)
						return
					}
					readerRequest := false
					for _, tool := range request.Tools {
						if tool.Function.Name == "write_report" {
							readerRequest = true
						}
					}
					if readerRequest {
						once.Do(func() { close(entered) })
						select {
						case <-release:
						case <-r.Context().Done():
							return
						}
					}
					handler.ServeHTTP(w, r)
				})
			})
			t.Cleanup(func() {
				select {
				case <-release:
				default:
					close(release)
				}
			})
			project := createProjectResource(t, h.client, h.baseURL)
			source := []byte(fmt.Sprintf(`{"threshold":%d}`, scenario.threshold))
			ref := uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "research", "source", "application/json", source)
			contract := func(name string) string {
				var wf map[string]any
				auditProgramGET(t, h.client, h.baseURL+"/v1/workflows/"+name+"/versions/1", &wf)
				return researchHash(researchCanonical(t, wf))
			}
			producerDigest := contract("research-collection")
			producers := []any{}
			for i, role := range []string{"role_left", "role_right"} {
				candidates := []string{[]string{"A", "B"}[i]}
				if scenario.generation {
					candidates = []string{}
				}
				producers = append(producers, map[string]any{"position": role, "workflow": "research-collection@1", "contractDigest": producerDigest, "role": role, "tokenAllowance": 25000000, "output": "result", "candidates": candidates})
			}
			purpose, reserve := "selection", 1
			checks := []string{"amount_99", "amount_100", "amount_101"}
			if scenario.generation {
				purpose = "generation"
				reserve = 0
				checks = []string{}
			}
			plan := map[string]any{"schema": "research.assignment.v1", "id": "consumer", "projectId": project.ProjectID, "source": map[string]any{"ref": ref, "digest": researchHash(source)}, "purpose": purpose, "mode": "serial", "deadline": time.Now().Add(180 * time.Second).Unix(), "pollLimit": 600, "requestAttempts": 3, "tokenBudget": 75000001, "measurementReserve": reserve, "producers": producers, "observations": []any{}, "checks": checks, "selector": nil, "reader": map[string]any{"workflow": "research-collection-read@1", "contractDigest": contract("research-collection-read"), "tokenAllowance": 25000000, "output": "report"}}
			work := t.TempDir()
			planPath := filepath.Join(work, "plan.json")
			if err := os.WriteFile(planPath, researchCanonical(t, plan), 0600); err != nil {
				t.Fatal(err)
			}
			var readerPosts atomic.Int32
			target, err := url.Parse(h.baseURL)
			if err != nil {
				t.Fatal(err)
			}
			proxy := httputil.NewSingleHostReverseProxy(target)
			proxy.ModifyResponse = func(response *http.Response) error {
				if response.Request.Method == http.MethodPost && response.Request.Header.Get("Idempotency-Key") == "consumer-reader" && response.StatusCode == http.StatusAccepted {
					n := readerPosts.Add(1)
					if scenario.name == "list-100" && n == 1 {
						response.Body.Close()
						response.StatusCode = http.StatusServiceUnavailable
						response.Body = io.NopCloser(strings.NewReader("{}"))
						response.ContentLength = 2
						response.Header.Set("Content-Length", "2")
					}
				}
				return nil
			}
			server := httptest.NewServer(proxy)
			t.Cleanup(server.Close)
			ctx, cancel := context.WithCancel(h.ctx)
			cmd := exec.CommandContext(ctx, filepath.Join(repoRoot(t), "runtime/.venv/bin/python"), "-B", filepath.Join(repoRoot(t), "tools/researchcycle/assignment.py"), planPath, filepath.Join(work, "assignment"), "--url", server.URL)
			cmd.Env = mergedEnvironment(map[string]string{"CONTRACTOR_TOKEN": publicToken})
			var logs bytes.Buffer
			cmd.Stdout = &logs
			cmd.Stderr = &logs
			if err = cmd.Start(); err != nil {
				cancel()
				t.Fatal(err)
			}
			completed, joined := make(chan error, 1), make(chan struct{})
			go func() { completed <- cmd.Wait(); close(joined) }()
			t.Cleanup(func() { cancel(); <-joined })
			select {
			case <-entered:
			case err = <-completed:
				t.Fatalf("driver %v: %s", err, logs.String())
			case <-h.ctx.Done():
				t.Fatal("reader never started")
			}
			type runRecord struct {
				RunID, State string
				Input        artifactRef
				Output       struct {
					Ref    artifactRef
					Digest string
				}
				Cost     json.RawMessage
				Attempts []struct {
					Stage   string
					Metrics struct{ TotalTokens int64 }
				}
			}
			type journal struct {
				State, CollectionState, ConsumerState string
				Unresolved                            []string
				Collected                             collectedResearch
				Runs                                  map[string]runRecord
			}
			readLog := func() journal {
				t.Helper()
				raw, err := os.ReadFile(filepath.Join(work, "assignment/assignment.json"))
				if err != nil {
					t.Fatal(err)
				}
				var log journal
				if err = json.Unmarshal(raw, &log); err != nil {
					t.Fatal(err)
				}
				return log
			}
			for readLog().Runs["reader"].RunID == "" {
				select {
				case <-h.ctx.Done():
					t.Fatal("reader acknowledgement not reconciled")
				case <-time.After(100 * time.Millisecond):
				}
			}
			pinned := readLog().Collected
			// Even a user edit to the source during interpretation cannot change the collection.
			assertProjectInventory(t, h, project.ProjectID, ref)
			request, err := http.NewRequestWithContext(h.ctx, http.MethodPut, h.baseURL+"/v1/projects/"+project.ProjectID+"/artifacts/research/"+ref.Name, strings.NewReader("[]"))
			if err != nil {
				t.Fatal(err)
			}
			request.Header.Set("Authorization", "Bearer "+publicToken)
			request.Header.Set("Content-Type", "application/json")
			request.Header.Set("If-Match", fmt.Sprintf("%q", *ref.Revision))
			response := do(t, h.client, request, http.StatusOK)
			var edited struct {
				Artifact  artifactRef
				MediaType string
				Size      int64
			}
			decodeResponse(t, response, &edited)
			response.Body.Close()
			if edited.MediaType != "application/json" || edited.Size != 2 {
				t.Fatal("wrong replacement input metadata")
			}
			if scenario.cancel {
				if err = cmd.Process.Signal(os.Interrupt); err != nil {
					t.Fatal(err)
				}
			} else {
				close(release)
			}
			select {
			case err = <-completed:
			case <-h.ctx.Done():
				t.Fatal("driver did not join")
			}
			log := readLog()
			if log.CollectionState != "complete" || log.Collected.Digest != pinned.Digest || len(log.Runs) != 3 {
				t.Fatalf("collection changed: %s", logs.String())
			}
			reader := log.Runs["reader"]
			assertProjectInventory(t, h, project.ProjectID, ref, edited.Artifact)
			if scenario.cancel {
				if err == nil || log.State != "cancelled" || log.ConsumerState != "cancelled" || reader.State != "cancelled" || len(log.Unresolved) != 0 {
					t.Fatalf("cancellation: %v %s", err, logs.String())
				}
				waitResearchRelease(t, h)
				return
			}
			if err != nil || log.State != "complete" || log.ConsumerState != "complete" || reader.Input.Revision == nil || len(reader.Cost) == 0 || len(reader.Attempts) != 2 || reader.Attempts[0].Stage != "handoff" || reader.Attempts[1].Stage != "interpret" || reader.Attempts[1].Metrics.TotalTokens <= 0 {
				t.Fatalf("reader delivery: %v %s", err, logs.String())
			}
			log.Collected.assertHandoff(t, h, reader.RunID, reader.Input)
			report, media := download(t, h.client, h.baseURL+"/v1/runs/"+reader.RunID+"/outputs/report")
			if media != "text/markdown" || !bytes.Contains(report, []byte(fmt.Sprintf("Check amount_%d:", scenario.threshold))) || !bytes.Contains(report, []byte("Read digest: "+pinned.Digest)) {
				t.Fatalf("report did not use exact contributions: %s", report)
			}
			wantPosts := int32(1)
			if scenario.name == "list-100" {
				wantPosts = 2
			}
			if readerPosts.Load() != wantPosts || h.gateway.CompletedStages() != 3 || len(h.gateway.Failures()) != 0 {
				t.Fatal("duplicate reader or script failure", readerPosts.Load(), h.gateway.Failures())
			}
			again := exec.CommandContext(h.ctx, cmd.Path, cmd.Args[1:]...)
			again.Env = cmd.Env
			if out, err := again.CombinedOutput(); err != nil {
				t.Fatalf("replay %v %s", err, out)
			}
			if readerPosts.Load() != wantPosts || h.gateway.CompletedStages() != 3 {
				t.Fatal("replay resubmitted producers or reader")
			}
		})
	}
}

func waitResearchRelease(t *testing.T, h *findingsHarness) {
	t.Helper()
	for {
		var snapshot struct {
			Allocations   []json.RawMessage
			RuntimeAgents []struct{ AvailableSlots int }
		}
		auditProgramGET(t, h.client, h.baseURL+"/v1/operations/snapshot", &snapshot)
		if len(snapshot.Allocations) == 0 && len(snapshot.RuntimeAgents) == 1 && snapshot.RuntimeAgents[0].AvailableSlots == 1 {
			return
		}
		select {
		case <-h.ctx.Done():
			t.Fatal("consumer allocation not released")
		case <-time.After(100 * time.Millisecond):
		}
	}
}
