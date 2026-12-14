//go:build e2e

package e2e

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/jackc/pgx/v5/pgxpool"
)

func TestWorkflowRepeatAcrossProductionProcesses(t *testing.T) {
	image := os.Getenv("CONTRACTOR_TEST_PODMAN_IMAGE")
	if !strings.Contains(image, "@sha256:") {
		t.Fatal("CONTRACTOR_TEST_PODMAN_IMAGE must name the preinstalled sandbox image")
	}
	t.Setenv("CONTRACTOR_PODMAN_ENABLED", "true")
	t.Setenv("CONTRACTOR_PODMAN_IMAGE", image)
	t.Setenv("CONTRACTOR_PODMAN_OWNER", "research-repeat-"+randomHex(t, 8))
	for _, scenario := range []string{"f01-restart", "numeric", "stop", "stop-after-observation", "cancel"} {
		t.Run(scenario, func(t *testing.T) {
			forecast := researchForecast
			if scenario != "f01-restart" {
				forecast = `{"schema":"contractor.research.proposals.v1","hypotheses":["sum","sum_plus_one"],"observations":[],"checks":[{"id":"pair_a","predictions":[3,4]},{"id":"pair_b","predictions":[5,6]},{"id":"pair_c","predictions":[7,8]}]}`
			}
			if scenario == "stop" {
				forecast = `{"schema":"contractor.research.proposals.v1","hypotheses":["sum","sum_plus_one"],"observations":[],"checks":[]}`
			}
			if scenario == "stop-after-observation" {
				forecast = `{"schema":"contractor.research.proposals.v1","hypotheses":["sum","sum_plus_one"],"observations":[],"checks":[{"id":"pair_a","predictions":[3,4]},{"id":"pair_b","predictions":[5,5]}]}`
			}
			producer := domainGatewayStage{name: "producer", tools: []string{"write_text_artifact"}, steps: []domainGatewayStep{
				toolGatewayStep("write_text_artifact", fixedArguments(map[string]any{"name": "proposals", "media_type": "application/json", "text": forecast})),
				finalGatewayStep("Forecasts prepared", map[string]domainArtifactBinding{"proposals": {namespace: "producer", name: "proposals"}}),
			}}
			scripts := []domainGatewayStage{producer}
			if scenario != "stop" {
				measurements := 3
				if scenario == "stop-after-observation" {
					measurements = 1
				}
				for i := 1; i <= measurements; i++ {
					scripts = append(scripts, researchMeterScript(fmt.Sprintf("r%d_measure", i)))
				}
			}
			entered, release := make(chan struct{}), make(chan struct{})
			var once sync.Once
			h := startConfiguredFindingsHarness(t, scripts, func(root string) {
				installResearchFixture(t, root)
				data, err := os.ReadFile(filepath.Join(repoRoot(t), "tests/e2e/testdata/research-cycle/repeat-workflow.yaml"))
				if err != nil {
					t.Fatal(err)
				}
				if err = os.WriteFile(filepath.Join(root, "workflows/repeat.yaml"), data, 0600); err != nil {
					t.Fatal(err)
				}
			}, func(h *findingsHarness) {
				if scenario != "f01-restart" && scenario != "cancel" {
					return
				}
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
					if json.Unmarshal(raw, &request) != nil {
						http.Error(w, "json", 400)
						return
					}
					meter := false
					for _, tool := range request.Tools {
						meter = meter || tool.Function.Name == "exec_command"
					}
					if meter {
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
			files := map[string][]byte{}
			fixture := filepath.Join(repoRoot(t), "tests/e2e/testdata/research-cycle")
			adapter := "measure-numeric.py"
			if scenario == "f01-restart" {
				adapter = "measure.py"
				for _, name := range []string{"field.py", "experiment.py", "policy.py", "strategies.py"} {
					raw, err := os.ReadFile(filepath.Join(repoRoot(t), "tools/researchcycle", name))
					if err != nil {
						t.Fatal(err)
					}
					files[name] = raw
				}
				raw, err := os.ReadFile(filepath.Join(fixture, "subject.py"))
				if err != nil {
					t.Fatal(err)
				}
				files["subject.py"] = raw
			} else {
				files["samples.json"] = []byte(`{"pair_a":[1,2],"pair_b":[2,3],"pair_c":[3,4]}`)
			}
			raw, err := os.ReadFile(filepath.Join(fixture, adapter))
			if err != nil {
				t.Fatal(err)
			}
			files["measure.py"] = raw
			source := uploadProjectArtifact(t, h.client, h.baseURL, "repeat-source", "application/zip", auditProgramZip(t, files))
			run := createWorkflowRun(t, h.client, h.baseURL, "research-cycle@1", "research-cycle", source)
			if scenario == "f01-restart" || scenario == "cancel" {
				select {
				case <-entered:
				case <-h.ctx.Done():
					t.Fatal("measurement Worker did not start")
				}
				if scenario == "cancel" {
					cancelWorkflowRun(t, h.client, h.baseURL, run)
					close(release)
					status := waitForFindingsRun(t, h, run, "cancelled")
					for _, attempt := range status.Attempts {
						if strings.HasPrefix(attempt.Stage, "r2_") || attempt.Stage == "r1_update" {
							t.Fatal("cancelled measurement advanced the repeat")
						}
					}
					waitResearchRelease(t, h)
					return
				}
				repeatPauseQueue(t, h, true)
				close(release)
				pool, err := pgxpool.New(h.ctx, h.databaseURL)
				if err != nil {
					t.Fatal(err)
				}
				defer pool.Close()
				for {
					// Queue pause defers progression, while the validated candidate is durable.
					var accepted bool
					err = pool.QueryRow(h.ctx, `SELECT EXISTS (SELECT 1 FROM stage_executions WHERE run_id=$1 AND stage_name='r1_measure' AND state='finalizing' AND candidate_stage_result IS NOT NULL)`, run).Scan(&accepted)
					if err != nil {
						t.Fatal(err)
					}
					if accepted {
						break
					}
					select {
					case <-h.ctx.Done():
						t.Fatal("first measurement candidate was not persisted")
					case <-time.After(100 * time.Millisecond):
					}
				}
				// Restart between iterations, after bounded report collection and release.
				// Stopping at candidate persistence can legitimately interrupt final telemetry.
				waitResearchRelease(t, h)
				h.restartServer()
				queue, _ := basicAuditRequest(t, h, http.MethodGet, "/v1/queue/control", nil, "", 0, http.StatusOK)
				if queue["paused"] != true {
					t.Fatal("restart lost queue pause")
				}
				repeatPauseQueue(t, h, false)
			}
			status := waitForFindingsRun(t, h, run, "succeeded")
			data, media := download(t, h.client, h.baseURL+"/v1/runs/"+run+"/outputs/result")
			if media != "application/json" {
				t.Fatal(media)
			}
			var result struct {
				Observations []struct {
					ID          string
					Observed    int
					Predictions []int
				}
				Checks []json.RawMessage
			}
			if err = json.Unmarshal(data, &result); err != nil {
				t.Fatal(err)
			}
			expected, attempts, workers, exit := 3, 14, 4, "r3_exhausted"
			if scenario == "stop" {
				expected, attempts, workers, exit = 0, 3, 1, "r1_stopped"
			}
			remaining := 0
			if scenario == "stop-after-observation" {
				expected, attempts, workers, exit, remaining = 1, 7, 2, "r2_stopped", 1
				if len(result.Observations) != 1 || len(result.Checks) != 1 || result.Observations[0].ID != "pair_a" || result.Observations[0].Observed != 3 || !bytes.Equal(result.Checks[0], []byte(`{"id":"pair_b","predictions":[5,5]}`)) {
					t.Fatal("stop exit did not preserve the accepted observation and remaining check")
				}
				if len(result.Observations[0].Predictions) != 2 || result.Observations[0].Predictions[0] != 3 || result.Observations[0].Predictions[1] != 4 {
					t.Fatal("stop exit changed the original predictions")
				}
			}
			if len(result.Observations) != expected || len(result.Checks) != remaining || len(status.Attempts) != attempts || h.gateway.CompletedStages() != workers || len(h.gateway.Failures()) != 0 {
				t.Fatalf("repeat accounting: observations=%d attempts=%d workers=%d failures=%v", len(result.Observations), len(status.Attempts), h.gateway.CompletedStages(), h.gateway.Failures())
			}
			seen := map[string]bool{}
			foundExit := false
			var calls int64
			for _, attempt := range status.Attempts {
				if seen[attempt.Stage] {
					t.Fatal("accepted iteration replayed")
				}
				seen[attempt.Stage] = true
				foundExit = foundExit || attempt.Stage == exit
				if attempt.Metrics != nil {
					calls += attempt.Metrics.ModelCalls
				}
			}
			if !foundExit || calls != int64(h.gateway.Calls()) {
				t.Fatalf("exit or native metrics mismatch: exit=%t calls=%d gateway=%d", foundExit, calls, h.gateway.Calls())
			}
			if scenario == "stop-after-observation" && (seen["r2_archive"] || seen["r2_measure"] || seen["r2_update"]) {
				t.Fatal("stop dispatched another measurement")
			}
			waitResearchRelease(t, h)
			if scenario == "numeric" {
				for i, observation := range result.Observations {
					if observation.Observed != 3+2*i || observation.Predictions[0] != observation.Observed {
						t.Fatal("numeric adapter lost original forecasts")
					}
				}
			}
			if scenario == "f01-restart" && result.Observations[0].Observed != 1 {
				t.Fatal("F01 measurement changed")
			}
		})
	}
}

func repeatPauseQueue(t *testing.T, h *findingsHarness, paused bool) {
	t.Helper()
	_, headers := basicAuditRequest(t, h, http.MethodGet, "/v1/queue/control", nil, "", 0, http.StatusOK)
	request, err := http.NewRequestWithContext(h.ctx, http.MethodPut, h.baseURL+"/v1/queue/control", strings.NewReader(fmt.Sprintf(`{"paused":%t}`, paused)))
	if err != nil {
		t.Fatal(err)
	}
	request.Header.Set("Authorization", "Bearer "+publicToken)
	request.Header.Set("Content-Type", "application/json")
	request.Header.Set("If-Match", headers.Get("ETag"))
	response := do(t, h.client, request, http.StatusOK)
	response.Body.Close()
}
