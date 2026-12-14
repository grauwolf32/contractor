//go:build e2e

package e2e

import (
	"encoding/json"
	"fmt"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/jackc/pgx/v5/pgxpool"
)

const researchForecast = `{"schema":"contractor.research.proposals.v1","hypotheses":["extra_join","tail_drop","head_drop"],"observations":[],"checks":[{"id":"ALN","predictions":[2,0,1]},{"id":"ETL","predictions":[2,1,0]},{"id":"ILL","predictions":[3,1,1]}]}`

func installResearchFixture(t *testing.T, root string) {
	t.Helper()
	for source, target := range map[string]string{
		"workflow.yaml": "workflows/research-two-turn.yaml", "producer.yaml": "agent-templates/research_producer.yaml", "meter.yaml": "agent-templates/research_meter.yaml",
	} {
		raw, err := os.ReadFile(filepath.Join(repoRoot(t), "tests/e2e/testdata/research-cycle", source))
		if err != nil {
			t.Fatal(err)
		}
		if err = os.WriteFile(filepath.Join(root, target), raw, 0600); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(root, "instructions/research-fixture.md"), []byte("Use only the prepared inputs and the requested bounded tools. Publish the exact requested outputs. A stop is not an accepted conclusion."), 0600); err != nil {
		t.Fatal(err)
	}
}

func researchMeterStage(turn int) domainGatewayStage {
	return researchMeterScript(fmt.Sprint("measure", turn))
}

func researchMeterScript(namespace string) domainGatewayStage {
	return domainGatewayStage{name: namespace, tools: []string{"exec_command", "write_artifact"}, steps: []domainGatewayStep{
		toolGatewayStep("exec_command", fixedArguments(map[string]any{"command": "python3 -B driver/measure.py", "cwd": "", "timeout_seconds": 30})),
		toolGatewayStep("write_artifact", fixedArguments(map[string]any{"namespace": namespace, "name": "measurement", "source_path": "measurement.json", "media_type": "application/json"})),
		finalGatewayStep("Bounded measurement recorded", map[string]domainArtifactBinding{"measurement": {namespace: namespace, name: "measurement"}}),
	}}
}

func TestResearchTwoTurnAcrossProductionProcesses(t *testing.T) {
	image := os.Getenv("CONTRACTOR_TEST_PODMAN_IMAGE")
	if !strings.Contains(image, "@sha256:") {
		t.Fatal("CONTRACTOR_TEST_PODMAN_IMAGE must name the preinstalled sandbox image")
	}
	t.Setenv("CONTRACTOR_PODMAN_ENABLED", "true")
	t.Setenv("CONTRACTOR_PODMAN_IMAGE", image)
	t.Setenv("CONTRACTOR_PODMAN_OWNER", "research-turn-"+randomHex(t, 8))
	for _, control := range []bool{false, true} {
		t.Run(fmt.Sprint("control-", control), func(t *testing.T) {
			producer := domainGatewayStage{name: "producer", tools: []string{"write_text_artifact"}, steps: []domainGatewayStep{
				toolGatewayStep("write_text_artifact", fixedArguments(map[string]any{"name": "proposals", "media_type": "application/json", "text": researchForecast})),
				finalGatewayStep("Forecasts prepared", map[string]domainArtifactBinding{"proposals": {namespace: "producer", name: "proposals"}}),
			}}
			h := startConfiguredFindingsHarness(t, []domainGatewayStage{producer, researchMeterStage(1), researchMeterStage(2)}, func(root string) { installResearchFixture(t, root) })
			files := map[string][]byte{}
			for _, name := range []string{"field.py", "experiment.py", "policy.py", "strategies.py"} {
				raw, err := os.ReadFile(filepath.Join(repoRoot(t), "tools/researchcycle", name))
				if err != nil {
					t.Fatal(err)
				}
				files[name] = raw
			}
			adapter, err := os.ReadFile(filepath.Join(repoRoot(t), "tests/e2e/testdata/research-cycle/measure.py"))
			if err != nil {
				t.Fatal(err)
			}
			files["measure.py"] = adapter
			subject, err := os.ReadFile(filepath.Join(repoRoot(t), "tests/e2e/testdata/research-cycle/subject.py"))
			if err != nil {
				t.Fatal(err)
			}
			if control {
				subject = append(subject, []byte("\n_original = measure\ndef measure(op, current, content):\n    return _original(op, current, content) + ('\\n' if op == 'A' else '')\n")...)
			}
			files["subject.py"] = subject
			input := uploadProjectArtifact(t, h.client, h.baseURL, "research-source", "application/zip", auditProgramZip(t, files))
			run := createWorkflowRun(t, h.client, h.baseURL, "research-two-turn@1", "research-two-turn", input)
			status := waitForFindingsRun(t, h, run, "succeeded")
			output := func(name string) []byte {
				raw, media := download(t, h.client, h.baseURL+"/v1/runs/"+url.PathEscape(run)+"/outputs/"+name)
				if media != "application/json" {
					t.Fatal(media)
				}
				return raw
			}
			for turn, want := range []string{"ALN", map[bool]string{false: "ETL", true: "ILL"}[control]} {
				var decision struct{ Kind, Choice string }
				if err = json.Unmarshal(output(fmt.Sprint("decision", turn+1)), &decision); err != nil || decision.Kind != "observe" || decision.Choice != want {
					t.Fatalf("turn %d: %+v %v", turn, decision, err)
				}
			}
			var updated struct {
				Observations []struct {
					ID          string
					Observed    int
					Predictions []int
				}
				Checks []json.RawMessage
			}
			if err = json.Unmarshal(output("proposals2"), &updated); err != nil || len(updated.Observations) != 2 || len(updated.Checks) != 1 || updated.Observations[0].ID != "ALN" || updated.Observations[0].Observed != map[bool]int{false: 1, true: 2}[control] {
				t.Fatalf("measured evidence: %+v %v", updated, err)
			}
			var calls int64
			for _, attempt := range status.Attempts {
				if strings.HasPrefix(attempt.Stage, "select") || strings.HasPrefix(attempt.Stage, "archive") || strings.HasPrefix(attempt.Stage, "update") {
					if attempt.Metrics != nil {
						t.Fatal("Server operation acquired model metrics")
					}
				} else if attempt.Metrics == nil {
					t.Fatal("Worker accounting absent")
				} else {
					calls += attempt.Metrics.ModelCalls
				}
			}
			if len(status.Attempts) != 9 || calls != int64(h.gateway.Calls()) || h.gateway.CompletedStages() != 3 || len(h.gateway.Failures()) != 0 {
				t.Fatalf("incorrect execution/accounting: attempts %d calls %d/%d failures %v", len(status.Attempts), calls, h.gateway.Calls(), h.gateway.Failures())
			}
			pool, err := pgxpool.New(h.ctx, h.databaseURL)
			if err != nil {
				t.Fatal(err)
			}
			defer pool.Close()
			var count int
			if err = pool.QueryRow(h.ctx, `SELECT count(*) FROM stage_allocations a JOIN stage_executions s USING (stage_execution_id) WHERE s.run_id=$1 AND s.stage_name LIKE 'select%'`, run).Scan(&count); err != nil || count != 0 {
				t.Fatalf("selector allocation %d: %v", count, err)
			}
		})
	}
}
