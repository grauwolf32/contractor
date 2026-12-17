//go:build e2e

package e2e

import (
	"archive/zip"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/api/v1alpha1/runtimepb"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/jackc/pgx/v5/pgxpool"
)

// Only the replies are scripted. Model-visible inputs, commands and publications
// cross the ordinary Worker boundaries, including the lost directory receipt.
type strategyControl struct {
	Strategy, Helper, Reports map[string]string
	Commands                  []string
	Inventory                 string
}

const mathDataPin = "sha256:43c71211319363068d29ed5c9ba032bb145cae2a45eb5fe70b138ba646ea1ed5"

func TestStrategyReplayAcrossProductionProcesses(t *testing.T) {
	for _, incomplete := range []bool{false, true} {
		name, want := "complete", "succeeded"
		if incomplete {
			name, want = "missing-module", "failed"
		}
		t.Run(name, func(t *testing.T) {
			study := filepath.Join(repoRoot(t), "tests/e2e/testdata/strategy-replay")
			fixture := filepath.Join(repoRoot(t), "runtime/tests/fixtures/math-data")
			root := t.TempDir()
			args := []string{"-B", filepath.Join(study, "verify_workflow.py"), "--prepare", root}
			if incomplete {
				args = append(args, "--incomplete")
			}
			raw, err := exec.CommandContext(t.Context(), "python3", args...).CombinedOutput()
			if err != nil {
				t.Fatalf("prepare control: %v: %s", err, raw)
			}
			var script strategyControl
			if err = json.Unmarshal(raw, &script); err != nil {
				t.Fatal(err)
			}
			owner := "strategy-" + randomHex(t, 8)
			advance := make(chan func() error, 1)
			stages := script.stages(t.Context(), owner, incomplete, advance)
			var lost atomic.Pointer[string]
			h := startFindingsHarnessWithBudget(t, stages, false, 4*time.Minute, func(config string) {
				if err := os.CopyFS(config, os.DirFS(filepath.Join(study, "catalog"))); err != nil {
					t.Fatal(err)
				}
				env := strategyFile(t, filepath.Join(fixture, "operator/sandbox-environments.json"))
				if err := os.WriteFile(filepath.Join(config, "sandbox-environments.json"), env, 0600); err != nil {
					t.Fatal(err)
				}
			}, func(h *findingsHarness) {
				h.runtimeExtraArguments = []string{"--podman-enabled", "true", "--podman-network-enabled", "false", "--podman-owner", owner,
					"--podman-image", os.Getenv("CONTRACTOR_TEST_PODMAN_IMAGE"), "--podman-image-policy", filepath.Join(fixture, "image-policy.json")}
				if incomplete {
					return
				}
				h.proxyPrivateAPI(func(resp *http.Response) error {
					if resp.Request.URL.Path != runtimepb.Artifact_Write_FullMethodName {
						return nil
					}
					metadata, err := privateArtifactRPCMetadata(resp)
					if err != nil || metadata == nil {
						return err
					}
					ref := metadata.GetArtifact()
					revision := ref.GetRevision()
					if ref.GetNamespace() == "author" && ref.GetName() == "strategy" && lost.CompareAndSwap(nil, &revision) {
						_ = resp.Body.Close()
						return errors.New("controlled loss of committed directory acknowledgement")
					}
					return nil
				})
			})
			project := createProjectResource(t, h.client, h.baseURL).ProjectID
			inputs := map[string]artifactRef{}
			for _, slot := range []string{"prices", "kit"} {
				data := strategyFile(t, filepath.Join(root, slot+".zip"))
				ref := uploadProjectScopeArtifact(t, h.client, h.baseURL, project, "sources", slot, "application/zip", data)
				inputs[slot] = ref
				t.Logf("Project %s sources/%s@%s sha256=%x", project, slot, *ref.Revision, sha256.Sum256(data))
			}
			// Advance after the last author publication, before the final
			// model reply can allow Scheduler to accept the first Stage.
			replacement := auditProgramZip(t, map[string][]byte{"changed.txt": []byte("outside the Run")})
			advance <- func() error { return advanceStrategyPrices(h, project, *inputs["prices"].Revision, replacement) }
			body, err := json.Marshal(map[string]any{"workflow": "strategy-replay@1", "parameters": map[string]string{}, "artifacts": inputs})
			if err != nil {
				t.Fatal(err)
			}
			run := postProjectRun(t, h.client, h.baseURL, project, "strategy-"+name, body, false)
			status := waitForFindingsRun(t, h, run, want)
			waitResearchRelease(t, h)
			if h.gateway.CompletedStages() != len(stages) || len(h.gateway.Failures()) != 0 || (lost.Load() == nil) != incomplete {
				t.Fatalf("scripts=%d failures=%v lost=%v", h.gateway.CompletedStages(), h.gateway.Failures(), lost.Load() != nil)
			}
			if len(status.Attempts) != 2 || status.Attempts[0].Stage != "author" || status.Attempts[1].Stage != "replay" ||
				status.Attempts[0].State != "succeeded" {
				t.Fatal("expected a successful author and one replay attempt")
			}
			replay := status.Attempts[1]
			if incomplete {
				// A missing required delivery interrupts the Stage. Its
				// interrupted transition deliberately fails the whole Run.
				var term runstore.StageTermination
				if err := json.Unmarshal(replay.Termination, &term); err != nil || replay.State != "interrupted" || term.Code != "result_contract_violation" || term.Retryable {
					t.Fatalf("unexpected replay %s termination %s: %v", replay.State, term.Code, err)
				}
			} else if replay.State != "succeeded" {
				t.Fatalf("unexpected replay %s", replay.State)
			}
			t.Logf("outcome author=succeeded replay=%s run=%s", replay.State, status.State)
			pool, err := pgxpool.New(h.ctx, h.databaseURL)
			if err != nil {
				t.Fatal(err)
			}
			defer pool.Close()
			for slot, ref := range inputs {
				assertProjectInputLineage(t, h.ctx, pool, project, run, slot, ref)
			}
			current, _ := download(t, h.client, h.baseURL+"/v1/projects/"+project+"/artifacts/sources/prices")
			if !bytes.Equal(current, replacement) {
				t.Fatal("Project did not retain the changed prices")
			}
			if ids := podmanOwnedIDs(t, h.ctx, owner); len(ids) != 0 {
				t.Fatal("retained containers", ids)
			}
			if dirs, err := filepath.Glob(filepath.Join(filepath.Dir(h.configRoot), "workspace", "workspace-*")); err != nil || len(dirs) != 0 {
				t.Fatalf("workspace cleanup %v %v", dirs, err)
			}
			t.Logf("Run %s author=%s replay=%s lost-ack=%v", run, status.Attempts[0].StageExecutionID, status.Attempts[1].StageExecutionID, lost.Load() != nil)
			verifyStrategyBindings(t, h, pool, status, lost.Load())
			script.verifyOutputs(t, h, study, root, status, incomplete)
		})
	}
}

func advanceStrategyPrices(h *findingsHarness, project, revision string, replacement []byte) error {
	req, err := http.NewRequestWithContext(h.ctx, http.MethodPut, h.baseURL+"/v1/projects/"+project+"/artifacts/sources/prices", bytes.NewReader(replacement))
	if err != nil {
		return err
	}
	req.Header.Set("Authorization", "Bearer "+publicToken)
	req.Header.Set("Content-Type", "application/zip")
	req.Header.Set("If-Match", strconv.Quote(revision))
	resp, err := h.client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("advance prices: %s", resp.Status)
	}
	return nil
}

func strategyFile(t *testing.T, path string) []byte {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return data
}

func (s strategyControl) stages(ctx context.Context, owner string, incomplete bool, advance <-chan func() error) []domainGatewayStage {
	step := func(tool string, args map[string]any) domainGatewayStep {
		return toolGatewayStep(tool, fixedArguments(args))
	}
	read := step("read_file", map[string]any{"path": "lab/PROTOCOL.md"})
	author := domainGatewayStage{name: "author", tools: []string{"read_file", "mkdir", "write_file", "edit", "exec_command", "write_directory_artifact", "write_artifact"},
		steps: []domainGatewayStep{read, step("mkdir", map[string]any{"path": "strategy"})}}
	replay := domainGatewayStage{name: "replay", tools: []string{"read_file", "exec_command", "write_artifact"}, steps: []domainGatewayStep{read}}
	write := func(path, content string) {
		author.steps = append(author.steps, step("write_file", map[string]any{"path": path, "content": content}))
	}
	for path, content := range s.Helper {
		write(path, content)
	}
	write("strategy/selection.py", s.Strategy["selection.py"])
	write("strategy/test_selection.py", s.Strategy["test_selection.py"])
	write("strategy/params.json", strings.Replace(s.Strategy["params.json"], "\"top\": 3", "\"top\": 1", 1))
	author.steps = append(author.steps, step("edit", map[string]any{"path": "strategy/params.json", "old": "\"top\": 1", "new": "\"top\": 3"}))
	const inventory = "find data lab strategy -type f | LC_ALL=C sort | xargs sha256sum"
	var authorContainer string
	for _, stage := range []*domainGatewayStage{&author, &replay} {
		failed := stage == &replay && incomplete
		preflight := "test ! -e out && "
		if stage == &replay {
			preflight += "test ! -e ranking.py && "
		}
		commands := []string{preflight + inventory}
		if failed {
			commands = append(commands, s.Commands[0], "test ! -e out && "+inventory)
		} else {
			commands = append(commands, s.Commands...)
			commands = append(commands, inventory)
		}
		for _, cmd := range commands {
			stage.steps = append(stage.steps, step("exec_command", map[string]any{"command": cmd, "cwd": "", "timeout_seconds": 60}))
		}
		after := len(stage.steps)
		if failed {
			stage.steps = append(stage.steps, finalGatewayStep("Unit tests failed with ModuleNotFoundError for ranking. No reports.", nil),
				finalGatewayStep("No deliverables after the failed import.", nil))
		} else {
			if stage == &author {
				stage.steps = append(stage.steps, step("write_directory_artifact", map[string]any{"name": "strategy", "source_path": "strategy"}))
			}
			refs := map[string]domainArtifactBinding{}
			for _, file := range []struct{ name, ext, media string }{{"trades", ".csv", "text/csv"}, {"metrics", ".json", "application/json"}} {
				stage.steps = append(stage.steps, step("write_artifact", map[string]any{"namespace": stage.name, "name": file.name, "media_type": file.media, "source_path": "out/" + file.name + file.ext}))
				refs[file.name] = domainArtifactBinding{namespace: stage.name, name: file.name}
			}
			stage.steps = append(stage.steps, finalGatewayStep("Tests and calculations completed.", refs))
		}
		for i := range stage.steps {
			stage.steps[i].validate = func(request map[string]any) error {
				messages, _ := json.Marshal(request["messages"])
				if stage == &replay && (bytes.Contains(messages, []byte("author_trades")) || bytes.Contains(messages, []byte("author_metrics")) ||
					bytes.Contains(messages, []byte("write_directory_artifact")) || bytes.Contains(messages, []byte("Tests and calculations completed."))) {
					return errors.New("author context leaked into replay")
				}
				if failed && i == after+1 && !bytes.Contains(messages, []byte("required deliverable")) {
					return errors.New("missing deliverable correction")
				}
				if i == after {
					if err := s.verifyCommands(request, len(commands), failed); err != nil {
						return err
					}
					id, err := strategyContainer(ctx, owner)
					if err != nil {
						return err
					}
					if stage == &author {
						authorContainer = id
					} else if id == authorContainer || authorContainer == "" {
						return errors.New("container reused")
					}
				}
				if stage == &author && i == len(stage.steps)-1 {
					if len(findingsToolResponses(request, "write_directory_artifact")) != 1 {
						return errors.New("missing directory publication")
					}
					select {
					case update := <-advance:
						return update()
					default:
						return errors.New("unexpected repeat of author publication")
					}
				}
				return nil
			}
		}
	}
	if !incomplete {
		return []domainGatewayStage{author, replay}
	}
	// The same Worker receives one bounded deliverable correction. Runtime
	// narrows the menu to the required writer. Do not invent missing reports.
	last := len(replay.steps) - 1
	correction := domainGatewayStage{name: "replay-correction", tools: []string{"write_artifact"}, steps: replay.steps[last:]}
	replay.steps = replay.steps[:last]
	return []domainGatewayStage{author, replay, correction}
}

func (s strategyControl) verifyCommands(request map[string]any, count int, failed bool) error {
	results := findingsToolResponses(request, "exec_command")
	if len(results) != count {
		return fmt.Errorf("observed %d commands, want %d", len(results), count)
	}
	for j, r := range results {
		want := json.Number("0")
		if failed && j == 1 {
			want = json.Number("1")
			if !strings.Contains(fmt.Sprint(r["stderr"]), "ModuleNotFoundError: No module named 'ranking'") {
				return errors.New("missing import was not visible")
			}
		}
		if r["exitCode"] != want {
			return fmt.Errorf("command %d exit=%v error=%v stderr=%.240v", j, r["exitCode"], r["errorCode"], r["stderr"])
		}
		if (j == 0 || j == len(results)-1) && r["stdout"] != s.Inventory {
			return fmt.Errorf("command %d: changed strategy, kit or prices", j)
		}
	}
	return nil
}

func strategyContainer(ctx context.Context, owner string) (string, error) {
	out, err := exec.CommandContext(ctx, "podman", "--remote=false", "ps", "--filter", "label=io.contractor.sandbox.owner="+owner, "--format", "{{.ID}}").Output()
	ids := strings.Fields(string(out))
	if err != nil || len(ids) != 1 {
		return "", fmt.Errorf("expected one live sandbox: %v count=%d", err, len(ids))
	}
	actual, err := exec.CommandContext(ctx, "podman", "--remote=false", "inspect", "--format", "{{.ImageDigest}} {{.HostConfig.NetworkMode}}", ids[0]).Output()
	if err != nil || strings.TrimSpace(string(actual)) != mathDataPin+" none" {
		return "", fmt.Errorf("expected offline math@2, got %q: %v", actual, err)
	}
	return ids[0], nil
}

func (s strategyControl) verifyOutputs(t *testing.T, h *findingsHarness, study, root string, status runStatus, incomplete bool) {
	t.Helper()
	fetch := func(slot, media string) []byte {
		ref := status.Outputs[slot]
		if ref.Namespace != "outputs" || ref.Name != slot || ref.Revision == nil {
			t.Fatalf("missing output %s", slot)
		}
		data, got := download(t, h.client, h.baseURL+"/v1/runs/"+status.RunID+"/outputs/"+slot)
		if got != media {
			t.Fatalf("%s media %s", slot, got)
		}
		t.Logf("outputs/%s@%s sha256=%x", slot, *ref.Revision, sha256.Sum256(data))
		return data
	}
	bundle := fetch("strategy", "application/zip")
	archive, err := zip.NewReader(bytes.NewReader(bundle), int64(len(bundle)))
	if err != nil {
		t.Fatal(err)
	}
	if len(archive.File) != len(s.Strategy) {
		t.Fatal("unexpected strategy entries")
	}
	for _, file := range archive.File {
		expected, ok := s.Strategy[file.Name]
		if !ok || !file.Mode().IsRegular() {
			t.Fatalf("unexpected strategy entry %s", file.Name)
		}
		delete(s.Strategy, file.Name)
		r, err := file.Open()
		if err != nil {
			t.Fatal(err)
		}
		raw, err := io.ReadAll(io.LimitReader(r, int64(len(expected)+1)))
		r.Close()
		if err != nil || string(raw) != expected {
			t.Fatalf("strategy file %s changed: %v", file.Name, err)
		}
	}
	workers := []string{"author"}
	if !incomplete {
		workers = append(workers, "replay")
	}
	if len(status.Outputs) != 1+2*len(workers) {
		t.Fatalf("unexpected output count %d", len(status.Outputs))
	}
	for _, worker := range workers {
		dir := filepath.Join(root, worker)
		if err := os.Mkdir(dir, 0700); err != nil {
			t.Fatal(err)
		}
		for name, digest := range s.Reports {
			kind, _, _ := strings.Cut(name, ".")
			media := map[string]string{"trades": "text/csv", "metrics": "application/json"}[kind]
			data := fetch(worker+"_"+kind, media)
			if fmt.Sprintf("%x", sha256.Sum256(data)) != digest {
				t.Fatalf("%s %s differs from known answer", worker, name)
			}
			if err := os.WriteFile(filepath.Join(dir, name), data, 0600); err != nil {
				t.Fatal(err)
			}
		}
	}
	if incomplete {
		return
	}
	out, err := exec.CommandContext(h.ctx, "python3", "-B", filepath.Join(study, "compare.py"), filepath.Join(root, "author"), filepath.Join(root, "replay")).CombinedOutput()
	if err != nil || strings.TrimSpace(string(out)) != "reports match, conditional observation: H1" {
		t.Fatalf("comparator: %v %s", err, out)
	}
}

// The output revisions are frozen forks. Check their actual sources as well
// as their bytes, since both sets of reports have identical content.
func verifyStrategyBindings(t *testing.T, h *findingsHarness, pool *pgxpool.Pool, status runStatus, lost *string) {
	t.Helper()
	bindings := loadPersistedBindings(t, h.ctx, pool, status.RunID)
	verifyStrategyPins(t, h, pool, status.RunID, bindings)
	if len(bindings) != 2+2*len(status.Outputs) {
		t.Fatalf("unexpected Run bindings: %v", bindings)
	}
	for _, slot := range []string{"prices", "kit"} {
		ref := bindings["inputs/"+slot]
		if ref.revision == "" {
			t.Fatalf("missing input %s", slot)
		}
		t.Logf("inputs/%s@%s", slot, ref.revision)
	}
	for slot, output := range status.Outputs {
		worker, name, ok := strings.Cut(slot, "_")
		if !ok {
			worker, name = "author", slot
		}
		source := bindings[worker+"/"+name]
		target := bindings["outputs/"+slot]
		if source.revision == "" || !target.frozen || output.Revision == nil || target.revision != *output.Revision {
			t.Fatalf("incomplete binding for %s", slot)
		}
		var matched bool
		err := pool.QueryRow(h.ctx, `
SELECT EXISTS(SELECT 1 FROM artifact_lineage
WHERE target_scope_kind = 'run' AND target_scope_id = $1 AND target_namespace = 'outputs'
  AND target_name = $2 AND target_revision = $3 AND lineage_kind = 'output_bind'
  AND source_namespace = $4 AND source_name = $5 AND source_revision = $6)`,
			status.RunID, slot, target.revision, worker, name, source.revision).Scan(&matched)
		if err != nil || !matched {
			t.Fatalf("incorrect source for %s: %v", slot, err)
		}
		if slot == "strategy" && lost != nil && *lost != source.revision {
			t.Fatal("lost publication was replaced")
		}
		t.Logf("%s/%s@%s", worker, name, source.revision)
	}
}

// The handoff reads the author's Stage result. The public output fork is
// created later in the same progression, after these inputs are selected.
func verifyStrategyPins(t *testing.T, h *findingsHarness, pool *pgxpool.Pool, run string, bindings map[string]persistedBinding) {
	t.Helper()
	store := runstore.NewPostgresStore(pool, artifactpgtest.NewStorage())
	stages, err := store.ListStageExecutions(h.ctx, run)
	if err != nil || len(stages) != 2 || stages[0].AcceptedResult == nil {
		t.Fatalf("missing accepted author Stage: %v", err)
	}
	if stages[0].PlannerSessionID == nil || stages[1].PlannerSessionID == nil || *stages[0].PlannerSessionID == *stages[1].PlannerSessionID {
		t.Fatal("missing or shared session")
	}
	for i, stage := range stages {
		var spec resolved.ResolvedStage
		if err := json.Unmarshal(stage.StageSpecSnapshot, &spec); err != nil {
			t.Fatal(err)
		}
		if spec.SandboxEnvironment.Ref != "math@2" || spec.SandboxEnvironment.AMD64 != mathDataPin {
			t.Fatal("unexpected Stage environment")
		}
		pins := stage.StageContext.Artifacts
		if len(pins) != 2+i {
			t.Fatalf("%s received unexpected context", stage.StageName)
		}
		for _, name := range []string{"prices", "kit"} {
			ref := pins[name].Artifact
			if ref == nil || ref.Revision == nil || ref.Name != name || ref.Namespace != "inputs" || *ref.Revision != bindings["inputs/"+name].revision {
				t.Fatalf("unverified %s pin in %s", name, stage.StageName)
			}
		}
	}
	pin := stages[1].StageContext.Artifacts["strategy"].Artifact
	if pin == nil || !pin.SameExact(stages[0].AcceptedResult.Artifacts["strategy"]) || pin.Revision == nil || *pin.Revision != bindings["author/strategy"].revision {
		t.Fatal("replay did not receive the accepted strategy revision")
	}
}
