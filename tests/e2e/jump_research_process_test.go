//go:build e2e

package e2e

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/api/v1alpha1/runtimepb"
)

type jumpFixture struct {
	Files                               map[string]map[string]string
	Positive, Negative, Confirm, Review json.RawMessage
}

func TestJumpResearchCycleAcrossProductionProcesses(t *testing.T) {
	// A single changed outcome must not alter any sealed prediction, but
	// must change what the analyst asks the next author to do.
	var first []byte
	for _, counterexample := range []bool{false, true} {
		t.Run(fmt.Sprintf("counterexample-%t", counterexample), func(t *testing.T) {
			forecast := runJumpControl(t, counterexample)
			if counterexample && !bytes.Equal(first, forecast) {
				t.Fatal("future outcome affected prior probabilities")
			}
			first = forecast
		})
	}
}

func runJumpControl(t *testing.T, counterexample bool) []byte {
	repo := repoRoot(t)
	study := filepath.Join(repo, "tests/e2e/testdata/strategy-replay")
	fixture := filepath.Join(repo, "runtime/tests/fixtures/math-data")
	driver := filepath.Join(study, "verify_jump_cycle.py")
	owner := "jump-" + randomHex(t, 8)
	raw, err := exec.CommandContext(t.Context(), "python3", "-B", driver, "--fixtures").Output()
	var control jumpFixture
	if err != nil || json.Unmarshal(raw, &control) != nil || len(control.Files) != 3 {
		t.Fatalf("fixture generation: %v", err)
	}
	var lost atomic.Pointer[string]
	var containers = map[string]bool{}
	step := func(name string, args map[string]any) domainGatewayStep {
		return toolGatewayStep(name, fixedArguments(args))
	}
	read := func(name string) domainGatewayStep { return step("read_file", map[string]any{"path": "study/" + name}) }
	end := func(name, out string) domainGatewayStep {
		return finalGatewayStep("Saved "+out, map[string]domainArtifactBinding{out: {namespace: name, name: out}})
	}
	author := func(id string) domainGatewayStage {
		stage := domainGatewayStage{name: "author", tools: []string{"ls", "read_file", "grep", "mkdir", "edit", "write_file", "exec_command", "write_directory_artifact"},
			steps: []domainGatewayStep{read("assignment.json"), read("interface.md"), step("mkdir", map[string]any{"path": "candidate"})}}
		for _, file := range []string{"features.py", "proposal.json", "test_features.py"} {
			stage.steps = append(stage.steps, step("write_file", map[string]any{"path": "candidate/" + file, "content": control.Files[id][file]}))
		}
		limit := "2025-"
		files := "assignment.json bars.csv events.csv interface.md"
		if id == "V3" {
			limit = "2025-05-"
			files = "assignment.json bars.csv events.csv evidence.json interface.md parent.json parent.py"
		}
		command := "test \"$(ls -1 study | xargs)\" = '" + files + "' && ! grep -E '" + limit + "|2026-|_adj|split_factor' study/bars.csv && cd candidate && python3 -B -m unittest test_features"
		stage.steps = append(stage.steps, step("exec_command", map[string]any{"command": command, "timeout_seconds": 60, "cwd": ""}), step("write_directory_artifact", map[string]any{"name": "candidate", "source_path": "candidate"}), finalGatewayStep("Candidate published.", nil))
		for i := range stage.steps {
			stage.steps[i].validate = func(request map[string]any) error {
				b, _ := json.Marshal(request["messages"])
				if bytes.Contains(b, []byte("prices.zip")) || bytes.Contains(b, []byte("split_factor")) && i < 7 ||
					bytes.Contains(b, []byte("moex-prices-v1")) || bytes.Contains(b, []byte("strategy-replay")) ||
					(id == "V2" && bytes.Contains(b, []byte("First reading"))) {
					return errors.New("author saw unrelated material")
				}
				if i == 1 && (!bytes.Contains(b, []byte(id)) || (id == "V3" && !bytes.Contains(b, []byte("Both forecasts missed")))) {
					return errors.New("wrong question or revision")
				}
				if i == 8 {
					// The directory writer returns name and revision directly.
					receipt := findingsToolResponses(request, "write_directory_artifact")
					if len(receipt) != 1 || receipt[0]["name"] != "candidate" || receipt[0]["revision"] == nil || receipt[0]["revision"] == "" {
						return errors.New("missing candidate receipt")
					}
				}
				if i == 7 {
					commands := findingsToolResponses(request, "exec_command")
					if len(commands) != 1 || commands[0]["exitCode"] != json.Number("0") {
						return errors.New("isolation or candidate tests failed")
					}
					c, err := strategyContainer(t.Context(), owner)
					if err != nil {
						return err
					}
					if containers[c] {
						return errors.New("shared author container")
					}
					containers[c] = true
				}
				return nil
			}
		}
		return stage
	}
	judgement := func(role string, block int) domainGatewayStage {
		write := toolGatewayStep("write_text_artifact", func(req map[string]any) (map[string]any, error) {
			reads := findingsToolResponses(req, "read_file")
			if len(reads) != 3 {
				return nil, fmt.Errorf("read %d evidence files", len(reads))
			}
			data := fmt.Sprint(reads[2])
			answer := control.Review
			if block == 1 {
				switch {
				case strings.Contains(data, "B1-V1-1,2025-01-03,AA,1,"):
					answer = control.Positive
				case strings.Contains(data, "B1-V1-1,2025-01-03,AA,0,"):
					answer = control.Negative
				default:
					return nil, errors.New("missing first observation")
				}
			} else if block == 2 {
				if strings.Contains(data, "B2-V3-1,") == counterexample {
					return nil, errors.New("revision missing on fresh block")
				}
				answer = control.Confirm
			} else if strings.Contains(data, "B4-V3-1,") == counterexample || strings.Contains(data, "B4-V1-1,") || !strings.Contains(data, "B3-V1-1,") {
				return nil, errors.New("wrong held-out evidence")
			}
			return map[string]any{"name": "decision", "media_type": "application/json", "text": string(answer)}, nil
		})
		return domainGatewayStage{name: role, tools: []string{"ls", "read_file", "grep", "write_text_artifact"}, steps: []domainGatewayStep{
			read("assignment.json"), read("summary.json"), read("facts.csv"), write, end(role, "decision")}}
	}
	stages := []domainGatewayStage{author("V1"), author("V2"), judgement("analyst", 1), author("V3"), judgement("analyst", 2), judgement("review", 4)}
	keys := []string{"V1", "V2", "V3"}
	if counterexample {
		stages = append(stages[:3], stages[4:]...)
		keys = keys[:2]
	}
	h := startFindingsHarnessWithBudget(t, stages, false, 8*time.Minute, func(root string) {
		if err := os.CopyFS(root, os.DirFS(filepath.Join(study, "jump/catalog"))); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(root, "sandbox-environments.json"), strategyFile(t, filepath.Join(fixture, "operator/sandbox-environments.json")), 0600); err != nil {
			t.Fatal(err)
		}
	}, func(h *findingsHarness) {
		h.runtimeExtraArguments = []string{"--podman-enabled", "true", "--podman-network-enabled", "false", "--podman-owner", owner,
			"--podman-image", os.Getenv("CONTRACTOR_TEST_PODMAN_IMAGE"), "--podman-image-policy", filepath.Join(fixture, "image-policy.json")}
		h.proxyPrivateAPI(func(resp *http.Response) error {
			if resp.Request.URL.Path != runtimepb.Artifact_Write_FullMethodName {
				return nil
			}
			m, err := privateArtifactRPCMetadata(resp)
			if err != nil || m == nil {
				return err
			}
			ref := m.GetArtifact()
			rev := ref.GetRevision()
			if ref.GetNamespace() == "author" && ref.GetName() == "candidate" && lost.CompareAndSwap(nil, &rev) {
				_ = resp.Body.Close()
				return errors.New("controlled loss of committed author response")
			}
			return nil
		})
	})
	project := createProjectResource(t, h.client, h.baseURL).ProjectID
	work := t.TempDir()
	cmd := exec.CommandContext(h.ctx, "python3", "-B", driver, "--process", work)
	options, err := json.Marshal(map[string]any{"base": h.baseURL, "project": project, "token": publicToken, "counterexample": counterexample})
	if err != nil {
		t.Fatal(err)
	}
	cmd.Stdin = bytes.NewReader(options)
	result, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("control: %v, %.2900s, gateway: %v", err, result, h.gateway.Failures())
	}
	waitResearchRelease(t, h)
	if lost.Load() == nil || len(containers) != len(keys) || h.gateway.CompletedStages() != len(stages) || len(h.gateway.Failures()) != 0 {
		t.Fatal("unverified dispatch", h.gateway.Failures())
	}
	for i, key := range keys {
		var r struct {
			RunID, Publication, OutputDigest string
			StageRef, Retained               artifactRef
		}
		if json.Unmarshal(strategyFile(t, filepath.Join(work, "synthetic", key+"-receipt.json")), &r) != nil ||
			r.Publication != []string{"published", "already_present", "already_present"}[i] || r.Retained.Revision == nil ||
			r.StageRef.Revision == nil || i == 0 && *r.StageRef.Revision != *lost.Load() {
			t.Fatal("unverified selected revision", key)
		}
		t.Logf("synthetic %s %s source %s sha256 %s publication %s", key, r.RunID, *r.StageRef.Revision, r.OutputDigest, r.Publication)
	}
	if len(podmanOwnedIDs(t, h.ctx, owner)) != 0 {
		t.Fatal("lingering author container")
	}
	dirs, err := filepath.Glob(filepath.Join(filepath.Dir(h.configRoot), "workspace", "workspace-*"))
	if err != nil || len(dirs) > 0 {
		t.Fatal("workspace cleanup")
	}
	t.Logf("operator recount %s", result)
	var forecast map[string]struct{ Rows json.RawMessage }
	if err := json.Unmarshal(strategyFile(t, filepath.Join(work, "synthetic", "forecast-1.json")), &forecast); err != nil || len(forecast) != 2 {
		t.Fatal("missing first forecast")
	}
	raw, err = json.Marshal(forecast)
	if err != nil {
		t.Fatal(err)
	}
	return raw
}
