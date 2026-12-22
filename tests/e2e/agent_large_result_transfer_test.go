//go:build e2e

package e2e

import (
	"archive/zip"
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// Both transports see the very same calculation. Only the test oracle opens
// the stored package. The reader gets prepared files and one exact input.
func TestAgentLargeResultTransfer(t *testing.T) {
	const marker = "16:00 room B"
	const index = "last=129"
	const preview = 32 << 10
	table := strings.Repeat(strings.Repeat("x", 511)+"\n", 128) + marker
	owner := "transfer-" + randomHex(t, 8)
	seen := map[string]bool{}
	fresh := func(_ map[string]any) error {
		id, err := strategyContainer(t.Context(), owner)
		if err != nil {
			return err
		}
		if seen[id] {
			return fmt.Errorf("allocation reused sandbox")
		}
		seen[id] = true
		return nil
	}
	producer := func(save bool) domainGatewayStage {
		const compute = "from pathlib import Path; import sys; s=('x'*511+chr(10))*128+'16:00 room B'; "
		command := compute
		if save {
			command += "p=Path('notes'); p.mkdir(); (p/'table.txt').write_text(s); (p/'index.txt').write_text('last=129'); "
		}
		command += "sys.stdout.write(s)"
		execute := toolGatewayStep("exec_command", fixedArguments(map[string]any{"command": "python3 -I -c \"" + command + "\"", "cwd": "", "timeout_seconds": 60}))
		execute.validate = fresh
		file := toolGatewayStep("write_artifact", fixedArguments(map[string]any{"namespace": "producer", "name": "table", "source_path": "notes/table.txt", "media_type": "text/plain"}))
		file.validate = func(req map[string]any) error {
			obs := findingsToolResponses(req, "exec_command")
			if len(obs) != 1 || obs[0]["exitCode"] != json.Number("0") || obs[0]["stdoutTruncated"] != true || obs[0]["stdout"] != table[:preview] {
				return fmt.Errorf("missing exact truncated preview")
			}
			return nil
		}
		steps := []domainGatewayStep{execute, file}
		if save {
			steps = append(steps, toolGatewayStep("write_directory_artifact", fixedArguments(map[string]any{"name": "bundle", "source_path": "notes"})), finalGatewayStep("Saved both.", nil))
		} else {
			steps = append(steps, domainGatewayStep{summary: "The file is missing", validate: func(req map[string]any) error {
				obs := findingsToolResponses(req, "write_artifact")
				if len(obs) != 1 {
					return fmt.Errorf("missing publication error")
				}
				problem, _ := obs[0]["error"].(map[string]any)
				if problem["code"] != "tool_input_invalid" {
					return fmt.Errorf("preview did not fail as a missing file")
				}
				return nil
			}})
		}
		return domainGatewayStage{name: "producer", tools: []string{"exec_command", "write_artifact", "write_directory_artifact"}, steps: steps}
	}
	read := func(path string, line int) domainGatewayStep {
		return toolGatewayStep("read_file", fixedArguments(map[string]any{"path": "saved/" + path, "start_line": line, "max_lines": 1, "with_line_numbers": false}))
	}
	first := read("index.txt", 1)
	first.validate = fresh
	reader := domainGatewayStage{name: "reader", tools: []string{"read_artifact", "read_file", "write_text_artifact"}, steps: []domainGatewayStep{
		first, read("table.txt", 129),
		toolGatewayStep("read_input", stageReadArguments("table", map[string]any{"offset": 129, "limit": 1})),
		toolGatewayStep("write_text_artifact", func(req map[string]any) (map[string]any, error) {
			vals, err := assignedText(req, "table")
			if err != nil {
				return nil, err
			}
			reads := findingsToolResponses(req, "read_file")
			if len(reads) != 2 || vals["table"] != marker {
				return nil, fmt.Errorf("incomplete exact and prepared results")
			}
			for i, want := range []string{index, vals["table"]} {
				lines, _ := reads[i]["lines"].([]any)
				if len(lines) != 1 {
					return nil, fmt.Errorf("missing prepared line %d", i)
				}
				line, _ := lines[0].(map[string]any)
				if line["text"] != want {
					return nil, fmt.Errorf("prepared line %d differs", i)
				}
			}
			return agentText("report", vals["table"]), nil
		}), agentFinish("reader", "report"),
	}}
	h := startFindingsHarnessWithBudget(t, []domainGatewayStage{producer(true), reader, producer(false)}, false, 10*time.Minute, func(root string) {
		for _, role := range []string{"producer", "reader"} {
			agentFixture(t, root, "agent-file-transfer/"+role+".yaml", "agent-templates/transfer_"+role+".yaml", nil)
		}
		agentFixture(t, root, "agent-file-transfer/workflow.yaml", "workflows/agent_transfer.yaml", nil)
		agentFixture(t, root, "agent-file-transfer/transfer.md", "instructions/transfer.md", nil)
	}, func(h *findingsHarness) {
		h.runtimeExtraArguments = []string{"--podman-enabled", "true", "--podman-network-enabled", "false", "--podman-owner", owner,
			"--podman-image", os.Getenv("CONTRACTOR_TEST_PODMAN_IMAGE"), "--podman-image-policy", filepath.Join(repoRoot(t), "runtime/tests/fixtures/math-data/image-policy.json")}
	})
	project := createProjectResource(t, h.client, h.baseURL).ProjectID
	seed := uploadProjectScopeArtifact(t, h.client, h.baseURL, project, "inputs", "seed", "application/zip", auditProgramZip(t, map[string][]byte{"id.txt": []byte("schedule")}))
	for _, tc := range []struct{ key, state string }{{"saved", "succeeded"}, {"preview", "failed"}} {
		run := agentRun(t, h, project, tc.key, "agent-transfer@1", map[string]artifactRef{"seed": seed})
		status := waitForFindingsRun(t, h, run, tc.state)
		waitResearchRelease(t, h)
		if ids := podmanOwnedIDs(t, h.ctx, owner); len(ids) != 0 {
			t.Fatal("retained sandboxes", ids)
		}
		if dirs, err := filepath.Glob(filepath.Join(filepath.Dir(h.configRoot), "workspace", "workspace-*")); err != nil || len(dirs) > 0 {
			t.Fatalf("workspace retained %v %v", dirs, err)
		}
		if tc.state == "failed" {
			if len(status.Attempts) != 1 || status.Attempts[0].Stage != "producer" || len(status.Outputs) != 0 || len(status.OutputPublications) != 0 {
				t.Fatal("preview-only result advanced")
			}
			var failure struct {
				Code      string
				Retryable bool
			}
			if json.Unmarshal(status.Attempts[0].Termination, &failure) != nil || failure.Code != "result_contract_violation" || failure.Retryable {
				t.Fatal("expected a permanent missing deliverable")
			}
			for _, name := range []string{"table", "bundle"} {
				basicAuditRequest(t, h, "GET", "/v1/runs/"+run+"/artifacts/producer/"+name+"/metadata", nil, "", 0, 404)
			}
			continue
		}
		if len(status.Attempts) != 2 {
			t.Fatal("expected producer and reader")
		}
		agentPublication(t, h, project, status, marker)
		get := func(name string) []byte {
			ref := agentAccepted(t, status.Attempts[0], name)
			data, _ := download(t, h.client, h.baseURL+"/v1/runs/"+run+"/artifacts/producer/"+name+"?revision="+*ref.Revision)
			return data
		}
		if string(get("table")) != table {
			t.Fatal("text transport changed bytes")
		}
		bundle := get("bundle")
		archive, err := zip.NewReader(bytes.NewReader(bundle), int64(len(bundle)))
		if err != nil {
			t.Fatal(err)
		}
		expected := map[string]string{"table.txt": table, "index.txt": index}
		for _, entry := range archive.File {
			want, ok := expected[entry.Name]
			if !ok || !entry.Mode().IsRegular() {
				t.Fatal("unexpected member")
			}
			r, err := entry.Open()
			if err != nil {
				t.Fatal(err)
			}
			data, err := io.ReadAll(io.LimitReader(r, int64(len(want)+1)))
			r.Close()
			if err != nil || string(data) != want {
				t.Fatal("directory transport changed bytes")
			}
			delete(expected, entry.Name)
		}
		if len(expected) != 0 {
			t.Fatal("incomplete directory")
		}
	}
	if h.gateway.Calls() != 12 || h.gateway.CompletedStages() != 3 || len(h.gateway.Failures()) > 0 {
		t.Fatalf("transfer gateway: %v", h.gateway.Failures())
	}
	t.Logf("table=%d companion=%d preview=%d duplicated table bytes=%d repeated row bytes=%d Workers=2+1 turns=9+3", len(table), len(index), preview, len(table), len(marker))
}
