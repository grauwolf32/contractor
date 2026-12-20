//go:build e2e

package e2e

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	publicapi "github.com/grauwolf32/contractor/internal/publicclient/generated"
)

// Use ordinary memory and text tools in the same allocation. Both iterations write
// "copied", but only the notes should survive under the shared name.
func TestRepeatMemoryAcrossProcesses(t *testing.T) {
	tools := withMemoryTools([]string{"read_artifact", "write_text_artifact"})
	var stages []domainGatewayStage
	for _, run := range []string{"stop", "exhaust"} {
		for _, step := range []string{"r1_check", "r1_update", "r2_check", "r2_update"} {
			if run == "stop" && step == "r2_update" {
				continue
			}
			expected := map[string]string{"r1_check": "memory_not_found", "r1_update": run, "r2_check": run + "\nmeasured", "r2_update": run + "\nmeasured"}[step]
			stage := domainGatewayStage{name: run + "/" + step, tools: tools}
			stage.steps = append(stage.steps, toolGatewayStep("read_memory", fixedArguments(map[string]any{"name": "observation"})))
			checkRead := func(request map[string]any) error {
				reads := findingsToolResponses(request, "read_memory")
				if len(reads) != 1 {
					return fmt.Errorf("%s expected one Memory response", step)
				}
				if step == "r1_check" {
					data, _ := json.Marshal(reads[0])
					if !strings.Contains(string(data), expected) {
						return fmt.Errorf("new Run already sees note: %s", data)
					}
				} else if reads[0]["content"] != expected {
					return fmt.Errorf("%s expected %q, got %v", step, expected, reads[0])
				}
				return nil
			}
			if step == "r1_check" || step == "r1_update" {
				tool, content := "write_memory", run
				if step == "r1_update" {
					tool, content = "append_memory", "measured"
				}
				stage.steps = append(stage.steps, toolGatewayStep(tool, func(request map[string]any) (map[string]any, error) {
					return map[string]any{"name": "observation", "content": content}, checkRead(request)
				}))
			}
			kind := "continue"
			if run == "stop" && step == "r2_check" {
				kind = "stop"
			}
			text := fmt.Sprintf(`{"kind":"%s","step":"%s"}`, kind, step)
			stage.steps = append(stage.steps, toolGatewayStep("write_text_artifact", func(request map[string]any) (map[string]any, error) {
				if strings.HasPrefix(step, "r2_") {
					if err := checkRead(request); err != nil {
						return nil, err
					}
				}
				return map[string]any{"name": "copied", "text": text, "media_type": "application/json"}, nil
			}), finalGatewayStep("Observation checked", map[string]domainArtifactBinding{"copied": {namespace: step, name: "copied"}}))
			stages = append(stages, stage)
		}
	}
	h := startConfiguredFindingsHarness(t, stages, func(target string) {
		root := filepath.Join(repoRoot(t), "tests/e2e/testdata/memory-snapshot")
		for src, dst := range map[string]string{
			"instructions/worker.md":      "instructions/snapshot-fixture-worker.md",
			"agent-templates/worker.yaml": "agent-templates/snapshot_fixture_worker.yaml",
			"workflows/repeat.yaml":       "workflows/repeat_memory.yaml",
		} {
			data, err := os.ReadFile(filepath.Join(root, src))
			if err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(target, dst), data, 0600); err != nil {
				t.Fatal(err)
			}
		}
	})
	var definition publicapi.WorkflowResource
	auditProgramGET(t, h.client, h.baseURL+"/v1/workflows/repeat-memory/versions/1", &definition)
	for _, name := range []string{"r1_check", "r1_update", "r2_check", "r2_update"} {
		binding := definition.Stages[name].Agents["worker"]
		if binding.Namespace != name || binding.MemoryNamespace == nil || *binding.MemoryNamespace != "journal" {
			t.Fatalf("wrong Workflow binding for %s: %+v", name, binding)
		}
	}
	project := createProjectResource(t, h.client, h.baseURL)
	ref := uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "notes", "seed", "application/json", []byte(`{}`))
	body, _ := json.Marshal(map[string]any{"workflow": "repeat-memory@1", "artifacts": map[string]any{"source": ref}})
	for _, name := range []string{"stop", "exhaust"} {
		id := postProjectRun(t, h.client, h.baseURL, project.ProjectID, name, body, false)
		waitForFindingsRun(t, h, id, "succeeded")
		base := h.baseURL + "/v1/runs/" + id
		for _, stage := range []string{"r1_check", "r1_update", "r2_check"} {
			data, _ := download(t, h.client, base+"/artifacts/"+stage+"/copied")
			if !strings.Contains(string(data), stage) {
				t.Fatalf("wrong ordinary result %s", data)
			}
		}
		want := "r1_update"
		if name == "exhaust" {
			want = "r2_update"
		}
		data, _ := download(t, h.client, base+"/outputs/result")
		if !strings.Contains(string(data), want) {
			t.Fatalf("wrong exit result: %s", data)
		}
	}
	if h.gateway.CompletedStages() != len(stages) || len(h.gateway.Failures()) > 0 {
		t.Fatal(h.gateway.Failures())
	}
}
