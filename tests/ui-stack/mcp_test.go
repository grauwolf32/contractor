//go:build e2e

package uistack

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/runstore"
)

// The opt-in target supplies a real pinned Gateway, restricted keys and an
// owned PostgreSQL database. Missing prerequisites are failures, never skips.
func TestBrowserMCPGatewayStack(t *testing.T) { runBrowserStack(t, "mcp") }

type mcpProductFixture struct{ proxy, fixture, key, modelKey string }

func (s *uiStack) stageDeniedMCPConnection() error {
	mutate := func(method, path, key string, body any) ([]byte, error) {
		encoded, err := json.Marshal(body)
		if err != nil {
			return nil, err
		}
		request, err := http.NewRequestWithContext(s.ctx, method, s.serverInternalURL+path, bytes.NewReader(encoded))
		if err != nil {
			return nil, err
		}
		request.Header.Set("Authorization", "Bearer "+publicBearerCanary)
		request.Header.Set("Content-Type", "application/json")
		request.Header.Set("Idempotency-Key", key)
		if method == http.MethodPut {
			request.Header.Set("If-None-Match", "*")
		}
		response, err := (&http.Client{Timeout: 5 * time.Second}).Do(request)
		if err != nil {
			return nil, err
		}
		defer response.Body.Close()
		if response.StatusCode != http.StatusCreated {
			return nil, fmt.Errorf("negative fixture publication: HTTP %d", response.StatusCode)
		}
		return io.ReadAll(io.LimitReader(response.Body, 128<<10))
	}
	if _, err := mutate("POST", "/v1/operations/runtime-credentials", "mcp-denied-key", map[string]any{
		"credentialId": "mcp-denied-key", "kind": "mcp-gateway-key@1", "material": map[string]string{"endpoint": s.mcp.proxy + "/mcp/", "token": s.mcp.modelKey},
	}); err != nil {
		return err
	}
	data, err := mutate("POST", "/v1/operations/runtime-configs", "mcp-denied-config", map[string]any{
		"apiVersion": "contractor/v1alpha1", "kind": "RuntimeConfig", "metadata": map[string]string{"name": "mcp-denied", "version": "1"},
		"spec": map[string]any{"worker": map[string]any{"mcp": map[string]string{"endpoint": s.mcp.proxy + "/mcp/", "credential": "mcp-denied-key"}}},
	})
	if err != nil {
		return err
	}
	var resource struct {
		Ref json.RawMessage `json:"ref"`
	}
	if err = json.Unmarshal(data, &resource); err != nil {
		return err
	}
	_, err = mutate("PUT", "/v1/operations/runtime-labels/zz-denied", "mcp-denied-binding", map[string]any{"config": resource.Ref})
	return err
}

func loadMCPProductFixture(t *testing.T) *mcpProductFixture {
	t.Helper()
	values := make([]string, 4)
	for i, name := range []string{"CONTRACTOR_MCP_PROXY_URL", "CONTRACTOR_MCP_FIXTURE_URL", "CONTRACTOR_MCP_PRODUCT_KEY", "CONTRACTOR_MCP_MODEL_KEY"} {
		values[i] = os.Getenv(name)
		if values[i] == "" {
			t.Fatalf("%s is required; run make test-toolset-runtime-configuration-release", name)
		}
	}
	return &mcpProductFixture{values[0], values[1], values[2], values[3]}
}

func stageMCPProductConfiguration(t *testing.T, repository, target string) {
	t.Helper()
	// This disposable catalog uses the explicit scripted policy below, without
	// the optional compiled deployment model picker or any live inference route.
	if err := os.Remove(filepath.Join(target, "model-selection.json")); err != nil {
		t.Fatal(err)
	}
	root := filepath.Join(repository, "tests/ui-stack/testdata/mcp")
	if err := filepath.WalkDir(root, func(path string, entry fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		relative, err := filepath.Rel(root, path)
		if err != nil {
			return err
		}
		destination := filepath.Join(target, relative)
		if entry.IsDir() {
			return os.MkdirAll(destination, 0700)
		}
		data, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		return os.WriteFile(destination, data, 0600)
	}); err != nil {
		t.Fatal(err)
	}
}

func (s *uiStack) verifyMCPProduct(browserReport string) {
	t := s.t
	t.Helper()
	request, err := http.NewRequestWithContext(s.ctx, http.MethodGet, s.mcp.fixture+"/state", nil)
	if err != nil {
		t.Fatal(err)
	}
	response, err := (&http.Client{Timeout: 5 * time.Second}).Do(request)
	if err != nil {
		t.Fatal("fixture observation unavailable")
	}
	defer response.Body.Close()
	var state struct {
		Counts map[string]int `json:"counts"`
		Models []struct {
			Tools []struct {
				Function struct {
					Name        string          `json:"name"`
					Description string          `json:"description"`
					Parameters  json.RawMessage `json:"parameters"`
				} `json:"function"`
			} `json:"tools"`
			Messages []struct {
				Role       string          `json:"role"`
				ToolCallID string          `json:"tool_call_id"`
				Content    json.RawMessage `json:"content"`
			} `json:"messages"`
		} `json:"models"`
	}
	if err := json.NewDecoder(io.LimitReader(response.Body, 4<<20)).Decode(&state); err != nil {
		t.Fatal(err)
	}
	if state.Counts["lookup"] != 2 || state.Counts["explain"] != 2 || state.Counts["model"] != 12 || state.Counts["unrelated"] != 0 || state.Counts["other"] != 0 {
		t.Fatalf("unexpected upstream effects: %v", state.Counts)
	}
	var selections [3]int
	completedTurns := make(map[string]int)
	schemaDigests := make(map[string]string)
	for _, request := range state.Models {
		names := make([]string, 0, len(request.Tools))
		for _, tool := range request.Tools {
			names = append(names, tool.Function.Name)
		}
		slices.Sort(names)
		encoded, err := json.Marshal(request.Tools)
		if err != nil {
			t.Fatal(err)
		}
		identity := strings.Join(names, ",")
		replies := 0
		for _, message := range request.Messages {
			if message.Role == "tool" {
				replies++
				var content string
				if err := json.Unmarshal(message.Content, &content); err != nil {
					t.Fatal("tool response was not JSON text")
				}
				var result map[string]any
				if err := json.Unmarshal([]byte(content), &result); err != nil {
					t.Fatal("invalid tool response")
				}
				if message.ToolCallID == "product-0" {
					if _, ok := result["artifacts"].([]any); !ok {
						t.Fatal("native artifact list did not succeed")
					}
					if cursor, ok := result["nextCursor"]; !ok || cursor != nil {
						t.Fatal("unexpected native artifact page")
					}
				} else if message.ToolCallID == "product-1" {
					remote, ok := result["result"].(map[string]any)
					if result["ok"] != true || !ok || remote["isError"] != false {
						t.Fatal("remote lookup did not succeed")
					}
					encoded, err := json.Marshal(remote["content"])
					if err != nil || !strings.Contains(string(encoded), "documentation: product") {
						t.Fatal("remote fixture data was not returned to the model")
					}
				} else {
					t.Fatal("unexpected tool response identity")
				}
			}
		}
		if replies > 0 {
			if replies != len(names) {
				t.Fatalf("mixed turn returned %d results for %d selected functions", replies, len(names))
			}
			completedTurns[identity]++
		}
		digest := fmt.Sprintf("sha256:%x", sha256.Sum256(encoded))
		if previous, ok := schemaDigests[identity]; ok && previous != digest {
			t.Fatal("fixture declarations changed within qualification")
		}
		schemaDigests[identity] = digest
		switch {
		case slices.Equal(names, []string{"docs-lookup", "list_artifacts"}):
			selections[0]++
		case slices.Equal(names, []string{"list_artifacts", "support-explain"}):
			selections[1]++
		case slices.Equal(names, []string{"list_artifacts"}):
			selections[2]++
		default:
			t.Fatalf("unexpected model authority: %v", names)
		}
	}
	if selections != [3]int{4, 4, 4} {
		t.Fatalf("consumer requests: %v", selections)
	}
	if len(completedTurns) != 3 {
		t.Fatal("missing completed consumer turns")
	}
	for _, count := range completedTurns {
		if count != 2 {
			t.Fatal("mixed turn count", count)
		}
	}
	rows, err := s.pool.Query(s.ctx, `SELECT a.allocation_id, a.release_completed_at IS NOT NULL,
 (m.metrics#>>'{workers,reader,metrics,modelCalls}')::int, m.known_tokens
 FROM stage_allocations a JOIN stage_executions e USING(stage_execution_id)
 JOIN stage_metrics m USING(stage_execution_id) WHERE e.state='succeeded' LIMIT 7`)
	if err != nil {
		t.Fatal(err)
	}
	count := 0
	for rows.Next() {
		var id string
		var released bool
		var calls, tokens int
		if err := rows.Scan(&id, &released, &calls, &tokens); err != nil {
			t.Fatal(err)
		}
		if !released || calls != 2 || tokens != 23 {
			t.Fatalf("Worker accounting/release: released=%t calls=%d tokens=%d", released, calls, tokens)
		}
		count++
	}
	rows.Close()
	if rows.Err() != nil || count != 6 {
		t.Fatalf("completed allocations: %d %v", count, rows.Err())
	}
	runRows, err := s.pool.Query(s.ctx, "SELECT run_id, owner_id FROM workflow_runs WHERE state='succeeded' LIMIT 3")
	if err != nil {
		t.Fatal(err)
	}
	var runs [][2]string
	for runRows.Next() {
		var id, owner string
		if err := runRows.Scan(&id, &owner); err != nil {
			t.Fatal(err)
		}
		runs = append(runs, [2]string{id, owner})
	}
	runRows.Close()
	if runRows.Err() != nil || len(runs) != 2 {
		t.Fatal("Run count", len(runs), runRows.Err())
	}
	for _, run := range runs {
		totals, pending, _, err := runstore.NewPostgresStore(s.pool, nil).ReadLLMCost(s.ctx, run[1], run[0])
		if err != nil || pending || totals.Calls != "6" || totals.Usage == nil || len(totals.Usage.Groups) != 1 {
			t.Fatal("Run accounting", err, pending, totals.Calls)
		}
		for _, group := range totals.Usage.Groups {
			if group.Total.Value != "69" {
				t.Fatal("Run tokens", group.Total.Value)
			}
		}
	}
	for _, p := range s.processes {
		if containsAny(p.logs.contents(), s.secrets) {
			t.Fatalf("%s leaked a secret", p.name)
		}
	}
	data, err := os.ReadFile(browserReport)
	if err != nil || containsAny(string(data), s.secrets) {
		t.Fatal("unsafe browser report")
	}
	observed, err := json.Marshal(map[string]any{"schemaDigests": schemaDigests, "workers": 6, "workerModelCalls": 2, "workerTokens": 23, "runModelCalls": 6, "runTokens": 69, "counts": state.Counts})
	if err != nil {
		t.Fatal(err)
	}
	if err = os.WriteFile(filepath.Join(filepath.Dir(browserReport), "mcp-observations.json"), observed, 0600); err != nil {
		t.Fatal(err)
	}
	t.Log("MCP product: 2 services, 2 disjoint MCP consumers and native sibling; 6 released allocations, 12 model calls, 138 reported tokens, no forbidden effects")
}
