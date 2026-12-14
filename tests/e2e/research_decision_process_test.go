//go:build e2e

package e2e

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
)

func TestResearchDecisionAcrossProductionProcesses(t *testing.T) {
	t.Run("restart", func(t *testing.T) { testResearchRestart(t, true) })
	t.Run("editor", testResearchDecisionEditor)
}

func testResearchDecisionEditor(t *testing.T) {
	const root = "internal/config/testdata/workflow-call/"
	read := func(name string) []byte {
		b, err := os.ReadFile(filepath.Join(repoRoot(t), name))
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	cases := []struct {
		name, policy             string
		iterations, turns        int
		reason, outcome, verdict string
	}{
		{"editor-tie", "greedy@1", 1, 1, "finish", "abstain", "tie"},
		{"editor-unique", "greedy@1", 2, 2, "finish", "abstain", "insufficient_evidence"},
		{"editor-last", "explore-verify@1", 8, 8, "finish", "accept", "supported"},
		{"editor-stop", "greedy@1", 9, 8, "evidence", "accept", "supported"},
	}
	var scripts []domainGatewayStage
	for _, tc := range cases {
		for i := range tc.turns {
			ns := fmt.Sprintf("r%d_execute_c2_producer", i+1)
			text := fmt.Sprintf(`{"schema":"contractor.research.result.v1","turn":%d,"action":"second","target":"q%d@1","kind":"reading","observed":1,"reason":"marker retained"}`, i, i)
			scripts = append(scripts, domainGatewayStage{name: ns, tools: []string{"write_text_artifact"}, steps: []domainGatewayStep{
				toolGatewayStep("write_text_artifact", fixedArguments(map[string]any{"name": "copied", "media_type": "application/json", "text": text})),
				finalGatewayStep("Reading recorded", map[string]domainArtifactBinding{"copied": {namespace: ns, name: "copied"}}),
			}})
		}
	}
	h := startFindingsHarnessWithBudget(t, scripts, false, 14*time.Minute, func(dir string) {
		write := func(name string, b []byte) {
			if err := os.WriteFile(filepath.Join(dir, name), b, 0600); err != nil {
				t.Fatal(err)
			}
		}
		write("agent-templates/research_producer.yaml", read("tests/e2e/testdata/research-cycle/producer.yaml"))
		write("instructions/research-fixture.md", []byte("Return the chosen observation."))
		fixture := strings.NewReplacer("research-propose", "editor-propose", "research-read", "editor-read", "maxTotalTokens: 768", "maxTotalTokens: 384")
		for _, kind := range []string{"propose", "read"} {
			write("workflows/editor-"+kind+".yaml", []byte(fixture.Replace(string(read(root+"research-"+kind+".yaml")))))
		}
		for _, tc := range cases {
			body := strings.NewReplacer("research-decision", tc.name, "maxIterations: 8", fmt.Sprintf("maxIterations: %d", tc.iterations),
				"explore-verify@1", tc.policy, "          cutoff: {source: literal, value: \"1\"}\n", "").Replace(fixture.Replace(string(read(root + "research-decision.yaml"))))
			write("workflows/"+tc.name+".yaml", []byte(body))
		}
	})
	src := uploadProjectArtifact(t, h.client, h.baseURL, "editor", "application/json", read(root+"editor.json"))
	state := uploadProjectArtifact(t, h.client, h.baseURL, "editor-state", "application/json", read(root+"editor-state.json"))
	for _, tc := range cases {
		body, _ := json.Marshal(map[string]any{"workflow": tc.name + "@1", "parameters": map[string]string{}, "artifacts": map[string]artifactRef{"state": state, "source": src}})
		req, err := http.NewRequestWithContext(h.ctx, http.MethodPost, h.baseURL+"/v1/runs", bytes.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		req.Header.Set("Authorization", "Bearer "+publicToken)
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("Idempotency-Key", tc.name)
		resp := do(t, h.client, req, http.StatusAccepted)
		var created runCreateResponse
		decodeResponse(t, resp, &created)
		resp.Body.Close()
		waitForFindingsRun(t, h, created.RunID, "succeeded")
		url := h.baseURL + "/v1/runs/" + created.RunID + "/artifacts/"
		out, _ := download(t, h.client, url+"outputs/result")
		var d struct {
			Kind, Reason, Outcome string
			Turn                  int
			State                 struct{ Digest string }
			Policy                struct{ Strategy string }
			Balance               struct {
				Spent     string
				Available int
			}
			Evidence struct {
				Verdict   string
				Candidate *struct{ Key string }
				Checks    []struct {
					Turn         int
					ResultDigest string
				}
			}
		}
		last, _ := download(t, h.client, fmt.Sprintf("%sr%d_update/state", url, tc.turns))
		if json.Unmarshal(out, &d) != nil || d.Policy.Strategy != tc.policy || d.State.Digest != contentdigest.Bytes(last) || d.Kind != "stop" ||
			d.Turn != tc.turns || d.Reason != tc.reason || d.Outcome != tc.outcome || d.Evidence.Verdict != tc.verdict ||
			d.Balance.Spent != fmt.Sprint(48*tc.turns) || d.Balance.Available != 384-48*tc.turns || len(d.Evidence.Checks) != 8 {
			t.Fatalf("%s terminal decision %s", tc.name, out)
		}
		if tc.outcome == "accept" {
			if d.Evidence.Candidate == nil || d.Evidence.Candidate.Key != "keep@1" {
				t.Fatal("missing rule")
			}
			for i, c := range d.Evidence.Checks {
				b, _ := download(t, h.client, fmt.Sprintf("%sr%d_selected/copied", url, i+1))
				if c.Turn != i+1 || c.ResultDigest != contentdigest.Bytes(b) {
					t.Fatalf("unbound reading %d", i)
				}
			}
		} else if d.Evidence.Candidate != nil {
			t.Fatal("published insufficient leader")
		}
	}
	if h.gateway.Calls() != 3*len(scripts) || h.gateway.CompletedStages() != len(scripts) {
		t.Fatalf("calls=%d stages=%d", h.gateway.Calls(), h.gateway.CompletedStages())
	}
}
