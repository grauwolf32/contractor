//go:build e2e

package e2e

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
)

// Use the shipped identities and the same model replies for both arms.
// The gateway never chooses a target. A reply for the wrong one must fail update.
func TestResearchPairAcrossProductionProcesses(t *testing.T) {
	t.Run("paired", testResearchPair)
	t.Run("open", testOpenResearch)
	t.Run("typed", testResearchChoices)
	t.Run("views", testResearchReviewViews)
	t.Run("evidence", testResearchEvidence)
}

func testResearchPair(t *testing.T) {
	root := repoRoot(t)
	read := func(name string) []byte {
		b, err := os.ReadFile(filepath.Join(root, name))
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	simple := string(read("configs/workflows/research_simple_v4.yaml"))
	paired := strings.NewReplacer("research-simple", "research-adaptive", "explore-verify@1", "adaptive@1", "          cutoff: {source: literal, value: \"1\"}\n", "").Replace(simple)
	if paired != string(read("configs/workflows/research_adaptive_v4.yaml")) {
		t.Fatal("policy comparison changed more than identity or policy")
	}
	cases := []struct {
		key, workflow string
		ids           []string
	}{
		{"pair-simple", "research-simple@4", []string{"morning", "weekend"}},
		{"pair-adaptive", "research-adaptive@4", []string{"weekend", "morning"}},
		{"pair-early", "research-adaptive@4", nil},
		{"pair-checked", "checked-adaptive@1", []string{"weekend", "morning"}},
	}
	const draft = "Test daylight against working days."
	proposal := func(rule string, weekend bool) map[string]any {
		return map[string]any{"rule": rule, "scope": "ordinary days", "assumptions": "fixed clock",
			"forecasts": []map[string]any{{"check": "morning", "value": true}, {"check": "weekend", "value": weekend}}}
	}
	var scripts []domainGatewayStage
	stage := func(ns, name, tool string, args map[string]any, required, forbidden string) {
		answer := toolGatewayStep(tool, fixedArguments(args))
		answer.validate = func(request map[string]any) error {
			data, err := json.Marshal(request["messages"])
			if err != nil {
				return err
			}
			if !bytes.Contains(data, []byte(required)) || forbidden != "" && bytes.Contains(data, []byte(forbidden)) {
				return fmt.Errorf("wrong research context in %s, expected %q without %q", ns, required, forbidden)
			}
			return nil
		}
		scripts = append(scripts, domainGatewayStage{name: ns, tools: []string{"read_research_context", tool}, steps: []domainGatewayStep{
			toolGatewayStep("read_research_context", fixedArguments(map[string]any{})), answer,
			finalGatewayStep("Saved "+name, map[string]domainArtifactBinding{name: {namespace: ns, name: name}}),
		}})
	}
	for _, tc := range cases {
		start := len(scripts)
		stage("r1_execute_c1_author", "draft", "record_research_draft", map[string]any{"text": draft}, "A desk lamp", "drew no power")
		proposals := []map[string]any{proposal("on during daylight", true), proposal("on on working days", false)}
		if tc.ids == nil {
			proposals = []map[string]any{}
		}
		stage("r1_execute_c1_interpreter", "proposals", "record_research_candidates", map[string]any{"reason": "evaluate schedules", "candidates": proposals}, draft, "drew no power")
		for i, id := range tc.ids {
			phrase := "photograph shows"
			if id == "weekend" {
				phrase = "drew no power"
			}
			stage(fmt.Sprintf("r%d_execute_c2_observer", i+2), "observation", "record_research_observation", map[string]any{"reason": "instrument", "observed": id == "morning"}, phrase, "v1_1@1")
		}
		if tc.key == "pair-checked" {
			// Interrupt delivery once at each role, including the draft read by
			// another Worker. The correction exposes only the granted writer.
			original := slices.Clone(scripts[start:])
			scripts = scripts[:start]
			for _, s := range original {
				write, finish := s.steps[1], s.steps[2]
				s.steps = []domainGatewayStep{s.steps[0], finalGatewayStep("Ready before recording.", nil)}
				slot := map[string]string{"record_research_draft": "draft", "record_research_candidates": "proposals", "record_research_observation": "observation"}[write.tool]
				checkContext := write.validate
				write.validate = func(req map[string]any) error {
					data, _ := json.Marshal(req["messages"])
					if strings.Count(string(data), "required deliverable '"+slot+"' is missing") != 1 {
						return fmt.Errorf("expected one reminder for %s", slot)
					}
					return checkContext(req)
				}
				scripts = append(scripts, s, domainGatewayStage{name: s.name + "-repair", tools: []string{write.tool}, steps: []domainGatewayStep{write, finish}})
			}
		}
		if tc.ids == nil {
			stage("r2_early", "review", "record_research_review", map[string]any{"decision": "insufficient", "candidate": "", "observations": []string{}, "reason": "Need a testable alternative."}, "Explain when", "drew no power")
		} else {
			stage("r3_last", "review", "record_research_review", map[string]any{"decision": "sufficient", "candidate": "v1_2@1", "observations": tc.ids, "reason": "Only working days explains the weekend reading."}, "on on working days", "drew no power")
		}
	}
	h := startFindingsHarnessWithBudget(t, scripts, false, 7*time.Minute, func(root string) {
		checked := strings.NewReplacer("research-adaptive", "checked-adaptive", `version: "4"`, `version: "1"`, "call: {selector:", "call: {checkWorkerResults: true, selector:").Replace(paired)
		if err := os.WriteFile(filepath.Join(root, "workflows/checked-adaptive.yaml"), []byte(checked), 0600); err != nil {
			t.Fatal(err)
		}
	})
	inputs := map[string]artifactRef{}
	for _, key := range []string{"state", "source", "measurements"} {
		inputs[key] = uploadProjectArtifact(t, h.client, h.baseURL, key, "application/json", read("tools/researchcycle/testdata/research-pair/"+key+".json"))
	}
	for _, tc := range cases {
		url := researchRun(t, h, tc.workflow, tc.key, inputs)
		out, _ := download(t, h.client, url+"outputs/result")
		var review struct {
			Schema, Decision, Candidate string
			Turn                        int
			State                       struct {
				Digest string
				Ref    struct{ Namespace, Name, Revision string }
			}
			Observations []string
		}
		turns := 1 + len(tc.ids)
		last, _ := download(t, h.client, fmt.Sprintf("%sr%d_update/state", url, turns))
		if json.Unmarshal(out, &review) != nil || review.Schema != "contractor.research.review.v1" || review.Turn != turns || review.State.Digest != contentdigest.Bytes(last) || review.State.Ref.Namespace != fmt.Sprintf("r%d_update", turns) || review.State.Ref.Name != "state" || review.State.Ref.Revision == "" || !slices.Equal(review.Observations, tc.ids) {
			t.Fatalf("%s wrong final review %s", tc.key, out)
		}
		var state struct {
			Observations []struct {
				ID       string
				Observed *bool
			}
			History []struct {
				Productive bool
				Trace      struct {
					Target  string
					Balance struct{ Spent string }
				}
			}
		}
		spent := 48 * (turns + 1)
		if tc.key == "pair-checked" {
			spent += 16 * (turns + 1)
		}
		if json.Unmarshal(last, &state) != nil || len(state.Observations) != len(tc.ids) || len(state.History) != turns || state.History[turns-1].Trace.Balance.Spent != fmt.Sprint(spent) {
			t.Fatalf("%s wrong history %s", tc.key, last)
		}
		if tc.ids == nil {
			if review.Decision != "insufficient" || review.Candidate != "" || state.History[0].Productive {
				t.Fatalf("unfounded judgement %s", out)
			}
			continue
		}
		if review.Decision != "sufficient" || review.Candidate != "v1_2@1" {
			t.Fatalf("lost model judgement %s", out)
		}
		for i, id := range tc.ids {
			row := state.Observations[i]
			if state.History[i+1].Trace.Target != id+"@1" || row.ID != id || row.Observed == nil || *row.Observed != (id == "morning") {
				t.Fatalf("%s wrong question or answer %s", tc.key, last)
			}
		}
	}
	if h.gateway.CompletedStages() != len(scripts) || len(h.gateway.Failures()) > 0 {
		t.Fatal("missing or duplicate worker", h.gateway.Failures())
	}
}

func researchRun(t *testing.T, h *findingsHarness, workflow, key string, inputs map[string]artifactRef) string {
	t.Helper()
	body, _ := json.Marshal(map[string]any{"workflow": workflow, "parameters": map[string]string{}, "artifacts": inputs})
	req, err := http.NewRequestWithContext(h.ctx, http.MethodPost, h.baseURL+"/v1/runs", bytes.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Authorization", "Bearer "+publicToken)
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Idempotency-Key", key)
	resp := do(t, h.client, req, http.StatusAccepted)
	var created runCreateResponse
	decodeResponse(t, resp, &created)
	resp.Body.Close()
	waitForFindingsRun(t, h, created.RunID, "succeeded")
	return h.baseURL + "/v1/runs/" + created.RunID + "/artifacts/"
}
