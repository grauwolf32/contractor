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
	root := repoRoot(t)
	read := func(name string) []byte {
		b, err := os.ReadFile(filepath.Join(root, name))
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	simple := string(read("configs/workflows/research_simple.yaml"))
	paired := strings.NewReplacer("research-simple", "research-adaptive", "explore-verify@1", "adaptive@1", "          cutoff: {source: literal, value: \"1\"}\n", "").Replace(simple)
	if paired != string(read("configs/workflows/research_adaptive.yaml")) {
		t.Fatal("policy comparison changed more than identity or policy")
	}
	cases := []struct {
		key, workflow string
		ids           []string
	}{
		{"pair-simple", "research-simple@1", []string{"morning", "weekend"}},
		{"pair-adaptive", "research-adaptive@1", []string{"weekend", "morning"}},
		{"pair-early", "research-adaptive@1", nil},
	}
	const draft = "Test daylight against working days."
	const proposals = `{"schema":"contractor.research.result.v1","turn":0,"action":"explore","target":"schedule@1","kind":"candidates","reason":"two schedules",
        "candidates":[{"key":"days","rule":"on during daylight","scope":"ordinary days","assumptions":"fixed clock","reserve":false,"predictions":{}},
        {"key":"work","rule":"on on working days","scope":"ordinary days","assumptions":"weekends off","reserve":false,"predictions":{}}],
        "checks":[{"id":"morning","question":"On at nine on Monday?","group":"camera","channel":"evidence","outcomes":[true,false],"predictions":{"days":{"value":true},"work":{"value":true}}},
        {"id":"weekend","question":"On at noon on Saturday?","group":"meter","channel":"evidence","outcomes":[true,false],"predictions":{"days":{"value":true},"work":{"value":false}}}]}`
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
	write := func(ns, name, media, body, required, forbidden string) {
		stage(ns, name, "write_text_artifact", map[string]any{"name": name, "media_type": media, "text": body}, required, forbidden)
	}
	for _, tc := range cases {
		write("r1_execute_c1_author", "draft", "text/plain", draft, "A desk lamp", "drew no power")
		proposal := proposals
		if tc.ids == nil {
			proposal = `{"schema":"contractor.research.result.v1","turn":0,"action":"explore","target":"schedule@1","kind":"inconclusive","reason":"no proposal"}`
		}
		write("r1_execute_c1_interpreter", "copied", "application/json", proposal, draft, "drew no power")
		for i, id := range tc.ids {
			body := fmt.Sprintf(`{"schema":"contractor.research.result.v1","turn":%d,"action":"observe","target":"%s@1","kind":"reading","observed":%t,"reason":"instrument"}`, i+1, id, id == "morning")
			phrase := "photograph shows"
			if id == "weekend" {
				phrase = "drew no power"
			}
			write(fmt.Sprintf("r%d_execute_c2_observer", i+2), "copied", "application/json", body, phrase, "v1_1@1")
		}
		if tc.ids == nil {
			stage("r2_early", "review", "record_research_review", map[string]any{"decision": "insufficient", "candidate": "", "observations": []string{}, "reason": "Need a testable alternative."}, "Explain when", "drew no power")
		} else {
			stage("r3_last", "review", "record_research_review", map[string]any{"decision": "sufficient", "candidate": "v1_2@1", "observations": tc.ids, "reason": "Only working days explains the weekend reading."}, "on on working days", "drew no power")
		}
	}
	h := startFindingsHarnessWithBudget(t, scripts, false, 7*time.Minute, nil)
	inputs := map[string]artifactRef{}
	for _, key := range []string{"state", "source", "measurements"} {
		inputs[key] = uploadProjectArtifact(t, h.client, h.baseURL, key, "application/json", read("tools/researchcycle/testdata/research-pair/"+key+".json"))
	}
	for _, tc := range cases {
		body, _ := json.Marshal(map[string]any{"workflow": tc.workflow, "parameters": map[string]string{}, "artifacts": inputs})
		req, err := http.NewRequestWithContext(h.ctx, http.MethodPost, h.baseURL+"/v1/runs", bytes.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		req.Header.Set("Authorization", "Bearer "+publicToken)
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("Idempotency-Key", tc.key)
		resp := do(t, h.client, req, http.StatusAccepted)
		var created runCreateResponse
		decodeResponse(t, resp, &created)
		resp.Body.Close()
		waitForFindingsRun(t, h, created.RunID, "succeeded")
		url := h.baseURL + "/v1/runs/" + created.RunID + "/artifacts/"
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
		if json.Unmarshal(last, &state) != nil || len(state.Observations) != len(tc.ids) || len(state.History) != turns || state.History[turns-1].Trace.Balance.Spent != fmt.Sprint(64*(turns+1)) {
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
