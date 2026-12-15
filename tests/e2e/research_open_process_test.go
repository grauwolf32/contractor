//go:build e2e

package e2e

import (
	"bytes"
	"encoding/json"
	"fmt"
	"testing"
	"time"
)

// Both subjects run the same Workflow. Only the assigned text and scripted
// model judgements change. Verify the actual tool list and information flow.
func testOpenResearch(t *testing.T) {
	type fields = map[string]any
	var scripts []domainGatewayStage
	add := func(namespace, role, tool string, args fields, want, hidden string) {
		names := []string{"read_inquiry", tool}
		result := map[string]string{"ask": "decision", "observe": "observation", "assess": "state", "review": "review"}[role]
		if role == "ask" {
			names = []string{"read_inquiry", "ask_question", "request_review"}
		}
		if role == "ask" || role == "review" {
			names = append(names, "list_project_findings", "read_project_finding")
		}
		answer := toolGatewayStep(tool, fixedArguments(args))
		answer.validate = func(req fields) error {
			data, _ := json.Marshal(req["messages"])
			if !bytes.Contains(data, []byte(want)) || hidden != "" && bytes.Contains(data, []byte(hidden)) {
				return fmt.Errorf("incorrect %s projection for %s", role, namespace)
			}
			return nil
		}
		scripts = append(scripts, domainGatewayStage{name: namespace, tools: names, steps: []domainGatewayStep{
			toolGatewayStep("read_inquiry", fixedArguments(fields{})), answer,
			finalGatewayStep("Saved "+result, map[string]domainArtifactBinding{result: {namespace: namespace, name: result}}),
		}})
	}
	const first = "What changed?"
	const second = "Was the replacement approved?"
	const clue = "Change of venue"
	const claim = "The replacement was approved"
	const mark = "provisional-only"
	ask := func(i int, q string, ps []fields, want, hide string) {
		add(fmt.Sprintf("r%d_ask", i), "ask", "ask_question", fields{"question": q, "predictions": ps}, want, hide)
	}
	record := func(i int, q string, a fields, hide string) {
		add(fmt.Sprintf("r%d_observe", i), "observe", "record_observation", a, q, hide)
	}
	assess := func(i int, leader, expect string) {
		a := fields{"reason": mark, "gap": "Look for a missing exception.", "citations": []int{}}
		if leader != "" {
			a["leader"] = leader
			a["citations"] = []int{i}
		}
		add(fmt.Sprintf("r%d_assess", i), "assess", "assess_evidence", a, expect, mark)
	}
	ask(1, first, []fields{}, "venue decision", clue)
	record(1, first, fields{"interpretation": "Check the substitute.", "quote": clue}, "venue decision")
	assess(1, "", clue)
	ask(2, second, []fields{{"hypothesis": claim, "expected": "explicit approval"}, {"hypothesis": "Still pending", "expected": "awaiting review"}}, clue, "Board agreed")
	record(2, second, fields{"interpretation": "Approval recorded.", "quote": "Board agreed"}, claim)
	assess(2, "H1", "Board agreed")
	add("r3_ask", "ask", "request_review", fields{"reason": "No unresolved alternatives."}, mark, "")
	add("r3_early", "review", "finish_inquiry", fields{"reason": "Approval confirmed.", "citations": []int{2}, "winner": "H1"}, claim, mark)
	for i, q := range []string{"What is missing?", "What caused the gap?", "Is the cause documented?"} {
		ask(i+1, q, []fields{{"hypothesis": "Transport delay", "expected": "delay recorded"}}, "delivery status", "retained fragment")
		record(i+1, q, fields{"interpretation": fmt.Sprintf("unresolved gap %d", i+1)}, "Transport delay")
		assess(i+1, "", fmt.Sprintf("unresolved gap %d", i+1))
	}
	add("r3_last", "review", "finish_inquiry", fields{"reason": "No support.", "citations": []int{}}, "unresolved gap 3", mark)
	h := startFindingsHarnessWithBudget(t, scripts, false, 7*time.Minute, nil)
	for i, tc := range []struct{ goal, source, decision string }{
		{"Explain the venue decision", "Change of venue. Board agreed.", "sufficient"},
		{"Determine the delivery status", "Only a retained fragment.", "insufficient"},
	} {
		inputs := map[string]artifactRef{}
		for key, value := range map[string]string{"goal": tc.goal, "material": tc.source} {
			inputs[key] = uploadProjectArtifact(t, h.client, h.baseURL, fmt.Sprintf("open-%s-%d", key, i), "text/plain", []byte(value))
		}
		url := researchRun(t, h, "research-open@1", fmt.Sprintf("open-%d", i), inputs)
		out, _ := download(t, h.client, url+"outputs/result")
		var got struct {
			Decision, Conclusion, Winner string
			History                      struct{ Namespace, Revision string }
			Evidence                     []struct {
				Quote  string
				Source struct{ Revision string }
			}
		}
		if err := json.Unmarshal(out, &got); err != nil || got.Decision != tc.decision || got.History.Revision == "" {
			t.Fatalf("invalid review %s", out)
		}
		if i == 0 && (got.History.Namespace != "r2_assess" || got.Conclusion != claim || got.Winner != "H1" || len(got.Evidence) != 1 || got.Evidence[0].Quote != "Board agreed" || got.Evidence[0].Source.Revision == "") {
			t.Fatalf("lost early evidence %s", out)
		}
		if i == 1 && (got.History.Namespace != "r3_assess" || got.Winner != "" || len(got.Evidence) != 0) {
			t.Fatalf("lost final turn %s", out)
		}
	}
	if h.gateway.CompletedStages() != len(scripts) || len(h.gateway.Failures()) > 0 {
		t.Fatal("missing or duplicate worker", h.gateway.Failures())
	}
}
