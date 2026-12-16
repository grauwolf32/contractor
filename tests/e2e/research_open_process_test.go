//go:build e2e

package e2e

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
	"testing"
	"time"
)

func inquiryStageBuilder(scripts *[]domainGatewayStage) func(string, string, string, map[string]any, string, string) {
	type fields = map[string]any
	return func(namespace, role, tool string, args fields, want, hidden string) {
		names := []string{"read_inquiry", tool}
		result := map[string]string{"ask": "decision", "propose": "decision", "select": "decision", "observe": "observation", "assess": "state", "review": "review"}[role]
		if role == "ask" {
			names = []string{"read_inquiry", "ask_question", "request_review"}
		}
		if role == "propose" {
			names = []string{"read_inquiry", "propose_questions", "request_review"}
		}
		if role == "ask" || role == "review" || role == "propose" {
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
		*scripts = append(*scripts, domainGatewayStage{name: namespace, tools: names, steps: []domainGatewayStep{
			toolGatewayStep("read_inquiry", fixedArguments(fields{})), answer,
			finalGatewayStep("Saved "+result, map[string]domainArtifactBinding{result: {namespace: namespace, name: result}}),
		}})
	}
}

// Both subjects run the same Workflow. Only the assigned text and scripted
// model judgements change. Verify the actual tool list and information flow.
func testOpenResearch(t *testing.T) {
	type fields = map[string]any
	var scripts []domainGatewayStage
	add := inquiryStageBuilder(&scripts)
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

// These are scripted judgements on one menu. Only the select stage differs.
// Check the actual observer projection and the exact question cited at review.
func TestOpenMenuAcrossProductionProcesses(t *testing.T) {
	type fields = map[string]any
	const first = "What did the secretary record?"
	const second = "What did the board decide?"
	const claim = "The change was approved"
	const quote = "Board agreed"
	const mark = "working assessment"
	menu := fields{
		"hypotheses": []string{claim, "The change was deferred"},
		"questions": []fields{
			{"question": first, "groups": []fields{{"members": []int{1}, "expected": "Approval in the minutes"}}},
			{"question": second, "groups": []fields{{"members": []int{1}, "expected": "Approval"}, {"members": []int{2}, "expected": "Postponement"}}},
		},
	}
	cases := []struct {
		workflow, question, forecast string
		predictions                  int
	}{
		{"research-open-hybrid@1", second, "Approval", 2},
		{"research-open-llm@1", first, "Approval in the minutes", 1},
		{"research-open-hybrid@3", second, "Approval", 2},
		{"research-open-llm@3", first, "Approval in the minutes", 1},
	}
	var scripts []domainGatewayStage
	add := inquiryStageBuilder(&scripts)
	for _, tc := range cases {
		start := len(scripts)
		add("r1_ask", "propose", "propose_questions", menu, "venue decision", quote)
		if tc.question == first {
			add("r1_select", "select", "choose_question", fields{"number": 1}, second, quote)
		}
		add("r1_observe", "observe", "record_observation", fields{"interpretation": "Approved.", "quote": quote}, tc.question, claim)
		add("r1_assess", "assess", "assess_evidence", fields{"reason": mark, "leader": "H1", "gap": "Look for a correction.", "citations": []int{1}}, claim, mark)
		add("r2_ask", "propose", "request_review", fields{"reason": "No open question."}, mark, "original minutes")
		add("r2_early", "review", "finish_inquiry", fields{"reason": "Approval confirmed.", "winner": "H1", "citations": []int{1}}, claim, mark)
		if strings.HasSuffix(tc.workflow, "@3") {
			// No scripted continuation after either decision or the terminal review.
			for _, idx := range []int{start, len(scripts) - 2, len(scripts) - 1} {
				scripts[idx].steps = scripts[idx].steps[:2]
			}
		}
	}
	// Each pair uses a five-minute harness budget at the normal registry heartbeat.
	h := startFindingsHarnessWithBudget(t, scripts, false, 10*time.Minute, nil)
	inputs := map[string]artifactRef{}
	for name, data := range map[string]string{"goal": "Explain the venue decision", "material": "Secretary's original minutes. Board agreed."} {
		inputs[name] = uploadProjectArtifact(t, h.client, h.baseURL, "menu-"+name, "text/plain", []byte(data))
	}
	for i, tc := range cases {
		url := researchRun(t, h, tc.workflow, fmt.Sprintf("menu-%d", i), inputs)
		if strings.HasSuffix(tc.workflow, "@3") {
			var status runStatus
			auditProgramGET(t, h.client, strings.TrimSuffix(url, "/artifacts/"), &status)
			count := 0
			for _, a := range status.Attempts {
				if a.Stage != "r1_ask" && a.Stage != "r2_ask" {
					continue
				}
				var result struct {
					Summary   string
					Artifacts map[string]artifactRef
				}
				if json.Unmarshal(a.Result, &result) != nil || result.Summary != "Inquiry decision saved." || result.Artifacts["decision"].Revision == nil || *result.Artifacts["decision"].Revision == "" || a.Metrics == nil || !a.Metrics.ReportsComplete || a.Metrics.ModelCalls != 2 || a.Metrics.TotalTokens != 32 || a.Metrics.ToolFailures != 0 {
					t.Fatalf("%s %s unexpected decision %s or accounting %+v", tc.workflow, a.Stage, a.Result, a.Metrics)
				}
				count++
			}
			if count != 2 {
				t.Fatalf("expected menu and stop, got %d", count)
			}
		}
		data, _ := download(t, h.client, url+"outputs/result")
		var got struct {
			Decision, Conclusion, Winner string
			Evidence                     []struct {
				Question, Quote string
				Predictions     []struct{ Hypothesis, Expected string }
				Source          struct{ Revision string }
			}
		}
		if err := json.Unmarshal(data, &got); err != nil || got.Decision != "sufficient" || got.Conclusion != claim || got.Winner != "H1" || len(got.Evidence) != 1 {
			t.Fatalf("%s wrong review %s", tc.workflow, data)
		}
		evidence := got.Evidence[0]
		if evidence.Question != tc.question || evidence.Quote != quote || evidence.Source.Revision == "" ||
			len(evidence.Predictions) != tc.predictions || evidence.Predictions[0].Hypothesis != claim ||
			evidence.Predictions[0].Expected != tc.forecast {
			t.Fatalf("%s wrong evidence %+v", tc.workflow, evidence)
		}
	}
	if h.gateway.CompletedStages() != len(scripts) || len(h.gateway.Failures()) > 0 {
		t.Fatal("missing or duplicate worker", h.gateway.Failures())
	}
}

// Same material and model judgements. The terminal version has no reply in
// the Gateway script after finish_inquiry, including for a justified abstention.
func TestInquiryReviewReceiptAcrossProductionProcesses(t *testing.T) {
	for _, tc := range []struct {
		answer, reason, exit string
		turns                int
	}{
		{"sufficient", "Signed resolution.", "r2_early", 1},
		{"insufficient", "Approval could be provisional.", "r3_last", 3},
	} {
		t.Run(tc.answer, func(t *testing.T) {
			testInquiryReviewReceipt(t, tc.answer, tc.reason, tc.exit, tc.turns)
		})
	}
}

func testInquiryReviewReceipt(t *testing.T, answer, reason, exit string, turns int) {
	type fields = map[string]any
	const claim = "The change was approved"
	const mark = "Provisional assessment"
	const quote = "Board agreed"
	const receipt = "Review saved. See the review artifact for the decision, reason and evidence."
	questions := []string{"What was decided?", "Who agreed?", "Were conditions recorded?"}
	var scripts []domainGatewayStage
	add := inquiryStageBuilder(&scripts)
	for _, terminal := range []bool{false, true} {
		for i, question := range questions[:turns] {
			prefix := fmt.Sprintf("r%d_", i+1)
			add(prefix+"ask", "ask", "ask_question", fields{
				"question": question, "predictions": []fields{{"hypothesis": claim, "expected": "Approval"}},
			}, "venue decision", "original minutes")
			add(prefix+"observe", "observe", "record_observation", fields{
				"interpretation": "Check the minutes.", "quote": quote,
			}, question, claim)
			add(prefix+"assess", "assess", "assess_evidence", fields{
				"reason": mark, "leader": "H1", "gap": "Check scope.", "citations": []int{1},
			}, claim, mark)
		}
		if turns == 1 {
			add("r2_ask", "ask", "request_review", fields{"reason": "No more questions."}, mark, "original minutes")
		}
		args := fields{"reason": reason, "citations": []int{1}}
		if answer == "sufficient" {
			args["winner"] = "H1"
		}
		add(exit, "review", "finish_inquiry", args, claim, mark)
		if terminal {
			review := &scripts[len(scripts)-1]
			review.steps = review.steps[:2]
		}
	}
	h := startFindingsHarnessWithBudget(t, scripts, false, 8*time.Minute, nil)
	inputs := map[string]artifactRef{}
	for name, data := range map[string]string{"goal": "Explain the venue decision", "material": "Secretary's original minutes. Board agreed."} {
		inputs[name] = uploadProjectArtifact(t, h.client, h.baseURL, "receipt-"+name, "text/plain", []byte(data))
	}
	for i, terminal := range []bool{false, true} {
		workflow, summary, calls := "research-open@1", "Saved review", int64(3)
		if terminal {
			workflow, summary, calls = "research-open@2", receipt, 2
		}
		url := researchRun(t, h, workflow, fmt.Sprintf("receipt-%d", i), inputs)
		out, _ := download(t, h.client, url+"outputs/result")
		local, _ := download(t, h.client, url+exit+"/review")
		var got struct {
			Decision, Conclusion, Winner, Reason string
			History                              struct{ Namespace, Revision string }
			Evidence                             []struct {
				Quote            string
				Source, Decision struct{ Revision string }
			}
		}
		if !bytes.Equal(out, local) || json.Unmarshal(out, &got) != nil || got.Decision != answer || got.Reason != reason || got.History.Namespace != fmt.Sprintf("r%d_assess", turns) || got.History.Revision == "" || len(got.Evidence) != 1 {
			t.Fatalf("%s wrong or rewritten verdict %s", workflow, out)
		}
		row := got.Evidence[0]
		if row.Quote != quote || row.Source.Revision == "" || row.Decision.Revision == "" ||
			answer == "sufficient" && (got.Winner != "H1" || got.Conclusion != claim) ||
			answer == "insufficient" && (got.Winner != "" || got.Conclusion != "") {
			t.Fatalf("%s incorrect review %s", workflow, out)
		}
		var status runStatus
		auditProgramGET(t, h.client, strings.TrimSuffix(url, "/artifacts/"), &status)
		if len(status.Attempts) != len(scripts)/2 {
			t.Fatalf("unexpected stage count %d", len(status.Attempts))
		}
		last := status.Attempts[len(status.Attempts)-1]
		var result struct{ Summary string }
		// The stage aggregates the Planner's A2A dispatch and two Worker tools.
		if json.Unmarshal(last.Result, &result) != nil || result.Summary != summary ||
			last.Metrics == nil || !last.Metrics.ReportsComplete ||
			last.Metrics.ModelCalls != calls || last.Metrics.TotalTokens != 16*calls ||
			last.Metrics.ToolCalls != 3 || last.Metrics.ToolFailures != 0 {
			t.Fatalf("%s incorrect summary %q or accounting %+v", workflow, result.Summary, last.Metrics)
		}
	}
	if h.gateway.CompletedStages() != len(scripts) || len(h.gateway.Failures()) > 0 {
		t.Fatal("missing or duplicate worker", h.gateway.Failures())
	}
}
