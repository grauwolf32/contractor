//go:build e2e

package e2e

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
)

// Both subjects use fresh Project bindings. The last review includes the
// observation that exhausted the repeat, even if it is from a previous source.
func TestInquiryMaterialsAcrossProductionProcesses(t *testing.T) {
	type fields = map[string]any
	const provisional = "provisional-sentinel"
	const unrelated = "unselected-sentinel"
	const hidden = "pending-forecast-sentinel"
	const lead = "Протокол. "
	subjects := []struct {
		goal, quote, exit string
		turns             int
	}{
		{"Explain the venue decision", "Board agreed", "r3_early", 2},
		{"Explain the parcel route", "Depot closed", "r3_last", 3},
	}
	var scripts []domainGatewayStage
	for _, sub := range subjects {
		add := func(stage, role, tool string, args fields, want string, handles ...string) {
			names := []string{"read_inquiry", tool}
			if role == "ask" {
				names = []string{"read_inquiry", "ask_question", "request_review"}
			}
			read := func(args fields) domainGatewayStep { return toolGatewayStep("read_inquiry", fixedArguments(args)) }
			steps := []domainGatewayStep{read(fields{})}
			for _, handle := range handles {
				steps = append(steps, read(fields{"handle": handle}))
			}
			steps = append(steps, toolGatewayStep(tool, fixedArguments(args)))
			writer := len(steps) - 1
			if role != "review" {
				result := map[string]string{"ask": "decision", "observe": "observation", "assess": "state"}[role]
				steps = append(steps, finalGatewayStep("Saved "+result, map[string]domainArtifactBinding{result: {namespace: stage, name: result}}))
			}
			for i := range steps {
				steps[i].validate = func(req fields) error {
					b, _ := json.Marshal(req["messages"])
					contains := func(s string) bool { return bytes.Contains(b, []byte(s)) }
					if contains(unrelated) || (role == "observe" && (contains(hidden) || contains(sub.goal))) || (role == "review" && contains(provisional)) ||
						((role == "ask" || role == "assess") && contains(lead)) {
						return fmt.Errorf("unassigned evidence in %s step %d", stage, i)
					}
					if i == writer && (!contains(want) || len(handles) > 0 && (!contains(lead) || !contains(sub.quote))) {
						return fmt.Errorf("missing role projection or document window in %s", stage)
					}
					return nil
				}
			}
			scripts = append(scripts, domainGatewayStage{name: stage, tools: names, steps: steps})
		}
		var turns []int
		var handles []string
		for i := range sub.turns {
			prefix := fmt.Sprintf("r%d_", i+1)
			q := fmt.Sprintf("Check account number %d", i+1)
			handle := fmt.Sprintf("D%d", i%2+1)
			turns = append(turns, i+1)
			handles = append(handles, handle)
			add(prefix+"ask", "ask", "ask_question", fields{"question": q, "predictions": []fields{{"hypothesis": hidden, "expected": "A recorded event"}}}, sub.goal)
			add(prefix+"observe", "observe", "record_observation", fields{"interpretation": "Check the record.", "quote": sub.quote, "handle": handle}, q, handle)
			add(prefix+"assess", "assess", "assess_evidence", fields{"reason": provisional, "gap": "Check context.", "leader": "H1", "citations": turns}, hidden)
		}
		if sub.turns == 2 {
			add("r3_ask", "ask", "request_review", fields{"reason": "Ready for review."}, provisional)
		}
		args := fields{"reason": "Review complete.", "citations": turns}
		if sub.turns == 2 {
			args["winner"] = "H1"
		}
		add(sub.exit, "review", "finish_inquiry", args, hidden, handles...)
	}
	// Keep the single-text profile usable on the second subject.
	add := inquiryStageBuilder(&scripts)
	add("r1_ask", "ask", "ask_question", fields{"question": "Where was the parcel?", "predictions": []fields{}}, subjects[1].goal, subjects[1].quote)
	add("r1_observe", "observe", "record_observation", fields{"quote": subjects[1].quote, "interpretation": "Check the depot."}, subjects[1].quote, subjects[1].goal)
	add("r1_assess", "assess", "assess_evidence", fields{"reason": provisional, "gap": "Check the date.", "citations": []int{1}}, subjects[1].quote, provisional)
	add("r2_ask", "ask", "request_review", fields{"reason": "No further questions."}, provisional, unrelated)
	add("r2_early", "review", "finish_inquiry", fields{"reason": "Needs more evidence.", "citations": []int{1}}, subjects[1].quote, provisional)
	scripts[len(scripts)-1].steps = scripts[len(scripts)-1].steps[:2]
	h := startFindingsHarnessWithBudget(t, scripts, false, 10*time.Minute, nil)
	for i, sub := range subjects {
		p := createProjectResource(t, h.client, h.baseURL, fmt.Sprintf("inquiry-subject-%d", i)).ProjectID
		upload := func(name, media, text string) artifactRef {
			return uploadProjectScopeArtifact(t, h.client, h.baseURL, p, "docs", name, media, []byte(text))
		}
		goal := upload("goal", "text/plain", sub.goal)
		docs := []artifactRef{upload("log", "text/plain", lead+sub.quote+"."), upload("manual", "text/markdown", lead+sub.quote+".")}
		upload("other", "text/plain", unrelated)
		inputs := map[string]artifactRef{"goal": goal}
		request := fields{"workflow": "research-open@3", "artifacts": inputs}
		if i == 0 {
			request["materialSets"] = map[string][]artifactRef{"materials": {docs[1], docs[0]}}
		} else {
			data := []byte(lead + sub.quote + ".")
			rows := []fields{}
			for n, ref := range docs {
				rows = append(rows, fields{"scope_kind": "project", "scope_id": p, "ref": ref, "media_type": []string{"text/plain", "text/markdown"}[n], "digest": contentdigest.Bytes(data), "size_bytes": len(data)})
			}
			raw, err := json.Marshal(fields{"schema": "contractor.material-set.v1", "materials": rows})
			if err != nil {
				t.Fatal(err)
			}
			inputs["materials"] = upload("selection", "application/json", string(raw))
		}
		body, err := json.Marshal(request)
		if err != nil {
			t.Fatal(err)
		}
		rid := postProjectRun(t, h.client, h.baseURL, p, fmt.Sprintf("inquiry-%d", i), body, false)
		req, err := http.NewRequestWithContext(h.ctx, http.MethodPut, h.baseURL+"/v1/projects/"+p+"/artifacts/docs/log", strings.NewReader(unrelated))
		if err != nil {
			t.Fatal(err)
		}
		req.Header.Set("Authorization", "Bearer "+publicToken)
		req.Header.Set("Content-Type", "text/plain")
		req.Header.Set("If-Match", fmt.Sprintf("%q", *docs[0].Revision))
		do(t, h.client, req, http.StatusOK).Body.Close()
		waitForFindingsRun(t, h, rid, "succeeded")
		base := h.baseURL + "/v1/runs/" + rid + "/artifacts/"
		verdict, _ := download(t, h.client, base+"outputs/result")
		saved, _ := download(t, h.client, base+sub.exit+"/review")
		var result struct {
			Decision, Goal string
			Evidence       []struct {
				Turn                     int
				Source, Record, Decision artifactRef
				Quote                    string
				Passage                  struct {
					Handle         string
					Origin, Member artifactRef
					Start, End     int
				}
			}
		}
		if json.Unmarshal(verdict, &result) != nil || !bytes.Equal(verdict, saved) || len(result.Evidence) != sub.turns || result.Goal != sub.goal || result.Decision != []string{"sufficient", "insufficient"}[i] {
			t.Fatalf("incorrect %s review", sub.exit)
		}
		for n, row := range result.Evidence {
			cite := row.Passage
			want := docs[n%2]
			if row.Turn != n+1 || row.Quote != sub.quote || row.Source.Name != "materials" || row.Source.Revision == nil || row.Record.Namespace != fmt.Sprintf("r%d_observe", n+1) || row.Decision.Namespace != fmt.Sprintf("r%d_ask", n+1) ||
				cite.Origin.Name != want.Name || cite.Origin.Revision == nil || *cite.Origin.Revision != *want.Revision || cite.Member.Revision == nil || cite.Member.Namespace != "material-inputs" || cite.Start != len(lead) || cite.End != len(lead+sub.quote) ||
				cite.Handle != fmt.Sprintf("D%d", n%2+1) {
				t.Fatalf("misdirected citation %d", n+1)
			}
			raw, _ := download(t, h.client, base+cite.Member.Namespace+"/"+cite.Member.Name)
			if string(raw) != lead+sub.quote+"." {
				t.Fatal("citation followed a changed binding")
			}
		}
		if i == 1 {
			legacy, err := json.Marshal(fields{"workflow": "research-open@2", "artifacts": map[string]artifactRef{"goal": goal, "material": docs[1]}})
			if err != nil {
				t.Fatal(err)
			}
			lid := postProjectRun(t, h.client, h.baseURL, p, "single-document", legacy, false)
			waitForFindingsRun(t, h, lid, "succeeded")
			result, _ := download(t, h.client, h.baseURL+"/v1/runs/"+lid+"/artifacts/outputs/result")
			if !bytes.Contains(result, []byte(sub.quote)) || bytes.Contains(result, []byte(`"passage"`)) {
				t.Fatal("changed single-text evidence")
			}
		}
	}
	if len(h.gateway.Failures()) > 0 {
		t.Fatal(h.gateway.Failures())
	}
}
