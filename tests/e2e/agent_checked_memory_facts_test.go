//go:build e2e

package e2e

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/url"
	"testing"
	"time"
)

const candidateObservation = "The handover is on Monday."

func noteSelection(omit bool) domainGatewayStage {
	steps := []domainGatewayStep{agentRead("source"), agentNote("private", "excluded-draft")}
	done := finalGatewayStep("Recorded", nil)
	if !omit {
		steps = append(steps, toolGatewayStep("write_memory", func(req map[string]any) (map[string]any, error) {
			reads := findingsToolResponses(req, "read_input")
			if len(reads) != 1 {
				return nil, fmt.Errorf("missing primary read")
			}
			return map[string]any{"name": "candidate", "content": candidateObservation, "kind": "assumption", "source_operations": []any{reads[0]["operationId"]}}, nil
		}))
		done.validate = func(req map[string]any) error {
			writes := findingsToolResponses(req, "write_memory")
			if len(writes) != 2 {
				return fmt.Errorf("missing recorded notes")
			}
			origin, _ := writes[1]["provenance"].(map[string]any)
			states, _ := origin["source_states"].([]any)
			if writes[0]["provenance"] != nil || origin["kind"] != "assumption" || origin["author"] != "author" || len(states) != 1 || states[0] != "matches" || len(origin) != 3 {
				return fmt.Errorf("incorrect linked note projection")
			}
			return nil
		}
	}
	steps = append(steps, done)
	return domainGatewayStage{name: "record", tools: []string{"read_artifact", "write_memory"}, steps: steps}
}

func checkedObservation(publish bool) domainGatewayStage {
	steps := []domainGatewayStep{agentRead("source"), agentRead("memories")}
	if publish {
		// Reject the snapshot as its own corroboration, then cite the original.
		for _, index := range []int{1, 0} {
			steps = append(steps, toolGatewayStep("checked_fact", func(req map[string]any) (map[string]any, error) {
				data, err := assignedText(req, "source", "memories")
				if err != nil || data["source"] != candidateObservation {
					return nil, fmt.Errorf("candidate is unsupported")
				}
				result := findingsToolResponses(req, "read_input")[index]
				return map[string]any{"title": "Handover day", "description": data["source"], "memory_name": "candidate", "operation_id": result["operationId"]}, nil
			}))
		}
	}
	steps = append(steps, toolGatewayStep("write_text_artifact", func(req map[string]any) (map[string]any, error) {
		data, err := assignedText(req, "source", "memories")
		if err != nil {
			return nil, err
		}
		var snapshot struct {
			Notes []struct{ Name, Content string }
		}
		raw, _ := json.Marshal(req["messages"])
		if json.Unmarshal([]byte(data["memories"]), &snapshot) != nil || len(snapshot.Notes) != 1 || snapshot.Notes[0].Name != "candidate" || snapshot.Notes[0].Content != candidateObservation || bytes.Contains(raw, []byte("excluded-draft")) || bytes.Contains([]byte(data["memories"]), []byte("provenance")) {
			return nil, fmt.Errorf("wrong note selection or private disclosure")
		}
		attempts := findingsToolResponses(req, "checked_fact")
		if data["source"] != snapshot.Notes[0].Content && len(attempts) == 0 {
			return agentText("report", "Unresolved"), nil
		}
		if len(attempts) != 2 || attempts[0]["ok"] != false || attempts[1]["finding_id"] == nil {
			return nil, fmt.Errorf("expected rejected snapshot then accepted primary read, got %v", attempts)
		}
		return agentText("report", "Supported"), nil
	}), agentFinish("reviewer", "report"))
	return domainGatewayStage{name: "verify", tools: []string{"checked_fact", "read_artifact", "write_text_artifact"}, steps: steps}
}

func TestAgentCheckedMemoryFacts(t *testing.T) {
	scripts := []domainGatewayStage{noteSelection(false), checkedObservation(true), noteSelection(false), checkedObservation(false), noteSelection(true)}
	h := startFindingsHarnessWithBudget(t, scripts, false, 8*time.Minute, nil)
	for _, c := range []struct{ key, source, report string }{
		{"supported", candidateObservation, "Supported"}, {"zero", "No day has been confirmed.", "Unresolved"}, {"omitted", candidateObservation, ""},
	} {
		project := createProjectResource(t, h.client, h.baseURL, "notes-"+c.key).ProjectID
		run := agentRun(t, h, project, c.key, "checked-memory-facts@1", map[string]artifactRef{"source": agentSource(t, h, project, "document", c.source)})
		want := "succeeded"
		if c.report == "" {
			want = "failed"
		}
		status := waitForFindingsRun(t, h, run, want)
		receipts := findingsReceipts(t, h, run)
		if c.report == "" {
			if len(status.Attempts) != 2 || len(receipts)+len(status.OutputPublications)+len(status.Outputs) != 0 {
				t.Fatal("missing note advanced")
			}
			if a := status.Attempts[1]; a.Stage != "freeze" || a.State != "interrupted" || !bytes.Contains(a.Termination, []byte("invalid_request")) {
				t.Fatal("expected incomplete selection")
			}
			continue
		}
		if len(status.Attempts) != 3 {
			t.Fatal("incomplete review")
		}
		agentPublication(t, h, project, status, c.report)
		if c.key == "zero" {
			if len(receipts) != 0 {
				t.Fatal("unsupported note published")
			}
			continue
		}
		if len(receipts) != 1 || receipts[0].FindingID == nil || len(receipts[0].Evidence) != 2 || len(receipts[0].ProjectEvidence) != 2 {
			t.Fatal("missing Project fact or evidence pair")
		}
		var primary, selected bool
		for _, e := range receipts[0].Evidence {
			r := e.Ref
			data, _ := download(t, h.client, h.baseURL+"/v1/runs/"+run+"/artifacts/"+r.Namespace+"/"+r.Name+"?revision="+url.QueryEscape(*r.Revision))
			if r.Namespace == "inputs" && r.Name == "source" && string(data) == c.source {
				primary = true
			}
			var snapshot struct {
				Notes []struct{ Name, Content string }
			}
			if json.Unmarshal(data, &snapshot) == nil && len(snapshot.Notes) == 1 && snapshot.Notes[0].Name == "candidate" && snapshot.Notes[0].Content == candidateObservation {
				selected = true
			}
		}
		if !primary || !selected {
			t.Fatal("wrong original or selected note")
		}
	}
	if h.gateway.CompletedStages() != len(scripts) || len(h.gateway.Failures()) != 0 {
		t.Fatal(h.gateway.Failures())
	}
}
