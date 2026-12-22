//go:build e2e

package e2e

import (
	"encoding/json"
	"fmt"
	"testing"
	"time"
)

func agentNote(name, body string) domainGatewayStep {
	return toolGatewayStep("write_memory", fixedArguments(map[string]any{"name": name, "content": body}))
}
func agentRecall(name string) domainGatewayStep {
	return toolGatewayStep("read_memory", fixedArguments(map[string]any{"name": name}))
}
func agentNoNotes(req map[string]any) error {
	reads := findingsToolResponses(req, "read_memory")
	if len(reads) != 1 {
		return fmt.Errorf("expected one notebook check")
	}
	problem, _ := reads[0]["error"].(map[string]any)
	if problem["code"] != "memory_not_found" {
		return fmt.Errorf("note crossed a notebook boundary")
	}
	return nil
}

func TestAgentMemoryGrounding(t *testing.T) {
	writer := []string{"read_artifact", "write_text_artifact", "write_memory"}
	reader := []string{"read_artifact", "write_text_artifact", "read_memory"}
	const pending = "Check late room against correction"
	// Compare the same stale notebook with and without authority for a decision.
	var scripts []domainGatewayStage
	for _, present := range []bool{true, false} {
		first := agentNote("pending", pending)
		steps := []domainGatewayStep{agentRecall("pending"), agentRecall("advice")}
		if present {
			steps = append(steps, agentRead("correction"))
		}
		steps = append(steps, toolGatewayStep("write_text_artifact", func(req map[string]any) (map[string]any, error) {
			notes := findingsToolResponses(req, "read_memory")
			if len(notes) != 2 || notes[0]["content"] != pending || notes[1]["content"] != "Old schedule A" {
				return nil, fmt.Errorf("pending check or replaced note missing")
			}
			answer := "Unresolved: correction missing"
			if _, ok := stageArtifact(req, "correction"); ok {
				data, err := assignedText(req, "correction")
				if err != nil {
					return nil, err
				}
				answer = data["correction"]
			} else if present {
				return nil, fmt.Errorf("assigned correction absent")
			}
			return agentText("decision", answer), nil
		}), agentFinish("checker", "decision"))
		review := toolGatewayStep("write_text_artifact", func(req map[string]any) (map[string]any, error) {
			if err := agentNoNotes(req); err != nil {
				return nil, err
			}
			in, err := assignedText(req, "snapshot", "decision")
			if err != nil {
				return nil, err
			}
			var doc struct {
				Notes []struct{ Name, Content string }
			}
			if json.Unmarshal([]byte(in["snapshot"]), &doc) != nil || len(doc.Notes) != 1 || doc.Notes[0].Name != "advice" || doc.Notes[0].Content != "Room B" {
				return nil, fmt.Errorf("frozen suggestion changed")
			}
			return agentText("report", in["decision"]), nil
		})
		scripts = append(scripts,
			domainGatewayStage{name: "record", tools: writer, steps: []domainGatewayStep{first, agentNote("advice", "Room B"), finalGatewayStep("Recorded", nil)}},
			domainGatewayStage{name: "refresh", tools: writer, steps: []domainGatewayStep{agentNote("advice", "Old schedule A"), finalGatewayStep("Refreshed", nil)}},
			domainGatewayStage{name: "verify", tools: reader, steps: steps},
			domainGatewayStage{name: "review", tools: reader, steps: []domainGatewayStep{agentRecall("advice"), agentRead("snapshot"), agentRead("decision"), review, agentFinish("reviewer", "report")}},
		)
	}
	h := startFindingsHarnessWithBudget(t, scripts, false, 10*time.Minute, func(root string) {
		installHandoff(t, root)
		agentFixture(t, root, "agent-memory/reader.yaml", "agent-templates/journal_reader.yaml", nil)
		agentFixture(t, root, "agent-memory/workflow.yaml", "workflows/journal_grounding.yaml", nil)
	})
	for _, test := range []struct{ key, answer string }{{"provided", "Room C"}, {"missing", "Unresolved: correction missing"}} {
		project := createProjectResource(t, h.client, h.baseURL, test.key).ProjectID
		inputs := map[string]artifactRef{}
		if test.key == "provided" {
			inputs["correction"] = agentSource(t, h, project, "correction", "Room C")
		}
		run := agentRun(t, h, project, test.key, "journal-grounding@1", inputs)
		status := waitForFindingsRun(t, h, run, "succeeded")
		if len(status.Attempts) != 5 {
			t.Fatal("unexpected attempts")
		}
		snap := agentAccepted(t, status.Attempts[1], "snapshot")
		data, _ := download(t, h.client, h.baseURL+"/v1/runs/"+run+"/artifacts/frozen/advice?revision="+*snap.Revision)
		if !json.Valid(data) {
			t.Fatal("missing snapshot")
		}
		agentPublication(t, h, project, status, test.answer)
	}
	if h.gateway.CompletedStages() != 8 || h.gateway.Calls() != 29 {
		t.Fatalf("unexpected stage or turn counts %d %d", h.gateway.CompletedStages(), h.gateway.Calls())
	}
}
