//go:build e2e

package e2e

import (
	"encoding/json"
	"fmt"
	"reflect"
	"strings"
	"testing"
	"time"
)

// Each scripted reader derives its answer from its own exact tool replies.
// The first deliberately drops the amendment, even when it is decisive.
func independentReadings(amended bool) []domainGatewayStage {
	var scripts []domainGatewayStage
	originals := map[string]any{}
	for i, stage := range []string{"assess", "verify", "decide"} {
		slot := []string{"assessment", "verification", "report"}[i]
		names := []string{"source"}
		if amended {
			names = append(names, "amendment")
		}
		if stage == "decide" {
			names = append(names, "assessment", "verification")
		}
		var steps []domainGatewayStep
		for _, n := range names {
			steps = append(steps, agentRead(n))
		}
		steps[0].validate = func(req map[string]any) error {
			raw, _ := json.Marshal(req["messages"])
			if !strings.Contains(string(raw), "Which room is confirmed?") || strings.Contains(string(raw), "tentative-only=") {
				return fmt.Errorf("wrong question or shared session")
			}
			for _, key := range []string{"assessment", "verification"} {
				if _, ok := stageArtifact(req, key); ok != (stage == "decide") {
					return fmt.Errorf("unexpected assignment of %s to %s", key, stage)
				}
			}
			for _, key := range []string{"source", "amendment"} {
				ref, ok := stageArtifact(req, key)
				if ok != (key == "source" || amended) {
					return fmt.Errorf("unexpected original %s", key)
				}
				if i == 0 {
					originals[key] = ref
				} else if !reflect.DeepEqual(originals[key], ref) {
					return fmt.Errorf("changed original %s", key)
				}
			}
			return nil
		}
		write := toolGatewayStep("write_text_artifact", func(req map[string]any) (map[string]any, error) {
			data, err := assignedText(req, names...)
			if err != nil {
				return nil, err
			}
			guess, ok := strings.CutPrefix(data["source"], "Tentative room ")
			if !ok {
				return nil, fmt.Errorf("missing proposal")
			}
			first := "tentative-only=" + guess
			if stage == "assess" {
				return agentText(slot, first), nil
			}
			decision := "unresolved"
			for _, line := range strings.Split(data["amendment"], "\n") {
				if room, ok := strings.CutPrefix(line, "Confirmed room "); ok {
					decision = room
				}
			}
			if stage == "verify" {
				return agentText(slot, "checked="+decision), nil
			}
			if data["assessment"] != first || data["verification"] != "checked="+decision {
				return nil, fmt.Errorf("reviews disagree with their respective inputs")
			}
			return agentText(slot, decision), nil
		})
		steps = append(steps, write, agentFinish(stage, slot))
		scripts = append(scripts, domainGatewayStage{name: stage, tools: []string{"read_artifact", "write_text_artifact"}, steps: steps})
	}
	return scripts
}

func TestAgentIndependentReview(t *testing.T) {
	cases := []struct{ key, change, want string }{
		{"late", "Draft room A\nConfirmed room B", "B"},
		{"swapped", "Draft room A\nConfirmed room C", "C"},
		{"missing", "", "unresolved"},
	}
	var scripts []domainGatewayStage
	for _, c := range cases {
		scripts = append(scripts, independentReadings(c.change != "")...)
	}
	h := startFindingsHarnessWithBudget(t, scripts, false, 8*time.Minute, nil)
	for _, c := range cases {
		project := createProjectResource(t, h.client, h.baseURL, "review-"+c.key).ProjectID
		inputs := map[string]artifactRef{"source": agentSource(t, h, project, "proposal", "Tentative room A")}
		if c.change != "" {
			inputs["amendment"] = agentSource(t, h, project, "update", c.change)
		}
		body, err := json.Marshal(map[string]any{"workflow": "independent-document-review@1", "parameters": map[string]string{"question": "Which room is confirmed?"}, "artifacts": inputs})
		if err != nil {
			t.Fatal(err)
		}
		run := postProjectRun(t, h.client, h.baseURL, project, c.key, body, false)
		status := waitForFindingsRun(t, h, run, "succeeded")
		if len(status.Attempts) != 3 || len(status.Outputs) != 1 {
			t.Fatalf("%s: wrong stage or output count", c.key)
		}
		for _, a := range status.Attempts {
			agentAccepted(t, a, map[string]string{"assess": "assessment", "verify": "verification", "decide": "report"}[a.Stage])
		}
		data, _ := download(t, h.client, h.baseURL+"/v1/runs/"+run+"/outputs/report")
		if string(data) != c.want {
			t.Fatalf("%s: got %q want %q", c.key, data, c.want)
		}
	}
	if h.gateway.CompletedStages() != len(scripts) || len(h.gateway.Failures()) != 0 {
		t.Fatal(h.gateway.Failures())
	}
}
