//go:build e2e

package e2e

import (
	"encoding/json"
	"net/http"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts/auditcontract"
)

// Deliberately reuse local aliases across independent submissions. The child
// sorts before its parent, so resolution cannot rely on iteration order.
func TestResearchHierarchyAcrossProductionProcesses(t *testing.T) {
	var stages []domainGatewayStage
	for _, topic := range []string{"amount", "membership"} {
		rules := map[string]auditcontract.ProposedHypothesis{}
		for _, row := range [][3]string{{"family", "root", "rule"}, {"candidate", "family", "alone"}, {"alternative", "family", "with exception"}} {
			rules[row[0]] = auditcontract.ProposedHypothesis{Parent: row[1], Statement: topic + " " + row[2], Scope: map[string]string{"topic": topic}, Grounds: "Test on the next order."}
		}
		stage := domainGatewayStage{name: "rule-" + topic, tools: []string{"read_artifact", "submit_hypothesis_proposals"}}
		for _, slot := range []string{"context", "analysis", "material"} {
			stage.steps = append(stage.steps, toolGatewayStep("read_artifact", stageReadArguments(slot, nil)))
		}
		submit := fixedArguments(map[string]any{"hypotheses_json": string(mustBasicJSON(t, rules)), "work_json": "[]"})
		stage.steps = append(stage.steps, toolGatewayStep("submit_hypothesis_proposals", submit), finalGatewayStep("Saved rule branch", map[string]domainArtifactBinding{"proposals": {namespace: "generator", name: "proposals"}}))
		stages = append(stages, stage)
	}
	h := startFindingsHarness(t, stages)
	project := createProjectResource(t, h.client, h.baseURL)
	material := uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "examples", "orders", "text/plain", []byte("99 ordinary no bonus. 101 member bonus."))
	draft, _ := basicAuditRequest(t, h, http.MethodPost, "/v1/projects/"+project.ProjectID+"/audits", map[string]any{"profile": map[string]string{"name": "research-rule-tree", "version": "1"}, "inputs": map[string]artifactRef{"material": material}}, "rule-tree-draft", 0, http.StatusCreated)
	id := draft["auditId"].(string)
	basicAuditRequest(t, h, http.MethodPost, "/v1/audits/"+id+"/start", nil, "rule-tree-start", uint64(draft["revision"].(float64)), http.StatusOK)
	waitBasicTask(t, h, id, 2, "settled")
	for {
		state := basicAuditGet(t, h, id)["state"]
		if state == "completed" {
			break
		}
		if state != "active" && state != "finalizing" {
			t.Fatalf("unexpected state %v", state)
		}
		basicPoll(t, h)
	}
	data, _ := basicAuditRequest(t, h, http.MethodGet, "/v1/audits/"+id+"/hypotheses?limit=16", nil, "", 0, http.StatusOK)
	var page struct {
		Items []struct {
			Document auditcontract.Hypothesis `json:"document"`
		} `json:"items"`
	}
	if err := json.Unmarshal(mustBasicJSON(t, data), &page); err != nil {
		t.Fatal(err)
	}
	if len(page.Items) != 7 || h.gateway.CompletedStages() != 2 || len(h.gateway.Failures()) != 0 {
		t.Fatalf("got %d hypotheses and %d stages, failures %v", len(page.Items), h.gateway.CompletedStages(), h.gateway.Failures())
	}
	byName := map[string]auditcontract.Hypothesis{}
	var root auditcontract.Hypothesis
	for _, item := range page.Items {
		v := item.Document
		if v.Parent == nil {
			root = v
		}
		byName[v.Statement] = v
	}
	if root.ID == "" || root.Origin.Kind != "checklist" {
		t.Fatal("missing authored root")
	}
	for _, topic := range []string{"amount", "membership"} {
		branch := byName[topic+" rule"]
		if branch.Parent == nil || *branch.Parent != (auditcontract.HypothesisRef{ID: root.ID, Revision: 1}) {
			t.Fatal("branch lost its pinned root", topic)
		}
		for _, suffix := range []string{" alone", " with exception"} {
			child := byName[topic+suffix]
			if child.Parent == nil || *child.Parent != (auditcontract.HypothesisRef{ID: branch.ID, Revision: 1}) || child.Origin.RunID != branch.Origin.RunID {
				t.Fatal("incorrect local parent", child.Statement)
			}
		}
	}
	if byName["amount rule"].Origin.RunID == byName["membership rule"].Origin.RunID {
		t.Fatal("branches share a producer")
	}
}
