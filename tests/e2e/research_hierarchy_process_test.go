//go:build e2e

package e2e

import (
	"encoding/json"
	"fmt"
	"net/http"
	"reflect"
	"strings"
	"testing"

	"github.com/jackc/pgx/v5/pgxpool"

	"github.com/grauwolf32/contractor/internal/contracts/auditcontract"
)

// Deliberately reuse local aliases across independent submissions. The child
// sorts before its parent, so resolution cannot rely on iteration order.
func TestResearchHierarchyAcrossProductionProcesses(t *testing.T) {
	var stages []domainGatewayStage
	for _, topic := range []string{"format", "language"} {
		rules := map[string]auditcontract.ProposedHypothesis{}
		for _, row := range [][3]string{{"family", "root", "rule"}, {"candidate", "family", "alone"}, {"alternative", "family", "with exception"}} {
			rules[row[0]] = auditcontract.ProposedHypothesis{Parent: row[1], Statement: topic + " " + row[2], Scope: map[string]string{"topic": topic}, Grounds: "Compare a fresh document."}
		}
		stage := domainGatewayStage{name: "rule-" + topic, tools: []string{"read_artifact", "submit_hypothesis_proposals"}}
		for _, slot := range []string{"context", "analysis", "vocabulary", "material"} {
			stage.steps = append(stage.steps, toolGatewayStep("read_artifact", stageReadArguments(slot, nil)))
		}
		// The first author omits the family parent. Require a correction
		// while the model still owns the draft, before any valid submission.
		if topic == "format" {
			family := rules["family"]
			family.Parent = ""
			rules["family"] = family
			bad := fixedArguments(map[string]any{"hypotheses_json": string(mustBasicJSON(t, rules)), "work_json": "[]"})
			stage.steps = append(stage.steps, toolGatewayStep("submit_hypothesis_proposals", bad))
			family.Parent = "root"
			rules["family"] = family
		}
		submit := fixedArguments(map[string]any{"hypotheses_json": string(mustBasicJSON(t, rules)), "work_json": "[]"})
		if topic == "format" {
			corrected := submit
			submit = func(req map[string]any) (map[string]any, error) {
				responses := findingsToolResponses(req, "submit_hypothesis_proposals")
				if len(responses) != 1 || !strings.Contains(fmt.Sprint(responses[0]), "parent") {
					return nil, fmt.Errorf("missing parent correction")
				}
				return corrected(req)
			}
		}
		stage.steps = append(stage.steps, toolGatewayStep("submit_hypothesis_proposals", submit), finalGatewayStep("Saved rule branch", map[string]domainArtifactBinding{"proposals": {namespace: "generator", name: "proposals"}}))
		stages = append(stages, stage)
	}
	interpreter := domainGatewayStage{name: "interpret", tools: []string{"next_hypothesis", "record_expectations", "leave_open"}}
	interpreter.steps = append(interpreter.steps, toolGatewayStep("next_hypothesis", fixedArguments(map[string]any{})), toolGatewayStep("leave_open", fixedArguments(map[string]any{"key": "H1", "reason": "Structural root"})))
	for i := 2; i <= 7; i++ {
		interpreter.steps = append(interpreter.steps, toolGatewayStep("record_expectations", func(req map[string]any) (map[string]any, error) {
			prev := "record_expectations"
			if i == 2 {
				prev = "leave_open"
			}
			cards := findingsToolResponses(req, prev)
			if len(cards) == 0 {
				return nil, fmt.Errorf("card not delivered")
			}
			card := cards[len(cards)-1]
			statement, _ := card["statement"].(string)
			topic, _, _ := strings.Cut(statement, " ")
			if card["key"] != fmt.Sprintf("H%d", i) || card["goal"] != "Determine how a document is routed." || (topic != "format" && topic != "language") {
				return nil, fmt.Errorf("wrong card %d", i)
			}
			value := map[string]string{"format": "print", "language": "fr"}[topic]
			// Scripted interpretations deliberately give parent and refinements
			// the same predictions on the visible menu. Copies cannot buy votes.
			cases := []any{}
			for _, pair := range [][2]string{{"eq", "review"}, {"ne", "publish"}} {
				cases = append(cases, map[string]any{"when": []any{map[string]any{"field": topic, "op": pair[0], "value": value}}, "expect": pair[1]})
			}
			return map[string]any{"key": card["key"], "cases": cases}, nil
		}))
	}
	// The interpreter returns progress to the model. The Run, rather than
	// the model response, carries the exact rules binding to the next Stage.
	done := finalGatewayStep("Saved consequences", nil)
	done.validate = func(req map[string]any) error {
		receipts := findingsToolResponses(req, "record_expectations")
		if len(receipts) != 6 || receipts[5]["done"] != true || fmt.Sprint(receipts[5]["translated"]) != "6" || fmt.Sprint(receipts[5]["open"]) != "1" {
			return fmt.Errorf("incomplete interpretation")
		}
		return nil
	}
	interpreter.steps = append(interpreter.steps, done)
	h := startFindingsHarness(t, append(stages, interpreter))
	project := createProjectResource(t, h.client, h.baseURL)
	material := uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "examples", "documents", "text/plain", []byte("French print went to review. English digital was published."))
	upload := func(name string, raw []byte) artifactRef {
		return uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "examples", name, "application/json", raw)
	}
	vocab := upload("vocabulary", []byte(`{"schema":"contractor.research.vocabulary.v1","goal":"Determine how a document is routed.","types":{"format":"string","language":"string"},"outcomes":{"review":"review","publish":"publish","hold":"hold"}}`))
	draft, _ := basicAuditRequest(t, h, http.MethodPost, "/v1/projects/"+project.ProjectID+"/audits", map[string]any{"profile": map[string]string{"name": "research-cycle", "version": "2"}, "inputs": map[string]artifactRef{"material": material, "vocabulary": vocab}}, "rule-tree-draft", 0, http.StatusCreated)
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
	for _, topic := range []string{"format", "language"} {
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
	if byName["format rule"].Origin.RunID == byName["language rule"].Origin.RunID {
		t.Fatal("branches share a producer")
	}

	for _, name := range []string{"format rule", "language rule"} {
		status := waitForFindingsRun(t, h, byName[name].Origin.RunID, "succeeded")
		if status.Outputs["proposals"].Revision == nil || len(status.OutputPublications) != 0 {
			t.Fatalf("branch %q expected private proposals, got outputs %v and publications %v", name, status.Outputs, status.OutputPublications)
		}
	}

	pool, err := pgxpool.New(h.ctx, h.databaseURL)
	if err != nil {
		t.Fatal(err)
	}
	defer pool.Close()
	run := func(workflow, slot string, inputs map[string]artifactRef) (artifactRef, []byte) {
		t.Helper()
		body := mustBasicJSON(t, map[string]any{"workflow": workflow + "@2", "parameters": map[string]string{}, "artifacts": inputs})
		rid := postProjectRun(t, h.client, h.baseURL, project.ProjectID, workflow, body, false)
		status := waitForFindingsRun(t, h, rid, "succeeded")
		assertRunProjectAndPublications(t, status, project.ProjectID, map[string]string{slot: "published"})
		publication := status.OutputPublications[0]
		if !reflect.DeepEqual(publication.Source, status.Outputs[slot]) {
			t.Fatalf("publication source %+v does not match Run output %+v", publication.Source, status.Outputs[slot])
		}
		assertProjectPublishedOutputLineage(t, h.ctx, pool, project.ProjectID, rid, status)
		raw, media := download(t, h.client, h.baseURL+"/v1/runs/"+rid+"/outputs/"+slot)
		if media != "application/json" {
			t.Fatal(media)
		}
		assertProjectArtifactBytes(t, h.client, h.baseURL, project.ProjectID, *publication.Target, raw, media)
		return *publication.Target, raw
	}
	snapshot := upload("snapshot", mustBasicJSON(t, map[string]any{"schema": "contractor.research.registry-selection.v1", "auditId": id, "auditRevision": basicAuditGet(t, h, id)["revision"], "fields": map[string]string{"language": "Document language", "format": "Document format"}}))
	menu := upload("menu", []byte(`{"schema":"contractor.research.questions.v1","checks":[
 {"id":"same","question":"Digital English?","channel":"fact","group":"editor","outcomes":["review","publish","hold"],"values":{"language":"en","format":"digital"}},
 {"id":"split","question":"Digital French?","channel":"fact","group":"editor","outcomes":["review","publish","hold"],"values":{"language":"fr","format":"digital"}}]}`))
	treeRef, table := run("research-predict", "tree", map[string]artifactRef{"selection": snapshot, "vocabulary": vocab, "menu": menu})
	selection := upload("selection", mustBasicJSON(t, map[string]any{"schema": "contractor.research.selection.v1", "treeDigest": "sha256:" + researchHash(table), "facts": []any{}}))
	_, comparison := run("research-compare", "comparison", map[string]artifactRef{"tree": treeRef, "selection": selection})
	// Only the fixture's explicit uploads live under examples. Count all other
	// Project bindings so a hidden intermediate document cannot escape detection.
	var outputs int
	if err := pool.QueryRow(h.ctx, `
SELECT count(*) FROM artifact_bindings
WHERE scope_kind = 'project' AND scope_id = $1 AND namespace <> 'examples'`, project.ProjectID).Scan(&outputs); err != nil || outputs != 2 {
		t.Fatalf("Project bindings outside examples = %d, want only tree and comparison (err=%v)", outputs, err)
	}
	var result struct {
		Kind, Choice        string
		Pairs, Observations int
		Classes             []struct{ Members []string }
		Open                []string
	}
	if err := json.Unmarshal(comparison, &result); err != nil || result.Kind != "discriminate" || result.Choice != "split" || result.Pairs != 1 || result.Observations != 0 || len(result.Open) != 1 || len(result.Classes) != 2 || len(result.Classes[0].Members) != 3 || len(result.Classes[1].Members) != 3 || h.gateway.CompletedStages() != 3 || len(h.gateway.Failures()) != 0 {
		t.Fatal(string(comparison), err, h.gateway.Failures())
	}
}
