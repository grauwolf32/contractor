package scheduler

import (
	"encoding/json"
	"testing"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/grauwolf32/contractor/internal/stageresult"
)

func TestSharedQuestionHandoffUsesAcceptedRevisions(t *testing.T) {
	for _, producerID := range []string{"text-artifacts", "inquiry-design"} {
		t.Run(producerID, func(t *testing.T) { checkSharedQuestionHandoffUsesAcceptedRevisions(t, producerID) })
	}
}
func checkSharedQuestionHandoffUsesAcceptedRevisions(t *testing.T, producerID string) {
	ctx := t.Context()
	h := newRepeatHarness(t, `{}`)
	s := h.scheduler(t, h.transactions, h.registry)
	run, err := h.store.GetRun(ctx, "operation-run")
	if err != nil {
		t.Fatal(err)
	}
	scope, err := h.artifacts.Run(run.RunID)
	if err != nil {
		t.Fatal(err)
	}

	// Replace both heads before recovery. The gate and reader must agree
	// on the initial menu and the state used to construct it.
	replace := func(namespace, name string, data []byte) contracts.ArtifactRef {
		t.Helper()
		key := contracts.ArtifactRef{Namespace: namespace, Name: name}
		first, err := scope.Write(ctx, key, artifacts.Payload{MediaType: "application/json", Data: data}, nil)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := scope.Write(ctx, key, artifacts.Payload{MediaType: "application/json", Data: []byte(`{"kind":"stop"}`)}, first.Ref.Revision); err != nil {
			t.Fatal(err)
		}
		return first.Ref
	}
	state := replace("assess", "state", []byte(`{}`))
	raw := contractstest.ReadFile(t, "api", "testdata", "inquiry-menu.json")
	var obj map[string]any
	if err := json.Unmarshal(raw, &obj); err != nil {
		t.Fatal(err)
	}
	obj["state"] = state
	raw, err = json.Marshal(obj)
	if err != nil {
		t.Fatal(err)
	}
	menu := replace("ask", "decision", raw)

	ask := resolved.ResolvedStage{
		Planner: resolved.PlannerRef{PlannerID: "passthrough", Version: "1"},
		Agents: map[string]resolved.ResolvedAgentBinding{"worker": {Namespace: "ask", Template: contracts.ResolvedAgentTemplate{
			Toolsets: []contracts.ToolsetSelection{{
				Ref:   contracts.ToolsetRef{ToolsetID: producerID, Version: "1"},
				Tools: []string{"propose_questions", "request_review"},
			}},
		}}},
		ResultGate: &resolved.ResultGate{Artifact: "decision", Field: "kind", Equals: "stop", NextStage: "exit"},
	}
	ask.On.Succeeded = resolved.TransitionAction{Kind: resolved.TransitionNext, NextStage: "select"}
	prev := runstore.StageExecution{StageName: "ask", CandidateResult: &stageresult.StageContentResult{
		Outcome: stageresult.StageSucceeded, Artifacts: map[string]contracts.ArtifactRef{"decision": menu},
	}}
	prev.StageContext.Artifacts = map[string]runstore.PinnedContextArtifact{"state": {Required: true, Artifact: &state}}
	selection, err := s.resultGateTarget(ctx, run, prev, ask, *prev.CandidateResult)
	if err != nil || selection.Next != "select" {
		t.Fatalf("selection=%v err=%v", selection, err)
	}

	w := h.workflow
	w.Stages["ask"] = ask
	reader := resolved.ResolvedStage{Context: resolved.StageContext{Artifacts: map[string]resolved.ContextArtifact{
		"menu":  {Namespace: menu.Namespace, Name: menu.Name, Required: true},
		"state": {Namespace: state.Namespace, Name: state.Name, Required: true},
	}}}
	next := executableWorkflow{workflow: w, stage: reader, stageName: selection.Next}
	config := stageExecutionConfiguration{previous: &prev, selection: selection}
	creation, err := s.buildStageCreation(ctx, run, next, 1, nil, config)
	if err != nil {
		t.Fatal(err)
	}
	for alias, want := range map[string]contracts.ArtifactRef{"menu": menu, "state": state} {
		if got := creation.Params.StageContext.Artifacts[alias].Artifact; got == nil || !want.SameExact(*got) {
			t.Fatalf("%s=%v want %v", alias, got, want)
		}
	}
}
