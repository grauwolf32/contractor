package resolved

import (
	"slices"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts"
)

func TestResultFeedbackSelectsTerminalFullOrdinaryWorker(t *testing.T) {
	stage := ResolvedStage{Planner: PlannerRef{PlannerID: "passthrough", Version: "1"}, Agents: map[string]ResolvedAgentBinding{"builder": {Namespace: "builder"}},
		On:     StageTransitions{Succeeded: TransitionAction{Kind: TransitionSucceed}, Failed: TransitionAction{Kind: TransitionFail}, Interrupted: TransitionAction{Kind: TransitionFail}},
		Result: StageResultContract{Artifacts: map[string]ArtifactSlot{"report": {MediaTypes: []string{"*/*"}, From: &ArtifactBinding{Namespace: "builder", Name: "report"}}}}, WorkflowOutputs: map[string]string{"result": "report"}}
	if !stage.ChecksWorkerResults() {
		t.Fatal("terminal publication not selected")
	}
	for name, change := range map[string]func(*ResolvedStage){
		"next":            func(s *ResolvedStage) { s.On.Succeeded.Kind = TransitionNext },
		"retry":           func(s *ResolvedStage) { s.On.Failed.Kind = TransitionRetry },
		"summary handoff": func(s *ResolvedStage) { s.On.Summarized = &TransitionAction{Kind: TransitionEscalate} },
		"export":          func(s *ResolvedStage) { s.Context.Workspace = &WorkspaceContext{Export: &WorkspaceExport{}} },
		"subtask":         func(s *ResolvedStage) { s.Planner.PlannerID = "streamline" },
		"tool": func(s *ResolvedStage) {
			s.Agents = map[string]ResolvedAgentBinding{"builder": {Template: contracts.ResolvedAgentTemplate{Runtime: contracts.WorkerRuntimeRef{RuntimeID: "tool", Version: "1"}}}}
		},
		"no publication": func(s *ResolvedStage) { s.WorkflowOutputs = nil },
		"foreign result": func(s *ResolvedStage) {
			s.Result.Artifacts = map[string]ArtifactSlot{"report": {From: &ArtifactBinding{Namespace: "other", Name: "report"}}}
		},
	} {
		t.Run(name, func(t *testing.T) {
			changed := stage
			change(&changed)
			if changed.ChecksWorkerResults() {
				t.Fatal("ineligible stage selected")
			}
		})
	}
	contract := NewWorkerResultRequirements(stage, map[string]ArtifactSlot{"result": {Required: true, MediaTypes: []string{"text/plain"}}})
	slot := contract.Slots()["report"]
	if !slot.Required || !slices.Equal(slot.MediaTypes, []string{"text/plain"}) {
		t.Fatalf("mapped output requirements=%+v", slot)
	}
	slot.MediaTypes[0] = "application/json"
	if contract.Slots()["report"].MediaTypes[0] != "text/plain" || stage.Result.Artifacts["report"].MediaTypes[0] != "*/*" {
		t.Fatal("grant or Stage mutated through slot projection")
	}
}
