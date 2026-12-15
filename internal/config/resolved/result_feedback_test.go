package resolved

import (
	"encoding/json"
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

func TestResultFeedbackPrivateHandoff(t *testing.T) {
	stage := ResolvedStage{
		Planner: PlannerRef{PlannerID: "passthrough", Version: "1"}, Session: contracts.WorkerSessionIsolated,
		Agents: map[string]ResolvedAgentBinding{"author": {Namespace: "call_c1_author"}},
		On:     StageTransitions{Succeeded: TransitionAction{Kind: TransitionNext, NextStage: "translate"}, Failed: TransitionAction{Kind: TransitionFail}, Interrupted: TransitionAction{Kind: TransitionFail}},
		Result: StageResultContract{Artifacts: map[string]ArtifactSlot{"draft": {Required: true, MediaTypes: []string{"text/plain"}, From: &ArtifactBinding{Namespace: "call_c1_author", Name: "draft"}}}},
	}
	if stage.ChecksWorkerResults() {
		t.Fatal("checked without caller opt-in")
	}
	stage.CheckBeforeNext = true
	if !stage.ChecksWorkerResults() {
		t.Fatal("skipped checked handoff")
	}
	for name, mutate := range map[string]func(*ResolvedStage){
		"optional": func(s *ResolvedStage) {
			a := s.Result.Artifacts["draft"]
			a.Required = false
			s.Result.Artifacts["draft"] = a
		},
		"foreign":     func(s *ResolvedStage) { s.Result.Artifacts["draft"].From.Namespace = "outside" },
		"two":         func(s *ResolvedStage) { s.Result.Artifacts["other"] = s.Result.Artifacts["draft"] },
		"publication": func(s *ResolvedStage) { s.WorkflowOutputs = map[string]string{"result": "draft"} },
		"summary":     func(s *ResolvedStage) { s.On.Summarized = &TransitionAction{Kind: TransitionFail} },
		"retry":       func(s *ResolvedStage) { s.On.Failed.Kind = TransitionRetry },
		"export":      func(s *ResolvedStage) { s.Context.Workspace = &WorkspaceContext{Export: &WorkspaceExport{}} },
		"shared":      func(s *ResolvedStage) { s.Session = contracts.WorkerSessionShared },
		"terminal":    func(s *ResolvedStage) { s.On.Succeeded = TransitionAction{Kind: TransitionSucceed} },
		"tool": func(s *ResolvedStage) {
			s.Agents = map[string]ResolvedAgentBinding{"author": {Namespace: "call_c1_author", Template: contracts.ResolvedAgentTemplate{Runtime: contracts.WorkerRuntimeRef{RuntimeID: "tool", Version: "1"}}}}
		},
	} {
		t.Run(name, func(t *testing.T) {
			other := stage
			other.Result.Artifacts = CloneArtifactSlots(stage.Result.Artifacts)
			mutate(&other)
			if other.ChecksWorkerResults() {
				t.Fatal("accepted ineligible Stage")
			}
			raw, err := json.Marshal(other)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := DecodeResolvedStageSnapshot(raw); err == nil {
				t.Fatal("accepted ineligible snapshot")
			}
		})
	}
}
