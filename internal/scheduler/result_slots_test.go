package scheduler

import (
	"errors"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/planner"
	"github.com/grauwolf32/contractor/internal/stageresult"
)

func TestCandidateSlotRulesAtBothBoundaries(t *testing.T) {
	ref := exactRef("builder", "copied", "result-r1")
	reserved := exactRef("builder", "memory.private", "r1")
	missing := exactRef("builder", "copied", "absent")
	for _, tc := range []struct {
		name                                 string
		slots                                map[string]contracts.ArtifactRef
		failed                               bool
		plannerSlot, schedulerSlot, feedback string
	}{
		{"unknown precedes missing", map[string]contracts.ArtifactRef{"xyz": ref, "abc": ref}, false, "abc", "abc", ""},
		{"required on success", map[string]contracts.ArtifactRef{}, false, "copied", "copied", "missing_required"},
		{"optional on failure", map[string]contracts.ArtifactRef{}, true, "", "", ""},
		{"reserved", map[string]contracts.ArtifactRef{"copied": reserved}, false, "copied", "copied", ""},
		{"media", map[string]contracts.ArtifactRef{"copied": ref, "other": ref}, false, "other", "other", "wrong_media"},
		{"missing revision", map[string]contracts.ArtifactRef{"copied": missing}, false, "copied", "copied", ""},
		{"independent lookup order", map[string]contracts.ArtifactRef{"copied": missing, "other": reserved}, false, "copied", "other", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			h := newSchedulerHarness(t)
			stage := h.workflow.Stages[h.workflow.EntryStage]
			stage.Result.Artifacts = map[string]resolved.ArtifactSlot{"copied": {Required: true, MediaTypes: []string{"text/plain"}}, "other": {MediaTypes: []string{"application/json"}}}
			stage.WorkflowOutputs = nil
			candidate := h.planners.result.Clone()
			if tc.failed {
				candidate = failedStageResult("failed", false)
			}
			candidate.Artifacts = tc.slots
			failure := planner.ValidateCandidate(t.Context(), h.store.run.RunID, stage.Result.Artifacts, candidate, resolverInspector{h.artifacts})
			err := h.scheduler.validateCandidate(t.Context(), h.store.run.RunID, executableWorkflow{stage: stage}, candidate)
			if tc.plannerSlot == "" {
				if failure != nil || err != nil {
					t.Fatalf("unexpected rejection: %v / %v", failure, err)
				}
				return
			}
			if failure == nil || failure.Retryable || failure.Code != "result_contract_violation" || !strings.Contains(failure.Message, tc.plannerSlot) {
				t.Fatalf("Planner: %+v", failure)
			}
			if (failure.Feedback == nil) != (tc.feedback == "") || failure.Feedback != nil && (failure.Feedback.Kind != tc.feedback || failure.Feedback.Slot == nil || *failure.Feedback.Slot != tc.plannerSlot) {
				t.Fatalf("feedback: %+v", failure.Feedback)
			}
			var transient *candidateVerificationError
			if err == nil || errors.As(err, &transient) || !strings.Contains(err.Error(), tc.schedulerSlot) {
				t.Fatalf("Scheduler: %v", err)
			}
		})
	}
}

func TestStageResultExactEncodedLimitAndIndependentRead(t *testing.T) {
	h := newSchedulerHarness(t)
	stage := h.workflow.Stages[h.workflow.EntryStage]
	workflow := executableWorkflow{stage: stage, workflow: h.workflow}
	candidate := h.planners.result.Clone()
	size, err := contracts.ResultJSONSize(candidate)
	if err != nil {
		t.Fatal(err)
	}
	remaining := stageresult.MaxStageResultBytes - size
	candidate.Summary += strings.Repeat("\x01", remaining/6) + strings.Repeat("x", remaining%6)
	check := func() (*planner.Error, error) {
		return planner.ValidateCandidate(t.Context(), h.store.run.RunID, stage.Result.Artifacts, candidate, resolverInspector{h.artifacts}), h.scheduler.validateCandidate(t.Context(), h.store.run.RunID, workflow, candidate)
	}
	if p, s := check(); p != nil || s != nil {
		t.Fatalf("exact fit: %v / %v", p, s)
	}
	candidate.Summary += "x"
	if p, s := check(); p == nil || s == nil {
		t.Fatal("oversized candidate accepted")
	}
	candidate.Summary = "copied"
	if p := planner.ValidateCandidate(t.Context(), h.store.run.RunID, stage.Result.Artifacts, candidate, resolverInspector{h.artifacts}); p != nil {
		t.Fatal(p)
	}
	delete(h.artifacts.values, "run-1/builder/copied/result-r1")
	if err := h.scheduler.validateCandidate(t.Context(), h.store.run.RunID, workflow, candidate); err == nil {
		t.Fatal("prior Planner read bypassed Scheduler revalidation")
	}
}
