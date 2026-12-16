package resolved

import (
	"encoding/json"
	"fmt"
	"maps"
	"slices"

	"github.com/grauwolf32/contractor/internal/contracts"
)

// The Stage owns the result contract, including a fresh join that receives no
// checkpoint assignment. These workflows have no workspace for write_artifact.
func validateCheckpointOutputs(s ResolvedStage) error {
	if !s.CanAskHuman() && s.Fork == nil {
		return nil
	}
	for _, agent := range s.Agents {
		for _, set := range agent.Template.Toolsets {
			if set.Ref == (contracts.ToolsetRef{ToolsetID: "text-artifacts", Version: "1"}) && slices.Contains(set.Tools, "write_text_artifact") {
				return nil
			}
		}
	}
	for name, slot := range s.Result.Artifacts {
		if slot.Required {
			return fmt.Errorf("required checkpoint result %q needs text-artifacts@1.write_text_artifact", name)
		}
	}
	return nil
}

// ChecksWorkerResults selects terminal publications or explicitly checked call handoffs.
// Audit completion is additionally excluded by its allocation owner.
func (s ResolvedStage) ChecksWorkerResults() bool {
	if s.Planner.Selector() != PassthroughPlanner || len(s.Agents) != 1 {
		return false
	}
	if s.CheckBeforeNext {
		if s.Operation != nil || s.Session != contracts.WorkerSessionIsolated || s.On.Succeeded.Kind != TransitionNext ||
			s.On.Succeeded.NextStage == "" || s.ActionGate != nil || s.ResultGate != nil || s.On.Summarized != nil ||
			len(s.WorkflowOutputs) != 0 || len(s.Result.Artifacts) != 1 {
			return false
		}
	} else if len(s.WorkflowOutputs) == 0 || s.On.Succeeded.Kind != TransitionSucceed {
		return false
	}
	if s.On.Failed.Kind != TransitionFail || s.On.Interrupted.Kind != TransitionFail || (s.On.Summarized != nil && s.On.Summarized.Kind != TransitionFail) {
		return false
	}
	if len(s.Result.Artifacts) == 0 || len(s.Result.Artifacts) > contracts.MaxWorkerResultArtifacts || (s.Context.Workspace != nil && s.Context.Workspace.Export != nil) {
		return false
	}
	for _, agent := range s.Agents {
		if agent.Template.IsToolWorker() {
			return false
		}
		for _, slot := range s.Result.Artifacts {
			if slot.From == nil || slot.From.Namespace != agent.Namespace || (s.CheckBeforeNext && !slot.Required) {
				return false
			}
		}
	}
	return true
}

// A Workflow has at most one authored call. All its choices and repeat
// iterations must cover disjoint private paths up to their copy joins.
func validateCallFeedback(w ResolvedWorkflow) error {
	var pending map[string]bool
	for name, s := range w.Stages {
		if s.CheckBeforeNext {
			if pending == nil {
				pending = make(map[string]bool)
			}
			pending[name] = true
		}
	}
	if len(pending) == 0 {
		return nil
	}
	if w.AuditTask != nil {
		return fmt.Errorf("checked calls cannot be Audit tasks")
	}
	for _, producer := range w.Stages {
		if producer.ActionGate == nil {
			continue
		}
		for _, action := range producer.ActionGate.Choices {
			path, _, err := w.callPath(action)
			if err != nil {
				return err
			}
			for _, cursor := range path {
				// validateResultGate has already checked the isolated Worker,
				// its single required result and its ordinary next transition.
				if !pending[cursor] {
					return fmt.Errorf("missing or repeated checked call Stage %q", cursor)
				}
				delete(pending, cursor)
				stage := w.Stages[cursor]
				next := w.Stages[stage.On.Succeeded.NextStage]
				for _, slot := range stage.Result.Artifacts {
					if !requiresBinding(next, *slot.From) {
						return fmt.Errorf("checked call Stage %q requires an immediate reader", cursor)
					}
				}
			}
		}
	}
	if len(pending) != 0 {
		return fmt.Errorf("checkBeforeNext outside a private call path")
	}
	return nil
}

func requiresBinding(stage ResolvedStage, from ArtifactBinding) bool {
	for _, in := range stage.Context.Artifacts {
		if in.Required && in.Namespace == from.Namespace && in.Name == from.Name {
			return true
		}
	}
	return false
}

// WorkerResultRequirements is an immutable grant projection. Registry reads
// can share it without copying every slot on unrelated allocation operations.
type WorkerResultRequirements struct {
	slots map[string]ArtifactSlot
}

func NewWorkerResultRequirements(stage ResolvedStage, outputs map[string]ArtifactSlot) *WorkerResultRequirements {
	slots := CloneArtifactSlots(stage.Result.Artifacts)
	for _, output := range slices.Sorted(maps.Keys(stage.WorkflowOutputs)) {
		name := stage.WorkflowOutputs[output]
		slot := slots[name]
		destination := outputs[output]
		slot.Required = slot.Required || destination.Required
		if slices.Contains(slot.MediaTypes, "*/*") {
			slot.MediaTypes = slices.Clone(destination.MediaTypes)
		} else if !slices.Contains(destination.MediaTypes, "*/*") {
			slot.MediaTypes = slices.DeleteFunc(slot.MediaTypes, func(media string) bool {
				return !contracts.AcceptsMediaType(destination.MediaTypes, media)
			})
		}
		slots[name] = slot
	}
	return &WorkerResultRequirements{slots: slots}
}

// Slots returns a detached contract for one eligibility check.
func (r *WorkerResultRequirements) Slots() map[string]ArtifactSlot {
	return CloneArtifactSlots(r.slots)
}

// MarshalJSON includes the immutable projection in the allocation fingerprint.
func (r *WorkerResultRequirements) MarshalJSON() ([]byte, error) { return json.Marshal(r.slots) }
