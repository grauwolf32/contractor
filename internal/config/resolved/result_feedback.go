package resolved

import (
	"encoding/json"
	"maps"
	"slices"

	"github.com/grauwolf32/contractor/internal/contracts"
)

// ChecksWorkerResults selects the full ordinary Passthrough result boundary.
// Audit completion is additionally excluded by its allocation owner.
func (s ResolvedStage) ChecksWorkerResults() bool {
	if s.Planner.Selector() != PassthroughPlanner || len(s.Agents) != 1 || len(s.WorkflowOutputs) == 0 || s.On.Succeeded.Kind != TransitionSucceed {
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
			if slot.From == nil || slot.From.Namespace != agent.Namespace {
				return false
			}
		}
	}
	return true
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
