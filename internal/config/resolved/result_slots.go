package resolved

import (
	"maps"
	"slices"

	artifactpolicy "github.com/grauwolf32/contractor/internal/artifacts/policy"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/stageresult"
)

// ResultSlot pairs a candidate reference with its declaration. It carries no
// prior verification: each consumer must read the exact revision in its Run.
type ResultSlot struct {
	Name       string
	Ref        contracts.ArtifactRef
	MediaTypes []string
}

// Keep these checks separate. Planner verifies each slot in order, while
// Scheduler rejects all reserved bindings before its batch read.
func (s ResultSlot) Reserved() bool {
	return artifactpolicy.IsReservedMemoryBinding(s.Ref.Namespace, s.Ref.Name)
}

func (s ResultSlot) Accepts(media string) bool {
	return contracts.AcceptsMediaType(s.MediaTypes, media)
}

type ResultSlotViolation struct {
	Name            string
	MissingRequired bool
}

// OrderedSlots follows structural validation. An unknown supplied name takes
// precedence over a missing required one. Failed results may omit outputs.
func (c StageResultContract) OrderedSlots(result stageresult.StageContentResult) ([]ResultSlot, *ResultSlotViolation) {
	slots := make([]ResultSlot, 0, len(result.Artifacts))
	for _, name := range slices.Sorted(maps.Keys(result.Artifacts)) {
		declaration, ok := c.Artifacts[name]
		if !ok {
			return nil, &ResultSlotViolation{Name: name}
		}
		slots = append(slots, ResultSlot{Name: name, Ref: result.Artifacts[name], MediaTypes: declaration.MediaTypes})
	}
	if result.Outcome == stageresult.StageSucceeded {
		for _, name := range slices.Sorted(maps.Keys(c.Artifacts)) {
			if _, present := result.Artifacts[name]; !present && c.Artifacts[name].Required {
				return nil, &ResultSlotViolation{Name: name, MissingRequired: true}
			}
		}
	}
	return slots, nil
}
