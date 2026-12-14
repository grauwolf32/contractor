package configloadtest

import (
	"fmt"
	"reflect"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
)

// CheckPublicationBranches checks the paired authoring convention after
// resolution. A Workflow with other branch names or purposes is outside this
// convention. It imposes no new production loader restriction.
func CheckPublicationBranches(w resolved.ResolvedWorkflow) error {
	full, partial := w.Stages["publish"], w.Stages["publish-partial"]
	if full.Operation == nil || full.Operation.Ref != contracts.PublishFindingsOperation ||
		!reflect.DeepEqual(full.Operation, partial.Operation) ||
		!reflect.DeepEqual(full.Context, partial.Context) ||
		!reflect.DeepEqual(full.Result, partial.Result) {
		return fmt.Errorf("publication operation, context or result differs")
	}
	if full.Objective == partial.Objective || full.On.Succeeded.Kind != resolved.TransitionSucceed ||
		partial.On.Succeeded.Kind != resolved.TransitionFail {
		return fmt.Errorf("publication paths must keep distinct objectives and outcomes")
	}
	for _, stage := range []resolved.ResolvedStage{full, partial} {
		if stage.On.Failed.Kind != resolved.TransitionFail || stage.On.Interrupted.Kind != resolved.TransitionFail {
			return fmt.Errorf("publication failure or interruption must end the Run")
		}
	}
	return nil
}
