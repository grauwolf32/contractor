package resolved

import (
	"fmt"
	"slices"

	artifactpolicy "github.com/grauwolf32/contractor/internal/artifacts/policy"
	"github.com/grauwolf32/contractor/internal/contracts"
)

func validateTransform(stage ResolvedStage, shape contracts.TransformShape) error {
	inputs, outputs := stage.Context.Artifacts, stage.Result.Artifacts
	if len(stage.Operation.Arguments) != 0 || len(inputs) == 0 || len(inputs) > contracts.MaxSelectedMaterials || len(outputs) != len(shape.Outputs) {
		return fmt.Errorf("invalid artifact operation arguments or slot count")
	}
	required := false
	for name, input := range inputs {
		_, known := shape.Inputs[name]
		if shape.Inputs != nil && !known || artifactpolicy.IsModelHiddenBinding(input.Namespace, input.Name) {
			return fmt.Errorf("invalid artifact operation input %q", name)
		}
		if stage.Operation.Ref == contracts.MaterialSetMerge && input.Namespace != "inputs" {
			return fmt.Errorf("material merge requires declared Workflow input sets")
		}
		required = required || input.Required
	}
	if !required {
		return fmt.Errorf("artifact operation requires at least one mandatory input")
	}
	for name, mandatory := range shape.Inputs {
		if mandatory && !inputs[name].Required {
			return fmt.Errorf("artifact operation requires %q", name)
		}
	}
	seen := map[string]bool{}
	for name, allowed := range shape.Outputs {
		slot := outputs[name]
		if !slot.Required || slot.From == nil || len(slot.MediaTypes) == 0 || len(slot.MediaTypes) > len(allowed) || artifactpolicy.IsModelHiddenBinding(slot.From.Namespace, slot.From.Name) {
			return fmt.Errorf("artifact operation requires ordinary result %q", name)
		}
		for i, media := range slot.MediaTypes {
			if !slices.Contains(allowed, media) || slices.Contains(slot.MediaTypes[:i], media) {
				return fmt.Errorf("invalid artifact operation media for result %q", name)
			}
		}
		key := slot.From.Namespace + "/" + slot.From.Name
		if seen[key] {
			return fmt.Errorf("duplicate operation destination")
		}
		seen[key] = true
	}
	return nil
}
