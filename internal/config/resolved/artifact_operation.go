package resolved

import (
	"fmt"
	"slices"

	artifactpolicy "github.com/grauwolf32/contractor/internal/artifacts/policy"
	"github.com/grauwolf32/contractor/internal/contracts"
)

func validateTransform(stage ResolvedStage, shape contracts.TransformShape) error {
	inputs, outputs := stage.Context.Artifacts, stage.Result.Artifacts
	if stage.Operation.Ref == contracts.DocumentApply || stage.Operation.Ref == contracts.DocumentRebase {
		args := stage.Operation.Arguments
		if len(args) != 4 || inputs["current"].Namespace != "inputs" {
			return fmt.Errorf("document operation requires a Project input and an exact Run selection")
		}
		for _, name := range []string{"source_run", "source_output", "source_revision", "base_input"} {
			b := args[name]
			if b.Source != "parameter" || b.Parse != "" || b.Optional || b.Default != nil && (name != "base_input" || b.Default != "") {
				return fmt.Errorf("document operation requires string parameter %q", name)
			}
		}
	} else if stage.Operation.Ref == contracts.ResearchNext {
		if _, err := contracts.ParseResearchPolicy(stage.Operation.Arguments); err != nil {
			return err
		}
		if inputs["source"].Namespace != "inputs" {
			return fmt.Errorf("research-next requires an exact Workflow source")
		}
	} else if stage.Operation.Ref == contracts.ResearchSelect {
		binding := stage.Operation.Arguments["strategy"]
		name, ok := binding.Value.(string)
		if len(stage.Operation.Arguments) != 1 || binding.Source != "literal" || !ok || !contracts.ValidResearchStrategy(name) {
			return fmt.Errorf("research selection requires one literal strategy")
		}
	} else if len(stage.Operation.Arguments) != 0 {
		return fmt.Errorf("unexpected artifact operation arguments")
	}
	if (stage.Operation.Ref == contracts.ResearchPrepare || stage.Operation.Ref == contracts.ResearchCompare || stage.Operation.Ref == contracts.ResearchRegistry) && inputs["selection"].Namespace != "inputs" {
		return fmt.Errorf("research selection requires a Project input")
	}
	if len(inputs) == 0 || len(inputs) > contracts.MaxSelectedMaterials || len(outputs) != len(shape.Outputs) {
		return fmt.Errorf("invalid artifact operation arguments or slot count")
	}
	if stage.Operation.Ref == contracts.ResearchUpdate {
		turn := len(inputs) == 4 && inputs["decision"].Required && inputs["result"].Required
		seed := len(inputs) == 5 && inputs["tree"].Required && inputs["selection"].Required && inputs["selection"].Namespace == "inputs" && inputs["comparison"].Required
		if inputs["source"].Namespace != "inputs" || !(turn || seed) {
			return fmt.Errorf("research-update needs an exact source and either decision/result or tree/selection/comparison")
		}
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
