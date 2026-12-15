package resolved

import (
	"fmt"
	"slices"

	artifactpolicy "github.com/grauwolf32/contractor/internal/artifacts/policy"
	"github.com/grauwolf32/contractor/internal/contracts"
)

func validateTransform(stage ResolvedStage, shape contracts.TransformShape) error {
	inputs, outputs := stage.Context.Artifacts, stage.Result.Artifacts
	if stage.Operation.Ref == contracts.DocumentCompose {
		if selection, ok := inputs["materials"]; ok && (len(inputs) != 1 || selection.Namespace != "inputs" || !selection.Required) {
			return fmt.Errorf("compose requires either named sections or a single required materials input set")
		}
	}
	manifestCheck := stage.Operation.Ref == contracts.ManifestCheck
	if manifestCheck {
		binding := stage.Operation.Arguments["mode"]
		mode, ok := binding.Value.(string)
		manifest, present := inputs["manifest"]
		if len(stage.Operation.Arguments) != 1 || binding.Source != "literal" || !ok || (mode != "exact" && mode != "subset") {
			return fmt.Errorf("manifest check requires a literal exact or subset mode")
		}
		if !present || len(inputs) < 2 || (mode == "exact" && !manifest.Required) {
			return fmt.Errorf("manifest check requires named files and a manifest binding, mandatory in exact mode")
		}
	} else if stage.Operation.Ref == contracts.DocumentApply || stage.Operation.Ref == contracts.DocumentRebase {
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
	} else if stage.Operation.Ref == contracts.ResearchInput {
		const key = contracts.ResearchInputParameter
		args := stage.Operation.Arguments
		binding := args[key]
		if len(args) != 1 || binding.Source != "parameter" || binding.Parse != "" || binding.Optional || binding.Default != nil {
			return fmt.Errorf("JSON input requires one direct, required parameter binding")
		}
		slot := outputs[key]
		if slot.From == nil || *slot.From != (ArtifactBinding{"handoff", key}) || len(stage.WorkflowOutputs) != 0 ||
			stage.ResultGate != nil || stage.ActionGate != nil || stage.On.Succeeded.Kind != TransitionNext {
			return fmt.Errorf("research-input must pass only handoff/collected to the next Stage")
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
	if len(inputs) > contracts.MaxSelectedMaterials || len(outputs) != len(shape.Outputs) {
		return fmt.Errorf("invalid artifact operation arguments or slot count")
	}
	if stage.Operation.Ref == contracts.ResearchUpdate {
		turn := len(inputs) == 4 && inputs["decision"].Required && inputs["result"].Required
		seed := len(inputs) == 5 && inputs["tree"].Required && inputs["selection"].Required && inputs["selection"].Namespace == "inputs" && inputs["comparison"].Required
		if inputs["source"].Namespace != "inputs" || !(turn || seed) {
			return fmt.Errorf("research-update needs an exact source and either decision/result or tree/selection/comparison")
		}
	}
	required := shape.Inputs != nil && len(shape.Inputs) == 0
	for name, input := range inputs {
		if manifestCheck && name != "manifest" && !input.Required {
			return fmt.Errorf("manifest check requires every selected file")
		}
		_, known := shape.Inputs[name]
		if shape.Inputs != nil && !known || artifactpolicy.IsModelHiddenBinding(input.Namespace, input.Name) {
			return fmt.Errorf("invalid artifact operation input %q", name)
		}
		if stage.Operation.Ref == contracts.MaterialSetMerge && input.Namespace != "inputs" {
			return fmt.Errorf("material operation requires declared Workflow input sets")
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

// Only the entry Stage receives the raw parameter. The remaining Stage contexts
// omit it, so reject explicit references before the Scheduler builds them.
func validateResearchHandoff(w ResolvedWorkflow, name string, stage ResolvedStage) error {
	if stage.Operation != nil && stage.Operation.Ref == contracts.ResearchInput {
		if name != w.EntryStage || name != "handoff" {
			return fmt.Errorf("research-input requires the handoff entry Stage")
		}
		return nil
	}
	entry := w.Stages[w.EntryStage].Operation
	if entry == nil || entry.Ref != contracts.ResearchInput {
		return nil
	}
	private := entry.Arguments[contracts.ResearchInputParameter].Name
	check := func(args map[string]contracts.ToolArgumentBinding) error {
		for _, b := range args {
			if b.Source == "parameter" && b.Name == private {
				return fmt.Errorf("use the handoff/collected artifact instead of its raw parameter")
			}
		}
		return nil
	}
	if stage.Operation != nil {
		return check(stage.Operation.Arguments)
	}
	for _, agent := range stage.Agents {
		if tool := agent.Template.Execution; tool != nil {
			if err := check(tool.Arguments); err != nil {
				return err
			}
		}
	}
	return nil
}
