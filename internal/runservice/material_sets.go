package runservice

import (
	"context"
	"fmt"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
)

func workflowHasMaterialSets(workflow resolved.ResolvedWorkflow) bool {
	for _, slot := range workflow.Inputs {
		if slot.MaterialSet {
			return true
		}
	}
	return false
}

// Only this adapter interprets Workflow input declarations and system exclusions.
func checkWorkflowInputs(ctx context.Context, s *artifacts.Service, workflow resolved.ResolvedWorkflow, inputs map[string]contracts.ArtifactRef, authority artifacts.MaterialAuthority, source func(string) (artifacts.Scope, error), excluded map[string]bool, expected map[string]contracts.ExactArtifact, budget *contracts.MaterialBudget, selections map[string][]contracts.ArtifactRef) (*artifacts.CheckedInputs, error) {
	selected := make([]artifacts.MaterialInput, 0, len(inputs))
	for _, slot := range sortedInputSlots(inputs) {
		scope, err := source(slot)
		if err != nil {
			return nil, err
		}
		contract := workflow.Inputs[slot]
		input := artifacts.MaterialInput{Name: slot, Source: scope, Ref: inputs[slot], MediaTypes: contract.MediaTypes, Set: contract.MaterialSet, Required: contract.Required, Research: !excluded[slot]}
		if exact, found := expected[slot]; found {
			input.Expected = &exact
		}
		selected = append(selected, input)
	}
	for _, name := range sortedInputSlots(selections) {
		scope, err := source(name)
		if err != nil {
			return nil, err
		}
		slot := workflow.Inputs[name]
		selected = append(selected, artifacts.MaterialInput{Name: name, Source: scope, Selected: selections[name], MediaTypes: slot.MediaTypes, Set: slot.MaterialSet, Required: slot.Required, Research: true})
	}
	checked, err := s.CheckInputMaterials(ctx, authority, selected, budget)
	if err != nil {
		return nil, err
	}
	if err := workflow.ValidateWorkspaceSetCounts(checked.SetMemberCounts()); err != nil {
		return nil, fmt.Errorf("%w: %v", ErrInvalid, err)
	}
	return checked, nil
}
