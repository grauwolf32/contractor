package scheduler

import (
	"fmt"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/controlplane"
	"github.com/grauwolf32/contractor/internal/runstore"
)

func auditBindingRequirements(run runstore.WorkflowRun, workflow executableWorkflow, context runstore.StageContextSnapshot) ([]controlplane.BindingRequirement, error) {
	bindings, err := bindingRequirements(workflow.stage, run.SkillSnapshot, context)
	if err != nil {
		return nil, err
	}
	if g := workflow.stage.ActionGate; g != nil && g.Menu != nil {
		menu := bindings[0].ActionMenu
		for alias, t := range g.Choices {
			spec := menu.Actions[alias]
			spec.MaxArgumentBytes, err = t.ArgumentBudget(run.Parameters)
			if err != nil {
				return nil, err
			}
			menu.Actions[alias] = spec
		}
	}
	completion := run.AuditCompletion
	if completion != nil {
		if err := run.ValidateCompletionAssociation(); err != nil {
			return nil, err
		}
		if completion.Stage == workflow.stageName {
			if len(bindings) != 1 || bindings[0].LogicalAgentName != completion.Agent || workflow.stage.Planner.Selector() != resolved.PassthroughPlanner {
				return nil, fmt.Errorf("Audit completion target changed")
			}
			if err := verifyCompletionPins(workflow.stage, context, completion.Contract); err != nil {
				return nil, err
			}
			bindings[0].CompletionContract = contracts.CloneWorkerCompletionContract(&completion.Contract)
		}
	}
	for _, binding := range bindings {
		if err := resolved.ValidateWorkerCompletionSelection(binding.CompletionContract, binding.Namespace, binding.AgentTemplate, binding.ContextManagement); err != nil {
			return nil, err
		}
	}
	if workflow.stage.ChecksWorkerResults() && len(bindings) == 1 && bindings[0].CompletionContract == nil {
		bindings[0].ResultFeedback = resolved.NewWorkerResultRequirements(workflow.stage, workflow.workflow.Outputs)
	}
	return bindings, nil
}

func verifyCompletionPins(stage resolved.ResolvedStage, context runstore.StageContextSnapshot, contract contracts.WorkerCompletionContract) error {
	owned := false
	for _, result := range stage.Result.Artifacts {
		if result.Required && result.From != nil && result.From.Namespace == contract.ResultArtifact.Namespace && result.From.Name == contract.ResultArtifact.Name {
			owned = true
			break
		}
	}
	if !owned {
		return fmt.Errorf("Audit completion output ownership changed")
	}
	for slot, input := range stage.Context.Artifacts {
		if !input.Required || input.Namespace != contract.Context.Namespace || input.Name != contract.Context.Name {
			continue
		}
		pin := context.Artifacts[slot]
		if pin.Required && pin.Artifact != nil && pin.Artifact.SameExact(contract.Context) {
			return nil
		}
	}
	return fmt.Errorf("Audit completion exact input is absent from Stage context")
}

func auditPinnedContextRef(run runstore.WorkflowRun, ref contracts.ArtifactRef) contracts.ArtifactRef {
	if run.AuditCompletion != nil {
		pinned := run.AuditCompletion.Contract.Context
		if pinned.Namespace == ref.Namespace && pinned.Name == ref.Name {
			return pinned.Clone()
		}
	}
	return ref
}
