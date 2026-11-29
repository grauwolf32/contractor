package scheduler

import (
	"fmt"
	"reflect"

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
	completion := run.AuditCompletion
	if completion != nil {
		if completion.Validate() != nil || (completion.Finding == nil && (run.PublicationMode != runstore.PublicationAuditManaged || run.AuditExecutionID == nil || run.AuditSubmissionKey == nil)) || (completion.Finding != nil && (run.PublicationMode != runstore.PublicationOrdinary || run.ProjectID == nil || run.AuditExecutionID != nil || run.AuditSubmissionKey != nil)) {
			return nil, fmt.Errorf("invalid Run Audit completion authority")
		}
		if completion.Stage == workflow.stageName {
			stage := workflow.stage
			agent, ok := stage.Agents[completion.Agent]
			if !ok || len(stage.Agents) != 1 || stage.Planner.Selector() != resolved.PassthroughPlanner || resolved.ValidateWorkerCompletionSelection(&completion.Contract, agent.Namespace, agent.Template, contracts.EffectiveContextManagement(agent.ContextManagement, agent.Template)) != nil {
				return nil, fmt.Errorf("Audit completion target changed")
			}
			outputFound := false
			for _, result := range stage.Result.Artifacts {
				if result.Required && result.From != nil && result.From.Namespace == completion.Contract.ResultArtifact.Namespace && result.From.Name == completion.Contract.ResultArtifact.Name {
					outputFound = true
				}
			}
			if !outputFound {
				return nil, fmt.Errorf("Audit completion output ownership changed")
			}
			for _, ref := range []contracts.ArtifactRef{completion.Contract.Context} {
				found := false
				for _, pinned := range context.Artifacts {
					if pinned.Required && pinned.Artifact != nil && reflect.DeepEqual(*pinned.Artifact, ref) {
						found = true
					}
				}
				if !found {
					return nil, fmt.Errorf("Audit completion exact input is absent from Stage context")
				}
			}
			for i := range bindings {
				if bindings[i].LogicalAgentName == completion.Agent {
					bindings[i].CompletionContract = contracts.CloneWorkerCompletionContract(&completion.Contract)
				}
			}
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

func auditPinnedContextRef(run runstore.WorkflowRun, ref contracts.ArtifactRef) contracts.ArtifactRef {
	if run.AuditCompletion != nil {
		for _, pinned := range []contracts.ArtifactRef{run.AuditCompletion.Contract.Context} {
			if pinned.Namespace == ref.Namespace && pinned.Name == ref.Name {
				return pinned.Clone()
			}
		}
	}
	return ref
}
