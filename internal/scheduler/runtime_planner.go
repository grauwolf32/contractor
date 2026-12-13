package scheduler

import (
	"fmt"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/controlplane"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
)

// plannerRequirement projects only the executor. The pinned Worker bindings
// and their selections never acquire synthetic entries.
func plannerRequirement(stage resolved.ResolvedStage) (controlplane.BindingRequirement, error) {
	if stage.ExecutionConfig.Planner == nil {
		return controlplane.BindingRequirement{}, fmt.Errorf("modeled Planner has no execution selection")
	}
	name := "planner_executor"
	for n := 1; ; n++ {
		free := true
		for logicalName, binding := range stage.Agents {
			if logicalName == name || binding.Namespace == name {
				free = false
				break
			}
		}
		if free {
			break
		}
		name = fmt.Sprintf("planner_executor_%d", n)
	}
	instruction := "Execute the Server-authorized Planner invocation through its execution host."
	template := contracts.ResolvedAgentTemplate{
		Ref:            contracts.AgentTemplateRef{TemplateID: "planner-executor", Version: "1"},
		Description:    "Allocation-owned Planner model executor",
		Runtime:        contracts.WorkerRuntimeRef{RuntimeID: "planner", Version: "1"},
		Instructions:   contracts.ResolvedInstructions{Ref: "builtin/planner-executor", Text: instruction, Digest: contentdigest.Bytes([]byte(instruction))},
		Toolsets:       []contracts.ToolsetSelection{},
		SandboxProfile: contracts.SandboxProfileRef{SandboxProfileID: "local-workdir", Version: "1"},
	}
	digest, err := template.ContentDigest()
	if err != nil {
		panic("built-in Planner template cannot be digested")
	}
	template.Ref.Digest = digest
	selection := *stage.ExecutionConfig.Planner
	// The compactor runs inside the Planner and owns no Worker policy.
	selection.CompactorModelPolicy = nil
	return controlplane.BindingRequirement{
		LogicalAgentName: name, Namespace: name, WorkerSessionMode: contracts.WorkerSessionIsolated,
		AgentTemplate: template, ResolvedSkills: []contracts.ResolvedSkill{},
		ContextManagement: contracts.EffectiveContextManagement(contracts.WorkerContextManagement{}, template),
		ExecutionConfig:   allocationExecutionConfig(selection), RuntimeSelection: &selection,
	}, nil
}
