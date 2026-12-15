package evalservice

import "github.com/grauwolf32/contractor/internal/config/resolved"

type workflowPins struct {
	instructions map[string]any
	tools        map[string]any
	models       map[string]any
	execution    map[string]any
}

func bindingPinValues(s BindingSnapshot, workflows map[string]resolved.ResolvedWorkflow) map[string]any {
	pins := workflowPins{
		instructions: map[string]any{},
		tools:        map[string]any{},
		models:       map[string]any{},
		execution:    map[string]any{},
	}
	for role, workflow := range workflows {
		if workflow.TokenBudget != nil {
			pins.execution[role+"/$tokenBudget"] = workflow.TokenBudget
		}
		for name, stage := range workflow.Stages {
			pins.addStage(role+"/"+name, stage)
		}
	}
	out := map[string]any{
		"instructions":   pins.instructions,
		"tools":          pins.tools,
		"models":         pins.models,
		"sampling":       pins.models,
		"skills":         s.Skills,
		"runtime-config": s.Runtime,
		"execution":      pins.execution,
		"standards":      s.Standards,
	}
	if s.Audit != nil {
		out["audit-execution"] = s.Audit.Program
		out["audit-interaction"] = s.Audit.Program.Policy
	}
	return out
}

func (p workflowPins) addStage(key string, stage resolved.ResolvedStage) {
	p.instructions[key] = map[string]any{
		"instructions": stage.Instructions,
		"objective":    stage.Objective,
	}
	p.models[key] = map[string]any{"executionConfig": stage.ExecutionConfig, "modelDefaults": stage.ModelDefaults}
	p.execution[key] = stage.On
	if stage.CheckBeforeNext {
		p.execution[key+"/$checkBeforeNext"] = true
	}
	if stage.ActionGate != nil {
		p.execution[key+"/$actionGate"] = stage.ActionGate
	}
	if stage.ResultGate != nil {
		p.execution[key+"/$resultGate"] = stage.ResultGate
	}
	if stage.TokenGrant != nil {
		p.execution[key+"/$tokenGrant"] = stage.TokenGrant
	}
	for agent, binding := range stage.Agents {
		agentKey := key + "/" + agent
		p.instructions[agentKey] = binding.Template.Instructions
		p.tools[agentKey] = map[string]any{
			"tools":     binding.Template.Toolsets,
			"execution": binding.Template.Execution,
			"sandbox":   binding.Template.SandboxProfile,
			"runtime":   binding.Template.Runtime,
		}
		p.models[agentKey] = map[string]any{
			"summarizer":        binding.Template.Summarizer,
			"contextManagement": binding.ContextManagement,
		}
	}
}
