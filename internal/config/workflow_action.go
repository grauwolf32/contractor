package config

import (
	"fmt"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"go.yaml.in/yaml/v4"
)

// Compile a direct agent with exactly the same validation, execution selection,
// and publication rules as an ordinary one-Worker stage. Only its real
// AgentTemplate identity is retained on the gate.
func (l *loader) agentAction(parent *workflowSpecSource, call stageSource, a callAction) (resolved.ResolvedWorkflow, error) {
	empty := resolved.ResolvedWorkflow{}
	sel, err := resolved.ParseSelector(a.Agent)
	if err != nil {
		return empty, err
	}
	if a.Task == nil || a.Task.Source != "decision" || a.Result == nil || a.Instructions == nil || a.Objective == "" || call.Context.Artifacts == nil {
		return empty, fmt.Errorf("agent requires objective, instructions, task and result")
	}
	required := true
	inputs := map[string]artifactSlotSource{}
	ctx := map[string]contextArtifactSource{}
	for name, alias := range a.Inputs {
		src, ok := (*call.Context.Artifacts)[alias]
		if !ok || src.Namespace != "inputs" {
			return empty, fmt.Errorf("missing agent input %q", alias)
		}
		slot, ok := (*parent.Inputs)[src.Name]
		if !ok {
			return empty, fmt.Errorf("unknown agent input %q", alias)
		}
		inputs[name] = slot
		ctx[name] = contextArtifactSource{Required: &required, Namespace: "inputs", Name: name}
	}
	output := artifactSlotSource{Required: &required, MediaTypes: a.Result.MediaTypes}
	result := output
	result.From = &artifactBindingSource{Namespace: "worker", Name: a.Result.Name}
	fail := &transitionActionSource{Fail: &emptyObjectSource{}}
	stage := stageSource{
		Objective: a.Objective, Instructions: a.Instructions, Planner: resolved.PassthroughPlanner,
		Agents: map[string]agentBindingSource{"worker": {Template: a.Agent}}, TokenGrant: a.TokenGrant,
		Context: &stageContextSource{Artifacts: &ctx}, Result: &stageResultSource{Artifacts: &map[string]artifactSlotSource{a.Result.Name: result}},
		WorkflowOutputs: map[string]string{"result": a.Result.Name},
		On:              &stageTransitionsSource{Succeeded: &transitionActionSource{Succeed: &emptyObjectSource{}}, Failed: fail, Interrupted: fail},
	}
	child := &workflowSpecSource{
		MaxSubtasks: parent.MaxSubtasks, StageTimeoutSeconds: parent.StageTimeoutSeconds, TokenBudget: parent.TokenBudget,
		Description: l.templates[a.Agent].Description, Inputs: &inputs, Outputs: &map[string]artifactSlotSource{"result": output},
		Parameters: &map[string]parameterSlotSource{"task": {Required: &required, Description: a.Task.Description, MinLength: a.Task.MinLength, MaxLength: &a.Task.MaxLength}},
		EntryStage: "invoke", Stages: &map[string]stageSource{"invoke": stage},
	}
	if parent.ExecutionConfig != nil && parent.ExecutionConfig.Workers != nil {
		child.ExecutionConfig = &workflowExecutionConfigSource{Workers: parent.ExecutionConfig.Workers}
	}
	return l.resolveWorkflow(sel, child)
}

func bindAction(alias string, a callAction, child resolved.ResolvedWorkflow, inputs resolved.StageContext, g *resolved.ActionGate, target *resolved.ActionTarget) (resolved.StageContext, error) {
	selected := resolved.StageContext{Artifacts: map[string]resolved.ContextArtifact{}}
	for local, key := range a.Inputs {
		src, ok := inputs.Artifacts[key]
		if !ok {
			return selected, fmt.Errorf("unknown input source %q", key)
		}
		selected.Artifacts[local] = src
		if g.Sources == nil {
			g.Sources = map[string]resolved.ContextArtifact{}
		}
		g.Sources[key] = src
	}
	fields := map[string]contracts.ActionParameter{}
	if a.Agent != "" {
		a.Parameters = map[string]callBinding{"task": {Source: "decision"}}
	}
	for name, slot := range child.Parameters {
		if _, ok := a.Parameters[name]; slot.Required && !ok {
			return selected, fmt.Errorf("missing required binding %q", name)
		}
	}
	for name, b := range a.Parameters {
		slot, ok := child.Parameters[name]
		if !ok {
			return selected, fmt.Errorf("unknown parameter %q", name)
		}
		if b.Source == "literal" {
			if b.Value.Kind != yaml.ScalarNode || b.Value.ShortTag() != "!!str" {
				return selected, fmt.Errorf("literal requires a string")
			}
		} else if b.Value.Kind != 0 {
			return selected, fmt.Errorf("only literal accepts value")
		}
		if b.Source == "decision" {
			fields[name] = contracts.ActionParameter(slot)
		}
		if target.Parameters == nil {
			target.Parameters = map[string]resolved.ActionBinding{}
		}
		target.Parameters[name] = resolved.ActionBinding{Slot: slot, Source: b.Source, Name: b.Name, Value: b.Value.Value}
	}
	g.Menu.Actions[alias] = contracts.ActionSpec{Description: child.Description, Fields: fields, MaxArgumentBytes: contracts.MaxActionBytes}
	return selected, nil
}

// Preserve scalar types in authored constraints. YAML decoding into strings
// alone would silently reinterpret numbers and booleans as enum choices.
func (s *parameterSlotSource) UnmarshalYAML(node *yaml.Node) error {
	type plain parameterSlotSource
	if node.Kind != yaml.MappingNode {
		return fmt.Errorf("parameter requires an object")
	}
	if err := node.Load((*plain)(s), yaml.WithKnownFields(), yaml.WithUniqueKeys()); err != nil {
		return err
	}
	for i := 0; i < len(node.Content); i += 2 {
		key, v := node.Content[i].Value, node.Content[i+1]
		switch key {
		case "required":
			if v.ShortTag() != "!!bool" {
				return fmt.Errorf("parameter required must be boolean")
			}
		case "description":
			if v.ShortTag() != "!!str" {
				return fmt.Errorf("parameter description must be a string")
			}
		case "minLength", "maxLength":
			if v.ShortTag() != "!!int" {
				return fmt.Errorf("parameter length must be an integer")
			}
		case "enum":
			if v.Kind != yaml.SequenceNode || len(v.Content) == 0 {
				return fmt.Errorf("parameter enum must be a nonempty string list")
			}
			for _, item := range v.Content {
				if item.ShortTag() != "!!str" {
					return fmt.Errorf("parameter enum requires strings")
				}
			}
		}
	}
	return nil
}
