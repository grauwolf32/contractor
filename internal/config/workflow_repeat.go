package config

import (
	"fmt"
	"maps"
	"slices"

	artifactpolicy "github.com/grauwolf32/contractor/internal/artifacts/policy"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"go.yaml.in/yaml/v4"
)

// A repeat is a bounded authoring construct. Only ordinary, distinct Stage
// executions survive compilation; Scheduler never interprets a loop counter.
type workflowRepeatSource struct {
	MaxIterations int      `yaml:"maxIterations"`
	Stages        []string `yaml:"stages"`
	State         struct {
		Name    string                `yaml:"name"`
		Initial artifactBindingSource `yaml:"initial"`
		Next    artifactBindingSource `yaml:"next"`
	} `yaml:"state"`
	Until struct {
		Artifact string `yaml:"artifact"`
		Field    string `yaml:"field"`
		Equals   string `yaml:"equals"`
	} `yaml:"until"`
	OnStop      string `yaml:"onStop"`
	OnExhausted string `yaml:"onExhausted"`
}

func repeatName(index int, name string) string { return fmt.Sprintf("r%d_%s", index, name) }

func expandWorkflowRepeat(spec *workflowSpecSource) error {
	if spec.Repeat.Kind == 0 {
		return nil
	}
	var repeat workflowRepeatSource
	if spec.Repeat.Kind != yaml.MappingNode {
		return fmt.Errorf("repeat must be an object")
	}
	if err := spec.Repeat.Load(&repeat, yaml.WithKnownFields(), yaml.WithUniqueKeys()); err != nil {
		return err
	}
	if repeat.MaxIterations < 1 || repeat.MaxIterations > resolved.MaxRepeatIterations || len(repeat.Stages) < 2 || len(repeat.Stages) > resolved.MaxRepeatStages {
		return fmt.Errorf("repeat requires 1..%d iterations and 2..%d ordered Stages", resolved.MaxRepeatIterations, resolved.MaxRepeatStages)
	}
	if spec.Stages == nil {
		return fmt.Errorf("repeat requires stages")
	}
	if spec.AuditTask != nil {
		return fmt.Errorf("repeat cannot change an auditTask Stage identity")
	}
	if err := resolved.ValidateWorkflowName("repeat state name", repeat.State.Name); err != nil {
		return err
	}
	original := *spec.Stages
	for name := range original {
		if err := resolved.ValidateWorkflowName("authored repeat Stage", name); err != nil {
			return err
		}
	}
	body := make(map[string]int, len(repeat.Stages))
	owners := map[string]string{}
	own := func(namespace, stage string) error {
		if err := resolved.ValidateArtifactComponent("repeat namespace", namespace); err != nil {
			return err
		}
		if artifactpolicy.IsPurposeReservedNamespace(namespace) || namespace == "" {
			return fmt.Errorf("repeat output namespace is reserved or empty")
		}
		if prior, ok := owners[namespace]; ok && prior != stage {
			return fmt.Errorf("repeat namespace %q is shared by Stages", namespace)
		}
		owners[namespace] = stage
		return nil
	}
	for index, name := range repeat.Stages {
		stage, exists := original[name]
		if !exists {
			return fmt.Errorf("repeat names unknown Stage %q", name)
		}
		if _, exists := body[name]; exists {
			return fmt.Errorf("repeat has duplicate Stage %q", name)
		}
		body[name] = index
		if len(stage.WorkflowOutputs) != 0 {
			return fmt.Errorf("repeat body publishes outputs only through its exits")
		}
		if stage.On == nil || stage.On.Succeeded == nil {
			return fmt.Errorf("repeat body requires transitions")
		}
		target := repeat.OnExhausted
		if index+1 < len(repeat.Stages) {
			target = repeat.Stages[index+1]
		}
		if stage.On.Succeeded.Next == nil || *stage.On.Succeeded.Next != target {
			return fmt.Errorf("repeat body must follow its ordered stages then onExhausted")
		}
		for _, action := range []*transitionActionSource{stage.On.Failed, stage.On.Interrupted, stage.On.Conflict} {
			if action != nil && !repeatFailureTerminal(action) {
				return fmt.Errorf("repeat failure paths must terminate, including after retries")
			}
		}
		if stage.On.Summarized != nil {
			return fmt.Errorf("repeat body does not support summary escalation")
		}
		for logical, binding := range stage.Agents {
			namespace := logical
			if binding.Namespace != nil {
				namespace = *binding.Namespace
			}
			if err := own(namespace, name); err != nil {
				return err
			}
		}
		if stage.Result != nil && stage.Result.Artifacts != nil {
			for _, slot := range *stage.Result.Artifacts {
				if slot.From != nil {
					if err := own(slot.From.Namespace, name); err != nil {
						return err
					}
				}
			}
		}
	}
	if repeat.OnStop == repeat.OnExhausted {
		return fmt.Errorf("repeat needs distinct stop and exhausted exits")
	}
	for _, name := range []string{repeat.OnStop, repeat.OnExhausted} {
		stage, exists := original[name]
		if _, inside := body[name]; !exists || inside {
			return fmt.Errorf("repeat exit must name a separate Stage")
		}
		if stage.On == nil || stage.On.Succeeded == nil || stage.On.Succeeded.Succeed == nil {
			return fmt.Errorf("repeat exits must succeed terminally")
		}
		for _, action := range []*transitionActionSource{stage.On.Failed, stage.On.Interrupted, stage.On.Conflict} {
			if action != nil && !repeatFailureTerminal(action) {
				return fmt.Errorf("repeat exit failures must terminate")
			}
		}
		if stage.On.Summarized != nil {
			return fmt.Errorf("repeat exits cannot escalate summaries")
		}
		for logical, binding := range stage.Agents {
			namespace := logical
			if binding.Namespace != nil {
				namespace = *binding.Namespace
			}
			if err := own(namespace, name); err != nil {
				return err
			}
		}
		if stage.Result != nil && stage.Result.Artifacts != nil {
			for _, slot := range *stage.Result.Artifacts {
				if slot.From != nil {
					if err := own(slot.From.Namespace, name); err != nil {
						return err
					}
				}
			}
		}
	}
	last := original[repeat.Stages[len(repeat.Stages)-1]]
	if !hasRequiredResult(last, repeat.State.Next) {
		return fmt.Errorf("repeat next state must be a required result of its last Stage")
	}
	for _, binding := range []artifactBindingSource{repeat.State.Initial, repeat.State.Next} {
		if err := resolved.ValidateArtifactComponent("repeat state namespace", binding.Namespace); err != nil {
			return err
		}
		if err := resolved.ValidateArtifactComponent("repeat state name", binding.Name); err != nil {
			return err
		}
	}
	if _, inside := owners[repeat.State.Initial.Namespace]; inside {
		return fmt.Errorf("repeat initial state cannot come from its body")
	}
	// Verify the initial state on the single prelude path, before expanding it.
	available := false
	if spec.Inputs != nil && repeat.State.Initial.Namespace == "inputs" {
		slot, ok := (*spec.Inputs)[repeat.State.Initial.Name]
		available = ok && slot.Required != nil && *slot.Required
	}
	cursor, visited := spec.EntryStage, map[string]bool{}
	for cursor != repeat.Stages[0] {
		stage, ok := original[cursor]
		if !ok || visited[cursor] || cursor == repeat.OnStop || cursor == repeat.OnExhausted {
			return fmt.Errorf("repeat requires a linear prelude to its first Stage")
		}
		if _, inside := body[cursor]; inside {
			return fmt.Errorf("repeat can only enter its first Stage")
		}
		visited[cursor] = true
		available = available || hasRequiredResult(stage, repeat.State.Initial)
		if stage.On == nil || stage.On.Succeeded == nil || stage.On.Succeeded.Next == nil {
			return fmt.Errorf("repeat prelude must lead to its first Stage")
		}
		for _, action := range []*transitionActionSource{stage.On.Failed, stage.On.Interrupted, stage.On.Conflict} {
			if action != nil && !repeatFailureTerminal(action) {
				return fmt.Errorf("repeat prelude failures must terminate")
			}
		}
		cursor = *stage.On.Succeeded.Next
	}
	if !available {
		return fmt.Errorf("repeat initial state is not guaranteed by a required input or prelude result")
	}
	if len(original) != len(body)+len(visited)+2 {
		return fmt.Errorf("repeat permits only its linear prelude, body and two terminal exits")
	}
	// Every body reference to a body-owned namespace must come from an earlier
	// Stage in this iteration. Carried state uses an explicit repeat alias.
	for name, index := range body {
		stage := original[name]
		if stage.Context == nil || stage.Context.Artifacts == nil {
			continue
		}
		for _, binding := range *stage.Context.Artifacts {
			if owner, ok := owners[binding.Namespace]; ok {
				prior, inside := body[owner]
				if !inside || prior >= index {
					return fmt.Errorf("repeat Stage %q reads a future or its own result", name)
				}
				if binding.Required != nil && *binding.Required && !hasRequiredResult(original[owner], artifactBindingSource{Namespace: binding.Namespace, Name: binding.Name}) {
					return fmt.Errorf("repeat Stage %q reads a missing required result", name)
				}
			}
		}
	}
	for _, exit := range []string{repeat.OnStop, repeat.OnExhausted} {
		stage := original[exit]
		if stage.Context == nil || stage.Context.Artifacts == nil {
			continue
		}
		for _, binding := range *stage.Context.Artifacts {
			if owner, ok := owners[binding.Namespace]; ok {
				index, inside := body[owner]
				if !inside || (exit == repeat.OnStop && index != 0) {
					return fmt.Errorf("repeat exit reads an unavailable result")
				}
				if binding.Required != nil && *binding.Required && !hasRequiredResult(original[owner], artifactBindingSource{Namespace: binding.Namespace, Name: binding.Name}) {
					return fmt.Errorf("repeat exit reads a missing required result")
				}
			}
		}
	}
	for _, stage := range original {
		if stage.Context != nil && stage.Context.Artifacts != nil {
			for _, a := range *stage.Context.Artifacts {
				if a.Repeat.Kind != 0 && (a.Repeat.Kind != yaml.ScalarNode || a.Repeat.Tag != "!!str" || a.Repeat.Value != repeat.State.Name || a.Namespace != "" || a.Name != "" || a.Required == nil || !*a.Required) {
					return fmt.Errorf("repeat context must select the declared state alone and be required")
				}
			}
		}
	}
	expanded := make(map[string]stageSource)
	execution := map[string]stageExecutionConfigSource{}
	if spec.ExecutionConfig != nil {
		execution = maps.Clone(spec.ExecutionConfig.Stages)
		if execution == nil {
			execution = map[string]stageExecutionConfigSource{}
		}
	}
	// Generated names may not shadow any authored Stage or namespace.
	occupied := map[string]bool{}
	for name, stage := range original {
		occupied[name] = true
		for logical, agent := range stage.Agents {
			ns := logical
			if agent.Namespace != nil {
				ns = *agent.Namespace
			}
			occupied[ns] = true
		}
		if stage.Result != nil && stage.Result.Artifacts != nil {
			for _, slot := range *stage.Result.Artifacts {
				if slot.From != nil {
					occupied[slot.From.Namespace] = true
				}
			}
		}
		if stage.Context != nil && stage.Context.Artifacts != nil {
			for _, binding := range *stage.Context.Artifacts {
				occupied[binding.Namespace] = true
			}
		}
	}
	add := func(name string, iteration int, state artifactBindingSource, namespaces map[string]string) error {
		newName := repeatName(iteration, name)
		if occupied[newName] {
			return fmt.Errorf("generated repeat Stage %q collides with authored identity", newName)
		}
		raw, err := yaml.Marshal(original[name])
		if err != nil {
			return err
		}
		var stage stageSource
		if err = yaml.Unmarshal(raw, &stage); err != nil {
			return err
		}
		for logical, binding := range stage.Agents {
			ns := logical
			if binding.Namespace != nil {
				ns = *binding.Namespace
			}
			mapped := namespaces[ns]
			if mapped == "" {
				mapped = repeatName(iteration, ns)
			}
			if occupied[mapped] {
				return fmt.Errorf("generated repeat namespace %q collides", mapped)
			}
			binding.Namespace = &mapped
			stage.Agents[logical] = binding
		}
		if stage.Result != nil && stage.Result.Artifacts != nil {
			for local, slot := range *stage.Result.Artifacts {
				if slot.From != nil {
					mapped := namespaces[slot.From.Namespace]
					if mapped == "" {
						mapped = repeatName(iteration, slot.From.Namespace)
					}
					if occupied[mapped] {
						return fmt.Errorf("generated repeat namespace %q collides", mapped)
					}
					slot.From.Namespace = mapped
					(*stage.Result.Artifacts)[local] = slot
				}
			}
		}
		if stage.Context != nil && stage.Context.Artifacts != nil {
			for local, binding := range *stage.Context.Artifacts {
				if binding.Repeat.Kind != 0 {
					binding.Namespace, binding.Name, binding.Repeat = state.Namespace, state.Name, yaml.Node{}
				} else if mapped := namespaces[binding.Namespace]; mapped != "" {
					binding.Namespace = mapped
				}
				(*stage.Context.Artifacts)[local] = binding
			}
		}
		if index, inside := body[name]; inside {
			target := repeatName(iteration, repeat.OnExhausted)
			if index+1 < len(repeat.Stages) {
				target = repeatName(iteration, repeat.Stages[index+1])
			} else if iteration < repeat.MaxIterations {
				target = repeatName(iteration+1, repeat.Stages[0])
			}
			stage.On.Succeeded.Next = &target
			if index == 0 {
				stage.ResultGate = &resolved.ResultGate{Artifact: repeat.Until.Artifact, Field: repeat.Until.Field, Equals: repeat.Until.Equals, NextStage: repeatName(iteration, repeat.OnStop)}
			}
		}
		expanded[newName] = stage
		if selection, ok := execution[name]; ok {
			execution[newName] = selection
		}
		return nil
	}
	for iteration := 1; iteration <= repeat.MaxIterations; iteration++ {
		namespaces := map[string]string{}
		for ns := range owners {
			namespaces[ns] = repeatName(iteration, ns)
		}
		state := repeat.State.Initial
		if iteration > 1 {
			state = artifactBindingSource{Namespace: repeatName(iteration-1, repeat.State.Next.Namespace), Name: repeat.State.Next.Name}
		}
		for _, name := range repeat.Stages {
			if err := add(name, iteration, state, namespaces); err != nil {
				return err
			}
		}
		if err := add(repeat.OnStop, iteration, state, namespaces); err != nil {
			return err
		}
		if iteration == repeat.MaxIterations {
			state = artifactBindingSource{Namespace: repeatName(iteration, repeat.State.Next.Namespace), Name: repeat.State.Next.Name}
			if err := add(repeat.OnExhausted, iteration, state, namespaces); err != nil {
				return err
			}
		}
	}
	for name := range visited {
		stage := original[name]
		if *stage.On.Succeeded.Next == repeat.Stages[0] {
			target := repeatName(1, repeat.Stages[0])
			stage.On.Succeeded.Next = &target
		}
		expanded[name] = stage
	}
	for _, name := range append(slices.Clone(repeat.Stages), repeat.OnStop, repeat.OnExhausted) {
		delete(execution, name)
	}
	if spec.ExecutionConfig != nil {
		spec.ExecutionConfig.Stages = execution
	}
	if spec.EntryStage == repeat.Stages[0] {
		spec.EntryStage = repeatName(1, spec.EntryStage)
	}
	spec.Stages = &expanded
	return nil
}

func repeatFailureTerminal(action *transitionActionSource) bool {
	if action.Fail != nil {
		return action.Next == nil && action.Retry == nil && action.Escalate == nil && action.Succeed == nil
	}
	return action.Retry != nil && action.Retry.Then != nil && action.Retry.Then.Fail != nil && action.Next == nil && action.Escalate == nil && action.Succeed == nil
}

func hasRequiredResult(stage stageSource, binding artifactBindingSource) bool {
	if stage.Result == nil || stage.Result.Artifacts == nil {
		return false
	}
	for _, slot := range *stage.Result.Artifacts {
		if slot.Required != nil && *slot.Required && slot.From != nil && *slot.From == binding {
			return true
		}
	}
	return false
}
