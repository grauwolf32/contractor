package config

import (
	"fmt"
	"maps"
	"slices"

	artifactpolicy "github.com/grauwolf32/contractor/internal/artifacts/policy"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/helpers/clone"
	"go.yaml.in/yaml/v4"
)

type repeatBinding struct {
	Name    string                `yaml:"name"`
	Initial artifactBindingSource `yaml:"initial"`
	Next    artifactBindingSource `yaml:"next"`
}

// A repeat is a bounded authoring construct. Only ordinary, distinct Stage
// executions survive compilation; Scheduler never interprets a loop counter.
type workflowRepeatSource struct {
	MaxIterations int            `yaml:"maxIterations"`
	Stages        []string       `yaml:"stages"`
	State         repeatBinding  `yaml:"state"`
	Companion     *repeatBinding `yaml:"companion,omitempty"`
	Until         struct {
		Artifact string    `yaml:"artifact"`
		Field    string    `yaml:"field"`
		Equals   yaml.Node `yaml:"equals"`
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
	if repeat.Until.Equals.Kind != yaml.ScalarNode || repeat.Until.Equals.ShortTag() != "!!str" {
		return fmt.Errorf("repeat until.equals must be a string")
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
		if err := validateRepeatOutcomes(stage.On); err != nil {
			return err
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
		if err := validateRepeatOutcomes(stage.On); err != nil {
			return err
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
	bindings := []artifactBindingSource{repeat.State.Initial, repeat.State.Next}
	if c := repeat.Companion; c != nil {
		if err := resolved.ValidateWorkflowName("repeat companion name", c.Name); err != nil {
			return err
		}
		if c.Name == repeat.State.Name || c.Initial == repeat.State.Initial || c.Next == repeat.State.Next {
			return fmt.Errorf("repeat companion must be distinct from state")
		}
		if _, inside := owners[c.Initial.Namespace]; inside || !hasRequiredResult(original[repeat.Stages[0]], c.Next) {
			return fmt.Errorf("repeat companion requires an external initial binding and a required first Stage result")
		}
		bindings = append(bindings, c.Initial, c.Next)
	}
	for _, binding := range bindings {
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
	// Only required inputs and results already produced on the linear path
	// can supply a required binding. The state alias is checked separately.
	guaranteed := make(map[artifactBindingSource]bool)
	if spec.Inputs != nil {
		for name, slot := range *spec.Inputs {
			if slot.Required != nil && *slot.Required {
				guaranteed[artifactBindingSource{Namespace: "inputs", Name: name}] = true
			}
		}
	}
	checkContext := func(name string, completed int) error {
		ctx := original[name].Context
		if ctx == nil || ctx.Artifacts == nil {
			return nil
		}
		for alias, a := range *ctx.Artifacts {
			if a.Repeat.Kind != 0 {
				if a.Repeat.Kind != yaml.ScalarNode || a.Repeat.Tag != "!!str" || (a.Repeat.Value != repeat.State.Name && (repeat.Companion == nil || a.Repeat.Value != repeat.Companion.Name)) || a.Namespace != "" || a.Name != "" || a.Required == nil || !*a.Required {
					return fmt.Errorf("repeat context must select the declared state alone and be required")
				}
				continue
			}
			ref := artifactBindingSource{Namespace: a.Namespace, Name: a.Name}
			available := guaranteed[ref]
			if owner, ok := owners[a.Namespace]; ok {
				if index, inside := body[owner]; !inside || index >= completed {
					return fmt.Errorf("repeat Stage %q reads an unavailable result for %q", name, alias)
				}
				available = hasRequiredResult(original[owner], ref)
			}
			if a.Required != nil && *a.Required && !available {
				return fmt.Errorf("repeat Stage %q requires unavailable artifact %q for %q", name, a.Namespace+"/"+a.Name, alias)
			}
		}
		return nil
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
		if err := checkContext(cursor, 0); err != nil {
			return err
		}
		if stage.Result != nil && stage.Result.Artifacts != nil {
			for _, slot := range *stage.Result.Artifacts {
				if slot.Required != nil && *slot.Required && slot.From != nil {
					guaranteed[*slot.From] = true
				}
			}
		}
		if stage.On == nil || stage.On.Succeeded == nil || stage.On.Succeeded.Next == nil {
			return fmt.Errorf("repeat prelude must lead to its first Stage")
		}
		if err := validateRepeatOutcomes(stage.On); err != nil {
			return err
		}
		cursor = *stage.On.Succeeded.Next
	}
	if c := repeat.Companion; c != nil && !guaranteed[c.Initial] {
		return fmt.Errorf("repeat companion initial binding is not guaranteed")
	}
	if !guaranteed[repeat.State.Initial] {
		return fmt.Errorf("repeat initial state is not guaranteed by a required input or prelude result")
	}
	if len(original) != len(body)+len(visited)+2 {
		return fmt.Errorf("repeat permits only its linear prelude, body and two terminal exits")
	}
	for index, name := range repeat.Stages {
		if err := checkContext(name, index); err != nil {
			return err
		}
	}
	if err := checkContext(repeat.OnStop, 1); err != nil {
		return err
	}
	if err := checkContext(repeat.OnExhausted, len(repeat.Stages)); err != nil {
		return err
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
			// A literal Memory namespace must not alias an iteration's generated default.
			if agent.MemoryNamespace.Kind == yaml.ScalarNode {
				occupied[agent.MemoryNamespace.Value] = true
			}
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
		// Copy only the paths rewritten here. All other source fields remain
		// read-only, including absent maps that a YAML round trip would fill.
		stage := original[name]
		stage.Agents = maps.Clone(stage.Agents)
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
			stage.Result = clone.Pointer(stage.Result)
			slots := maps.Clone(*stage.Result.Artifacts)
			stage.Result.Artifacts = &slots
			for local, slot := range slots {
				if slot.From != nil {
					mapped := namespaces[slot.From.Namespace]
					if mapped == "" {
						mapped = repeatName(iteration, slot.From.Namespace)
					}
					if occupied[mapped] {
						return fmt.Errorf("generated repeat namespace %q collides", mapped)
					}
					slot.From = clone.Pointer(slot.From)
					slot.From.Namespace = mapped
					slots[local] = slot
				}
			}
		}
		if stage.Context != nil && stage.Context.Artifacts != nil {
			stage.Context = clone.Pointer(stage.Context)
			bindings := maps.Clone(*stage.Context.Artifacts)
			stage.Context.Artifacts = &bindings
			for local, binding := range bindings {
				if binding.Repeat.Kind != 0 {
					ref := state
					if c := repeat.Companion; c != nil && binding.Repeat.Value == c.Name {
						// Both state bindings advance together on exhaustion. The stop
						// branch sees the pair that entered the current iteration.
						previous := iteration - 1
						if name == repeat.OnExhausted {
							previous = iteration
						}
						ref = c.Initial
						if previous > 0 {
							ref = artifactBindingSource{Namespace: repeatName(previous, c.Next.Namespace), Name: c.Next.Name}
						}
					}
					binding.Namespace, binding.Name, binding.Repeat = ref.Namespace, ref.Name, yaml.Node{}
				} else if mapped := namespaces[binding.Namespace]; mapped != "" {
					binding.Namespace = mapped
				}
				bindings[local] = binding
			}
		}
		if index, inside := body[name]; inside {
			target := repeatName(iteration, repeat.OnExhausted)
			if index+1 < len(repeat.Stages) {
				target = repeatName(iteration, repeat.Stages[index+1])
			} else if iteration < repeat.MaxIterations {
				target = repeatName(iteration+1, repeat.Stages[0])
			}
			stage.On = clone.Pointer(stage.On)
			stage.On.Succeeded = clone.Pointer(stage.On.Succeeded)
			stage.On.Succeeded.Next = &target
			if index == 0 {
				stage.ResultGate = &resolved.ResultGate{Artifact: repeat.Until.Artifact, Field: repeat.Until.Field, Equals: repeat.Until.Equals.Value, NextStage: repeatName(iteration, repeat.OnStop)}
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
			stage.On = clone.Pointer(stage.On)
			stage.On.Succeeded = clone.Pointer(stage.On.Succeeded)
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

// Only the success edge differs between the prelude, body and exits.
func validateRepeatOutcomes(on *stageTransitionsSource) error {
	if on.Summarized != nil {
		return fmt.Errorf("repeat does not support summary escalation")
	}
	for _, action := range []*transitionActionSource{on.Failed, on.Interrupted, on.Conflict} {
		if action != nil && !repeatFailureTerminal(action) {
			return fmt.Errorf("repeat failure paths must terminate, including after retries")
		}
	}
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
