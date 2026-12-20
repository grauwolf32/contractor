package config

import (
	"encoding/json"
	"fmt"
	"maps"
	"reflect"
	"slices"
	"strings"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
	"go.yaml.in/yaml/v4"
)

type callBinding struct {
	Source string    `yaml:"source"`
	Name   string    `yaml:"name,omitempty"`
	Value  yaml.Node `yaml:"value,omitempty"`
}

type callTask struct {
	Source      string `yaml:"source"`
	Description string `yaml:"description"`
	MinLength   int    `yaml:"minLength,omitempty"`
	MaxLength   int    `yaml:"maxLength"`
}

type callResult struct {
	Name       string   `yaml:"name"`
	MediaTypes []string `yaml:"mediaTypes"`
}

type callAction struct {
	Agent        string                 `yaml:"agent,omitempty"`
	Inputs       map[string]string      `yaml:"inputs,omitempty"`
	Parameters   map[string]callBinding `yaml:"parameters,omitempty"`
	Objective    string                 `yaml:"objective,omitempty"`
	Instructions *instructionsRefSource `yaml:"instructions,omitempty"`
	Task         *callTask              `yaml:"task,omitempty"`
	Result       *callResult            `yaml:"result,omitempty"`
	TokenGrant   yaml.Node              `yaml:"tokenGrant,omitempty"`
	Kind         string                 `yaml:"kind"`
	Workflow     string                 `yaml:"workflow"`
}

type callSource struct {
	Arguments *struct {
		Field string `yaml:"field"`
	} `yaml:"arguments,omitempty"`
	VisibleParameters  []string  `yaml:"visibleParameters,omitempty"`
	CheckWorkerResults yaml.Node `yaml:"checkWorkerResults,omitempty"`
	Selector           struct {
		Artifact string `yaml:"artifact"`
		Field    string `yaml:"field"`
	} `yaml:"selector"`
}

func validateCallDeclaration(spec *workflowSpecSource) error {
	if spec.Stages == nil {
		return nil
	}
	var names []string
	for name, s := range *spec.Stages {
		if s.Call.Kind == 0 {
			continue
		}
		if s.Call.Kind != yaml.MappingNode || s.SandboxEnvironment.Kind != 0 || s.Planner != "" || s.Operation != nil ||
			s.Objective != "" || s.Instructions != nil || s.PlannerContextManagement.Kind != 0 ||
			s.ScanPlan != nil || s.ScanPreparation != nil || s.Session.Kind != 0 || s.Agents != nil ||
			s.Context == nil || s.Context.Workspace != nil || len(s.Context.Documents) > 0 ||
			s.On == nil || s.On.Succeeded == nil || s.On.Succeeded.Next == nil ||
			s.On.Summarized != nil || len(s.WorkflowOutputs) != 0 {
			return fmt.Errorf("call %q requires only artifact context, a copied result and an ordinary continuation", name)
		}
		if spec.ExecutionConfig != nil {
			if _, ok := spec.ExecutionConfig.Stages[name]; ok {
				return fmt.Errorf("call cannot override callee model selections")
			}
		}
		names = append(names, name)
	}
	if len(names) == 0 && spec.Actions.Kind == 0 {
		return nil
	}
	if len(names) != 1 || spec.Actions.Kind != yaml.MappingNode || spec.AuditTask != nil || spec.EntryStage == names[0] {
		return fmt.Errorf("actions require exactly one non-entry call outside Audit roles")
	}
	if spec.Repeat.Kind != 0 {
		var repeat workflowRepeatSource
		if err := spec.Repeat.Load(&repeat, yaml.WithKnownFields(), yaml.WithUniqueKeys()); err != nil {
			return err
		}
		if slices.Index(repeat.Stages, names[0]) < 1 {
			return fmt.Errorf("call must follow its producer inside repeat")
		}
	}
	return nil
}

func (l *loader) expandWorkflowCalls(spec *workflowSpecSource, parent *resolved.ResolvedWorkflow) error {
	if spec.Actions.Kind == 0 {
		return nil
	}
	var actions map[string]callAction
	if err := spec.Actions.Load(&actions, yaml.WithKnownFields(), yaml.WithUniqueKeys()); err != nil {
		return err
	}
	if len(actions) < 1 || len(actions) > resolved.MaxActionChoices {
		return fmt.Errorf("actions requires 1..%d choices", resolved.MaxActionChoices)
	}
	// Count every branch, including its final copy, before cloning any Stage.
	var calls []string
	for name, s := range *spec.Stages {
		if s.Call.Kind != 0 {
			calls = append(calls, name)
		}
	}
	expanded := len(parent.Stages) - len(calls)
	aliases := slices.Sorted(maps.Keys(actions))
	digests := map[string]string{}
	children := map[string]resolved.ResolvedWorkflow{}
	slices.Sort(calls)
	first := (*spec.Stages)[calls[0]]
	var mode callSource
	if err := first.Call.Load(&mode, yaml.WithKnownFields(), yaml.WithUniqueKeys()); err != nil {
		return err
	}
	typed := mode.Arguments != nil
	if typed != (mode.VisibleParameters != nil) || typed && mode.Arguments.Field != "arguments" {
		return fmt.Errorf("call requires arguments.field=arguments and visibleParameters")
	}
	encodedStages := 0
	for _, alias := range aliases {
		action := actions[alias]
		ref := action.Workflow
		if (ref == "") == (action.Agent == "") || typed != (action.Inputs != nil) {
			return fmt.Errorf("expected exactly one target and consistent action input bindings")
		}
		child, ok := l.workflows[ref]
		if action.Agent != "" {
			if !typed || action.Kind != "" || action.Parameters != nil {
				return fmt.Errorf("agent requires explicit task and inputs")
			}
			var err error
			child, err = l.agentAction(spec, first, action)
			if err != nil {
				return err
			}
			ref = action.Agent
			ok = true
		} else if action.Task != nil || action.Instructions != nil || action.Objective != "" || action.TokenGrant.Kind != 0 || action.Result != nil || typed != (action.Parameters != nil) {
			return fmt.Errorf("invalid Workflow action fields")
		}
		children[alias] = child
		if err := resolved.ValidateWorkflowName("action alias", alias); err != nil {
			return err
		}
		if _, err := resolved.ParseSelector(ref); err != nil {
			return err
		}
		if !ok || (action.Workflow != "" && child.Ref.Name == parent.Ref.Name && child.Ref.Version == parent.Ref.Version) {
			return fmt.Errorf("missing or recursive call %q", ref)
		}
		if child.TokenBudget != nil && (parent.TokenBudget == nil || *child.TokenBudget != *parent.TokenBudget) {
			return fmt.Errorf("callee token limits must match the parent Run")
		}
		if child.AuditTask != nil || len(child.Stages) == 0 || len(child.Stages) > resolved.MaxCallStages ||
			len(child.Outputs) != 1 || !child.Outputs["result"].Required ||
			(!typed && !reflect.DeepEqual(child.Parameters, parent.Parameters)) || child.MaxSubtasks != parent.MaxSubtasks ||
			child.StageTimeoutSeconds != parent.StageTimeoutSeconds {
			return fmt.Errorf("callee %q requires one result, compatible parameters and limits, and 1..8 ordinary stages", ref)
		}
		expanded += len(calls) * (len(child.Stages) + 1)
		if expanded > resolved.MaxRepeatIterations*(resolved.MaxRepeatStages+1)+1 {
			return fmt.Errorf("expanded call graph exceeds the Workflow stage bound")
		}
		// Reject obviously oversized model/template closures before cloning
		// them once per turn. The final encoding also checks joins and names.
		for _, stage := range child.Stages {
			encoded, err := json.Marshal(stage)
			if err != nil {
				return err
			}
			encodedStages += len(calls) * len(encoded)
			if encodedStages > resolved.MaxWorkflowSnapshotBytes {
				return resolved.ErrWorkflowSnapshotTooLarge
			}
		}
		digest, err := contentdigest.JSON(child)
		if err != nil {
			return err
		}
		if action.Agent != "" {
			digest = l.templates[action.Agent].Ref.Digest
		}
		digests[alias] = digest
	}
	for _, name := range calls {
		s := (*spec.Stages)[name]
		var call callSource
		if err := s.Call.Load(&call, yaml.WithKnownFields(), yaml.WithUniqueKeys()); err != nil {
			return err
		}
		check := call.CheckWorkerResults
		if check.Kind != 0 && (check.Kind != yaml.ScalarNode || check.ShortTag() != "!!bool" || check.Value != "true") {
			return fmt.Errorf("call.checkWorkerResults must be true when present")
		}
		inputs, err := resolveStageContext(s.Context)
		if err != nil {
			return err
		}
		join := parent.Stages[name]
		if !callTerminalFailures(join) {
			return fmt.Errorf("join failures must terminate")
		}
		var producer string
		for candidate, stage := range parent.Stages {
			for _, edge := range stage.On.Actions() {
				a := edge.Action
				if a.Retry != nil {
					a = a.Retry.Then
				}
				if a.NextStage != name {
					continue
				}
				if producer != "" || edge.Outcome != "succeeded" || stage.On.Summarized != nil {
					return fmt.Errorf("call %q needs a single ordinary success predecessor", name)
				}
				producer = candidate
			}
		}
		if producer == "" {
			return fmt.Errorf("missing call producer")
		}
		prev := parent.Stages[producer]
		prev.ActionGate = &resolved.ActionGate{Artifact: call.Selector.Artifact, Field: call.Selector.Field, Choices: map[string]resolved.ActionTarget{}}
		prev.On.Succeeded = resolved.TransitionAction{Kind: resolved.TransitionFail}
		if typed {
			g := prev.ActionGate
			g.VisibleParameters = slices.Clone(call.VisibleParameters)
			if len(g.VisibleParameters) == 0 {
				g.VisibleParameters = nil
			}
			g.Menu = &contracts.ActionMenu{Actions: make(map[string]contracts.ActionSpec), AllowStop: prev.ResultGate != nil}
		}
		for index, alias := range aliases {
			action := actions[alias]
			child := children[alias].Clone()
			selected := inputs
			target := resolved.ActionTarget{Workflow: action.Workflow, Agent: action.Agent, Digest: digests[alias], Kind: action.Kind}
			if typed {
				selected, err = bindAction(alias, action, child, inputs, prev.ActionGate, &target)
				if err != nil {
					return fmt.Errorf("action %q: %w", alias, err)
				}
			}
			prefix := fmt.Sprintf("%s_c%d_", name, index+1)
			if err := inlineCall(parent, child, selected, join, prefix, prev, check.Kind != 0); err != nil {
				return fmt.Errorf("call %q action %q: %w", name, alias, err)
			}
			target.NextStage = prefix + child.EntryStage
			if target.Kind != "" {
				for _, stage := range child.Stages {
					n, err := stage.TokenAmount()
					if err != nil || n > contracts.MaxExactInteger-target.Tokens {
						return fmt.Errorf("invalid action grant")
					}
					target.Tokens += n
				}
			}
			prev.ActionGate.Choices[alias] = target
		}
		parent.Stages[producer] = prev
		delete(parent.Stages, name)
	}
	return nil
}

func callTerminalFailures(s resolved.ResolvedStage) bool {
	for _, e := range s.On.Actions() {
		if e.Outcome == "succeeded" {
			continue
		}
		a := e.Action
		if a.Retry != nil {
			a = a.Retry.Then
		}
		if a.Kind != resolved.TransitionFail {
			return false
		}
	}
	return true
}

func inlineCall(parent *resolved.ResolvedWorkflow, child resolved.ResolvedWorkflow, ctx resolved.StageContext, join resolved.ResolvedStage, prefix string, producer resolved.ResolvedStage, checkResults bool) error {
	if len(ctx.Artifacts) != len(child.Inputs) {
		return fmt.Errorf("input map must be complete")
	}
	out := join.Result.Artifacts["copied"]
	if out.From == nil || !slices.Equal(child.Outputs["result"].MediaTypes, out.MediaTypes) {
		return fmt.Errorf("incompatible joined result")
	}
	for alias, want := range child.Inputs {
		b, ok := ctx.Artifacts[alias]
		slot := parent.Inputs[b.Name]
		if b.Namespace != "inputs" {
			slot = resolved.ArtifactSlot{}
			// The repeat compiler resolves a carried input before expanding
			// calls. Only the exact state already read by select-action can
			// cross the previous turn's private namespace.
			state := producer.Context.Artifacts["state"]
			if producer.Operation != nil && producer.Operation.Ref == contracts.SelectAction &&
				alias == "state" && b == state && b.Required {
				slot = resolved.ArtifactSlot{Required: true, MediaTypes: []string{"application/json"}}
			}
			for _, v := range producer.Result.Artifacts {
				if v.From != nil && v.From.Name == b.Name && v.From.Namespace == b.Namespace {
					slot = v
				}
			}
		}
		if !ok || !b.Required || !slot.Required || !want.Required || want.MaterialSet || slot.MaterialSet || slot.SourceScope != want.SourceScope || !slices.Equal(want.MediaTypes, slot.MediaTypes) {
			return fmt.Errorf("input %q must be an exact required Workflow input or producer result", alias)
		}
	}
	// A caller cannot bind a generated private name, even on an inactive path.
	for name, stage := range parent.Stages {
		if strings.HasPrefix(name, prefix) {
			return fmt.Errorf("call Stage collision")
		}
		for _, b := range stage.Context.Artifacts {
			if strings.HasPrefix(b.Namespace, prefix) {
				return fmt.Errorf("private call binding")
			}
		}
		for _, a := range stage.Agents {
			if strings.HasPrefix(a.Namespace, prefix) || (a.MemoryNamespace != nil && strings.HasPrefix(*a.MemoryNamespace, prefix)) {
				return fmt.Errorf("call namespace collision")
			}
		}
		for _, r := range stage.Result.Artifacts {
			if r.From != nil && strings.HasPrefix(r.From.Namespace, prefix) {
				return fmt.Errorf("call result collision")
			}
		}
	}
	cursor := child.EntryStage
	seen := map[string]bool{}
	produced := map[resolved.ArtifactBinding]bool{}
	for {
		s, ok := child.Stages[cursor]
		if !ok || seen[cursor] || s.ResultGate != nil || s.ActionGate != nil || s.On.Summarized != nil || s.Session != contracts.WorkerSessionIsolated || !callTerminalFailures(s) || s.ScanPlan != nil || s.ScanPreparation != nil {
			return fmt.Errorf("expected a linear isolated callee")
		}
		seen[cursor] = true
		if s.Operation != nil && s.Operation.Ref == contracts.OpenAPIDiff {
			if binding, present := s.Operation.Arguments["format_from"]; present {
				name, ok := binding.Value.(string)
				if !ok {
					return fmt.Errorf("invalid input source")
				}
				operation := *s.Operation
				binding.Value = prefix + name
				operation.Arguments = map[string]contracts.ToolArgumentBinding{"format_from": binding}
				s.Operation = &operation
			}
		}
		for local, b := range s.Context.Artifacts {
			if b.Namespace == "inputs" {
				in, ok := ctx.Artifacts[b.Name]
				if !ok {
					return fmt.Errorf("undeclared input %q", b.Name)
				}
				s.Context.Artifacts[local] = in
			} else {
				if !produced[resolved.ArtifactBinding{Namespace: b.Namespace, Name: b.Name}] {
					return fmt.Errorf("hidden or unavailable callee input %q", local)
				}
				b.Namespace = prefix + b.Namespace
				s.Context.Artifacts[local] = b
			}
		}
		for local, a := range s.Agents {
			a.Namespace = prefix + a.Namespace
			if err := resolved.ValidateArtifactComponent("callee namespace", a.Namespace); err != nil {
				return err
			}
			// Only the repeat body shares notes across turns. An inlined
			// Workflow keeps its own private bindings, including Memory.
			if a.MemoryNamespace != nil {
				name := prefix + *a.MemoryNamespace
				if err := resolved.ValidateArtifactComponent("callee memoryNamespace", name); err != nil {
					return err
				}
				a.MemoryNamespace = &name
			}
			s.Agents[local] = a
		}
		for _, r := range s.Result.Artifacts {
			if r.From == nil {
				return fmt.Errorf("explicit callee output bindings required")
			}
			if _, exists := produced[*r.From]; exists {
				return fmt.Errorf("callee output collision")
			}
			produced[*r.From] = r.Required
			r.From.Namespace = prefix + r.From.Namespace
			if err := resolved.ValidateArtifactComponent("callee output", r.From.Namespace); err != nil {
				return err
			}
		}
		next := s.On.Succeeded
		switch next.Kind {
		case resolved.TransitionNext:
			if len(s.WorkflowOutputs) != 0 {
				return fmt.Errorf("only terminal outputs may escape a call")
			}
			s.On.Succeeded.NextStage = prefix + next.NextStage
		case resolved.TransitionSucceed:
			r, ok := s.Result.Artifacts[s.WorkflowOutputs["result"]]
			if !ok || r.From == nil || !r.Required || len(seen) != len(child.Stages) || !slices.Equal(out.MediaTypes, r.MediaTypes) {
				return fmt.Errorf("callee must end in one required compatible result")
			}
			s.WorkflowOutputs = map[string]string{}
			s.On.Succeeded = resolved.TransitionAction{Kind: resolved.TransitionNext, NextStage: prefix + resolved.CallJoinStage}
			if _, ok := child.Stages[resolved.CallJoinStage]; ok {
				return fmt.Errorf("callee Stage collides with join")
			}
			join.Context.Artifacts = map[string]resolved.ContextArtifact{"source": {Namespace: r.From.Namespace, Name: r.From.Name, Required: true}}
			parent.Stages[prefix+resolved.CallJoinStage] = join
		default:
			return fmt.Errorf("unsupported call success path")
		}
		// Freeze the caller's choice on private stages only. The child and
		// join retain their own ordinary publication semantics.
		for i := range s.Context.Documents {
			// A private callee cannot publish into the caller's Project.
			s.Context.Documents[i].ProjectOutput = ""
		}
		s.CheckBeforeNext = checkResults
		parent.Stages[prefix+cursor] = s
		if next.Kind == resolved.TransitionSucceed {
			return nil
		}
		cursor = next.NextStage
	}
}
