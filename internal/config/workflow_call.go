package config

import (
	"encoding/json"
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
	"go.yaml.in/yaml/v4"
)

type callAction struct {
	Kind     string `yaml:"kind"`
	Workflow string `yaml:"workflow"`
}

type callSource struct {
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
		if s.Call.Kind != yaml.MappingNode || s.Planner != "" || s.Operation != nil ||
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
	encodedStages := 0
	for _, alias := range aliases {
		ref := actions[alias].Workflow
		if err := resolved.ValidateWorkflowName("action alias", alias); err != nil {
			return err
		}
		if _, err := resolved.ParseSelector(ref); err != nil {
			return err
		}
		child, ok := l.workflows[ref]
		if !ok || (child.Ref.Name == parent.Ref.Name && child.Ref.Version == parent.Ref.Version) {
			return fmt.Errorf("missing or recursive call %q", ref)
		}
		if child.TokenBudget != nil && (parent.TokenBudget == nil || *child.TokenBudget != *parent.TokenBudget) {
			return fmt.Errorf("callee token limits must match the parent Run")
		}
		if child.AuditTask != nil || len(child.Stages) == 0 || len(child.Stages) > resolved.MaxCallStages ||
			len(child.Outputs) != 1 || !child.Outputs["result"].Required ||
			!maps.Equal(child.Parameters, parent.Parameters) || child.MaxSubtasks != parent.MaxSubtasks ||
			child.StageTimeoutSeconds != parent.StageTimeoutSeconds {
			return fmt.Errorf("callee %q requires one result, identical parameters and limits, and 1..8 ordinary stages", ref)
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
		digests[ref] = digest
	}
	slices.Sort(calls)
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
		for index, alias := range aliases {
			ref := actions[alias].Workflow
			child := l.workflows[ref].Clone()
			prefix := fmt.Sprintf("%s_c%d_", name, index+1)
			if err := inlineCall(parent, child, inputs, join, prefix, prev, check.Kind != 0); err != nil {
				return fmt.Errorf("call %q action %q: %w", name, alias, err)
			}
			target := resolved.ActionTarget{Workflow: ref, Digest: digests[ref], NextStage: prefix + child.EntryStage, Kind: actions[alias].Kind}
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
			if strings.HasPrefix(a.Namespace, prefix) {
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
