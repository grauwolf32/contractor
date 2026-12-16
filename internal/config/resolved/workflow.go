package resolved

import (
	"fmt"
	"maps"
	"slices"
	"sort"
	"unicode/utf8"

	artifactpolicy "github.com/grauwolf32/contractor/internal/artifacts/policy"
	"github.com/grauwolf32/contractor/internal/contracts"
)

// WorkflowSkillRefs returns the sorted logical union retained by a Run
// snapshot, including templates used only by later Stages.
func WorkflowSkillRefs(workflow ResolvedWorkflow) ([]contracts.ArtifactRef, error) {
	union := make(map[string]contracts.ArtifactRef)
	for _, stage := range workflow.Stages {
		for _, binding := range stage.Agents {
			if err := binding.Template.Validate(); err != nil {
				return nil, fmt.Errorf("invalid AgentTemplate %s@%s: %w", binding.Template.Ref.TemplateID, binding.Template.Ref.Version, err)
			}
			for _, skill := range binding.Template.Skills {
				union[skill.Name] = skill
			}
		}
	}
	if len(union) > contracts.MaxWorkflowRunSkills {
		return nil, fmt.Errorf("WorkflowRun may retain at most %d distinct skills", contracts.MaxWorkflowRunSkills)
	}
	names := make([]string, 0, len(union))
	for name := range union {
		names = append(names, name)
	}
	sort.Strings(names)
	result := make([]contracts.ArtifactRef, 0, len(names))
	for _, name := range names {
		result = append(result, union[name])
	}
	return result, nil
}

// WorkflowSkillSets returns one sorted name set per distinct retained
// AgentTemplate. It is used only for per-template package byte limits.
func WorkflowSkillSets(workflow ResolvedWorkflow) [][]string {
	templates := make(map[string][]string)
	for _, stage := range workflow.Stages {
		for _, binding := range stage.Agents {
			if len(binding.Template.Skills) == 0 {
				continue
			}
			key := binding.Template.Ref.TemplateID + "@" + binding.Template.Ref.Version + ":" + binding.Template.Ref.Digest
			if _, exists := templates[key]; exists {
				continue
			}
			names := make([]string, len(binding.Template.Skills))
			for index, skill := range binding.Template.Skills {
				names[index] = skill.Name
			}
			templates[key] = names
		}
	}
	keys := make([]string, 0, len(templates))
	for key := range templates {
		keys = append(keys, key)
	}
	sort.Strings(keys)
	result := make([][]string, 0, len(keys))
	for _, key := range keys {
		result = append(result, append([]string(nil), templates[key]...))
	}
	return result
}

// AllowsOptionalSource reports when omitting an absent source leaves no
// other inputs, imported state, or exports to prepare. Stage validation also
// checks that every consumer can run without a workspace.
func (w WorkspaceContext) AllowsOptionalSource() bool {
	return w.Mode == contracts.WorkspaceModeOverlay && len(w.Sources) == 1 && w.State == nil && w.Export == nil && len(w.Files) == 0 && len(w.Sets) == 0
}

// ValidateStageWorkspace checks a Stage's workspace against the registered
// descriptors of its Agents' templates: the SandboxProfile a Toolset requires,
// the workspace mode a SandboxProfile needs, the workspace that
// workspace-dependent Toolsets need, and the exact media types of the
// workspace export result slots.
func ValidateStageWorkspace(
	context StageContext,
	result StageResultContract,
	agents map[string]ResolvedAgentBinding,
) error {
	registered := registeredDescriptors()
	workspaceToolsets := false
	readsSources := false
	overlayToolset := ""
	for _, agent := range agents {
		if err := sandboxToolCompatibility(registered, agent.Template); err != nil {
			return err
		}
		profile := agent.Template.SandboxProfile.SandboxProfileID + "@" + agent.Template.SandboxProfile.Version
		required := registered.SandboxProfiles[profile]
		workspaceToolsets = workspaceToolsets || required.WorkspaceMode != ""
		if required.WorkspaceMode != "" && (context.Workspace == nil || context.Workspace.Mode != required.WorkspaceMode) {
			return fmt.Errorf("SandboxProfile %s requires context.workspace.mode %s", profile, required.WorkspaceMode)
		}
		for _, selection := range agent.Template.Toolsets {
			ref := selection.Ref.ToolsetID + "@" + selection.Ref.Version
			if registered.Toolsets[ref].RequiresWorkspace {
				workspaceToolsets = true
			}
			switch ref {
			case "source-analysis@1":
				readsSources = true
				overlayToolset = ref
			case "workspace-changes@1", "security-findings-trace@1":
				overlayToolset = ref
			}
		}
	}
	if (workspaceToolsets || readsSources) && context.Workspace == nil {
		return fmt.Errorf("workspace-dependent Toolsets require context.workspace")
	}
	if overlayToolset != "" && context.Workspace != nil && context.Workspace.Mode != contracts.WorkspaceModeOverlay {
		return fmt.Errorf("%s requires context.workspace.mode overlay", overlayToolset)
	}
	if workspace := context.Workspace; workspace != nil {
		for _, source := range workspace.Sources {
			binding, exists := context.Artifacts[source.Artifact]
			if exists && !binding.Required && (!workspace.AllowsOptionalSource() || !readsSources || workspaceToolsets) {
				return fmt.Errorf("optional workspace source requires a source reader and no mandatory workspace consumers")
			}
		}
	}
	if context.Workspace == nil || context.Workspace.Export == nil {
		return nil
	}
	export := context.Workspace.Export
	state, stateExists := result.Artifacts[export.State]
	diff, diffExists := result.Artifacts[export.Diff]
	if !stateExists || len(state.MediaTypes) != 1 || state.MediaTypes[0] != contracts.OverlayMediaType {
		return fmt.Errorf("context.workspace.export.state must name a result slot with exact workspace overlay media type")
	}
	if !diffExists || len(diff.MediaTypes) != 1 || diff.MediaTypes[0] != "text/x-diff" {
		return fmt.Errorf("context.workspace.export.diff must name a result slot with exact text/x-diff media type")
	}
	return nil
}

// ValidateWorkflowGraph verifies the resolved serial control-flow contract.
// It is exported so the Scheduler can distrust and revalidate a durable JSON
// snapshot without consulting the mutable configuration directory.
func ValidateWorkflowGraph(workflow ResolvedWorkflow) error {
	if utf8.RuneCountInString(workflow.Description) > 2000 {
		return fmt.Errorf("Workflow description exceeds 2000 characters")
	}
	for _, p := range workflow.Parameters {
		if err := p.Validate(false); err != nil {
			return err
		}
	}
	if err := workflow.TokenBudget.validate(); err != nil {
		return err
	}
	if err := workflow.StageTimeoutSeconds.Validate(); err != nil {
		return err
	}
	if err := workflow.MaxSubtasks.Validate(); err != nil {
		return err
	}
	if err := ValidateAuditTaskWorkflow(workflow); err != nil {
		return err
	}
	if len(workflow.Stages) == 0 {
		return fmt.Errorf("Workflow Graph must contain at least one Stage")
	}
	if _, ok := workflow.Stages[workflow.EntryStage]; !ok {
		return fmt.Errorf("Workflow Graph entry Stage %q does not exist", workflow.EntryStage)
	}
	names := make([]string, 0, len(workflow.Stages))
	adjacency := make(map[string]map[string]struct{}, len(workflow.Stages))
	for name := range workflow.Stages {
		names = append(names, name)
		adjacency[name] = make(map[string]struct{})
	}
	sort.Strings(names)
	for _, name := range names {
		stage := workflow.Stages[name]
		if workflow.TokenBudget != nil {
			if _, err := stage.TokenAmount(); err != nil {
				return fmt.Errorf("Stage %q: %w", name, err)
			}
			for _, edge := range stage.On.Actions() {
				if edge.Action.Escalate != nil {
					return fmt.Errorf("token-budgeted Stages require fixed participant roles")
				}
			}
		} else if stage.TokenGrant != nil {
			return fmt.Errorf("Stage grant requires a Workflow tokenBudget")
		}
		if stage.StageTimeoutSeconds != workflow.StageTimeoutSeconds {
			return fmt.Errorf("Stage %q stageTimeoutSeconds differs from its Workflow selection", name)
		}
		if stage.MaxSubtasks != workflow.MaxSubtasks {
			return fmt.Errorf("Stage %q maxSubtasks differs from its Workflow selection", name)
		}
		if err := ValidateWorkflowName("Stage name", name); err != nil {
			return err
		}
		if err := validateStageAgentNames(fmt.Sprintf("Stage %q", name), stage.Agents); err != nil {
			return err
		}
		if err := stage.Session.Validate(); err != nil {
			return fmt.Errorf("Stage %q: %w", name, err)
		}
		for _, input := range stage.Context.Artifacts {
			if input.Namespace == artifactpolicy.CheckpointNamespace {
				return fmt.Errorf("private binding in Stage context")
			}
		}
		if err := validateStageMaterials(stage); err != nil {
			return fmt.Errorf("Stage %q: %w", name, err)
		}
		if w := stage.Context.Workspace; w != nil {
			for _, set := range w.Sets {
				slot := stage.Context.Artifacts[set.Artifact].Name
				if !workflow.Inputs[slot].MaterialSet {
					return fmt.Errorf("Stage %q directory requires materialSet input %q", name, slot)
				}
			}
			for _, file := range w.Files {
				alias := stage.Context.Artifacts[file.Artifact]
				if alias.Namespace == "inputs" && workflow.Inputs[alias.Name].MaterialSet {
					return fmt.Errorf("material sets mount only as directories")
				}
			}
		}
		if err := ValidateStageExecutor(stage); err != nil {
			return fmt.Errorf("Stage %q: %w", name, err)
		}
		if err := validateCheckpointOutputs(stage); err != nil {
			return fmt.Errorf("Stage %q: %w", name, err)
		}
		if err := validateResearchHandoff(workflow, name, stage); err != nil {
			return fmt.Errorf("Stage %q: %w", name, err)
		}
		if stage.Operation != nil {
			if stage.Operation.Ref == contracts.DocumentCompose {
				for slot, input := range stage.Context.Artifacts {
					isSet := input.Namespace == "inputs" && workflow.Inputs[input.Name].MaterialSet
					if isSet != (slot == "materials") {
						return fmt.Errorf("document composition requires a material set only for the materials slot")
					}
				}
			}
			if stage.Operation.Ref == contracts.MaterialSetMerge {
				for _, input := range stage.Context.Artifacts {
					if !workflow.Inputs[input.Name].MaterialSet {
						return fmt.Errorf("material operation requires declared material sets")
					}
				}
				if stage.Context.Artifacts["left"].Name == stage.Context.Artifacts["right"].Name {
					return fmt.Errorf("material merge requires distinct input slots")
				}
			}
			for _, binding := range stage.Operation.Arguments {
				if binding.Source == "parameter" {
					parameter, exists := workflow.Parameters[binding.Name]
					if !exists || (!parameter.Required && binding.Default == nil) {
						return fmt.Errorf("Stage %q operation parameter must be declared and required or have a default", name)
					}
				}
			}
		}
		if err := validateResolvedStageMappings(name, stage, workflow.Outputs); err != nil {
			return err
		}
		if err := validateResearchActions(workflow, name, stage); err != nil {
			return fmt.Errorf("Stage %q: %w", name, err)
		}
		if err := validateResultGate(stage); err != nil {
			return fmt.Errorf("Stage %q: %w", name, err)
		}
		if err := workflow.validateQuestionHandoff(stage); err != nil {
			return fmt.Errorf("Stage %q: %w", name, err)
		}
		if err := workflow.validateActionGate(stage); err != nil {
			return fmt.Errorf("Stage %q: %w", name, err)
		}
		if a := stage.ActionGate; a != nil {
			for _, target := range a.Choices {
				if _, ok := workflow.Stages[target.NextStage]; !ok {
					return fmt.Errorf("Stage %q action target does not exist", name)
				}
				adjacency[name][target.NextStage] = struct{}{}
			}
		}
		if gate := stage.ResultGate; gate != nil {
			if _, ok := workflow.Stages[gate.NextStage]; !ok {
				return fmt.Errorf("Stage %q resultGate target does not exist", name)
			}
			adjacency[name][gate.NextStage] = struct{}{}
		}
		for _, check := range stage.On.Actions() {
			allowed := map[TransitionKind]bool{TransitionNext: true, TransitionRetry: true, TransitionEscalate: true, TransitionFail: true}
			if check.Outcome == "succeeded" {
				allowed = map[TransitionKind]bool{TransitionNext: true, TransitionSucceed: true, TransitionFail: true}
			} else if check.Outcome == "conflict" {
				allowed = map[TransitionKind]bool{TransitionNext: true, TransitionFail: true}
			} else if check.Outcome == "summarized" {
				allowed = map[TransitionKind]bool{TransitionEscalate: true}
			}
			field := "Stage " + name + " on." + check.Outcome
			if err := validateResolvedTransition(field, check.Action, workflow.Stages, allowed); err != nil {
				return err
			}
			if err := ValidateStageEscalationVariant(name, check.Outcome, stage, check.Action); err != nil {
				return err
			}
			continuation := transitionContinuation(check.Action)
			if continuation.Kind == TransitionNext {
				adjacency[name][continuation.NextStage] = struct{}{}
			}
		}
	}
	if err := workflow.validateFork(); err != nil {
		return err
	}
	if err := workflow.validateHumanQuestion(); err != nil {
		return err
	}
	if err := validateInputConsumers(workflow, adjacency); err != nil {
		return err
	}
	if err := validateCallFeedback(workflow); err != nil {
		return err
	}
	if err := validateProjectMaterials(workflow); err != nil {
		return err
	}
	if err := ValidateWorkflowExecutionConfigs(workflow); err != nil {
		return err
	}
	if err := validateToolWorkflowInputs(workflow, registeredDescriptors().Toolsets); err != nil {
		return err
	}

	reachable := make(map[string]bool, len(workflow.Stages))
	var visit func(string)
	visit = func(name string) {
		if reachable[name] {
			return
		}
		reachable[name] = true
		targets := slices.Sorted(maps.Keys(adjacency[name]))
		for _, target := range targets {
			visit(target)
		}
	}
	visit(workflow.EntryStage)
	for _, name := range names {
		if !reachable[name] {
			return fmt.Errorf("Workflow Graph Stage %q is unreachable from entry Stage %q", name, workflow.EntryStage)
		}
	}

	order, err := topologicalStageOrder(names, adjacency)
	if err != nil {
		return err
	}
	flows := make(map[string]workflowOutputFlow, len(workflow.Stages))
	flows[workflow.EntryStage] = newWorkflowOutputFlow()
	for _, name := range order {
		incoming := flows[name]
		if !incoming.initialized {
			return fmt.Errorf("Workflow Graph Stage %q has no executable predecessor", name)
		}
		stage := workflow.Stages[name]
		for outputName := range stage.WorkflowOutputs {
			if _, alreadyBound := incoming.may[outputName]; alreadyBound {
				return fmt.Errorf("Workflow output %q may be mapped more than once on one Graph path", outputName)
			}
		}
		succeeded := incoming.clone()
		for outputName, resultName := range stage.WorkflowOutputs {
			if stage.Result.Artifacts[resultName].Required {
				succeeded.must[outputName] = struct{}{}
			}
			succeeded.may[outputName] = struct{}{}
		}
		if err := applyWorkflowTransition(
			name, stage.On.Succeeded, succeeded, workflow.Outputs, flows,
		); err != nil {
			return err
		}
		if a := stage.ActionGate; a != nil {
			for _, target := range a.Choices {
				flow := succeeded
				if stage.CanAskHuman() {
					flow = incoming
				}
				if err := applyWorkflowTransition(name, TransitionAction{Kind: TransitionNext, NextStage: target.NextStage}, flow, workflow.Outputs, flows); err != nil {
					return err
				}
			}
		}
		if gate := stage.ResultGate; gate != nil {
			if err := applyWorkflowTransition(name, TransitionAction{Kind: TransitionNext, NextStage: gate.NextStage}, succeeded, workflow.Outputs, flows); err != nil {
				return err
			}
		}
		for _, named := range stage.On.Actions() {
			if named.Outcome == "succeeded" || named.Outcome == "summarized" {
				continue
			}
			if err := applyWorkflowTransition(
				name, named.Action, incoming, workflow.Outputs, flows,
			); err != nil {
				return err
			}
		}
	}
	return validateResearchCoverage(workflow)
}

func validateResolvedStageMappings(
	stageName string,
	stage ResolvedStage,
	workflowOutputs map[string]ArtifactSlot,
) error {
	for outputName, resultName := range stage.WorkflowOutputs {
		output, ok := workflowOutputs[outputName]
		if !ok {
			return fmt.Errorf("Stage %q maps undeclared Workflow output %q", stageName, outputName)
		}
		result, ok := stage.Result.Artifacts[resultName]
		if !ok {
			return fmt.Errorf("Stage %q maps output %q from undeclared result %q", stageName, outputName, resultName)
		}
		if !MediaTypesIntersect(output.MediaTypes, result.MediaTypes) {
			return fmt.Errorf("Stage %q maps output %q with incompatible media types", stageName, outputName)
		}
	}
	return nil
}

func validateResolvedTransition(
	field string,
	action TransitionAction,
	stages map[string]ResolvedStage,
	allowed map[TransitionKind]bool,
) error {
	if !allowed[action.Kind] {
		return fmt.Errorf("%s Transition action %q is not allowed", field, action.Kind)
	}
	switch action.Kind {
	case TransitionNext:
		if action.Retry != nil || action.Escalate != nil || action.NextStage == "" {
			return fmt.Errorf("%s next Transition has an invalid payload", field)
		}
		if _, ok := stages[action.NextStage]; !ok {
			return fmt.Errorf("%s next Transition names unknown Stage %q", field, action.NextStage)
		}
	case TransitionRetry:
		if action.NextStage != "" || action.Escalate != nil || action.Retry == nil || action.Retry.MaxAttempts < 2 {
			return fmt.Errorf("%s retry Transition requires bounded maxAttempts >= 2", field)
		}
		if err := validateResolvedTransition(
			field+".retry.then",
			action.Retry.Then,
			stages,
			map[TransitionKind]bool{TransitionNext: true, TransitionFail: true},
		); err != nil {
			return err
		}
	case TransitionEscalate:
		if action.NextStage != "" || action.Retry != nil || action.Escalate == nil || action.Escalate.MaxAttempts < 1 {
			return fmt.Errorf("%s escalate Transition requires bounded maxAttempts >= 1", field)
		}
		if action.Escalate.Planner != nil {
			if action.Escalate.Then != (TransitionAction{}) {
				return fmt.Errorf("%s summary strategy escalation has no then", field)
			}
			return nil
		}
		if err := validateResolvedTransition(
			field+".escalate.then",
			action.Escalate.Then,
			stages,
			map[TransitionKind]bool{TransitionNext: true, TransitionFail: true},
		); err != nil {
			return err
		}
	case TransitionSucceed, TransitionFail:
		if action.NextStage != "" || action.Retry != nil || action.Escalate != nil {
			return fmt.Errorf("%s terminal Transition has an invalid payload", field)
		}
	default:
		return fmt.Errorf("%s has unknown Transition action %q", field, action.Kind)
	}
	return nil
}

func transitionContinuation(action TransitionAction) TransitionAction {
	if action.Kind == TransitionRetry && action.Retry != nil {
		return action.Retry.Then
	}
	if action.Kind == TransitionEscalate && action.Escalate != nil {
		return action.Escalate.Then
	}
	return action
}

func topologicalStageOrder(
	names []string,
	adjacency map[string]map[string]struct{},
) ([]string, error) {
	indegree := make(map[string]int, len(names))
	for _, name := range names {
		for target := range adjacency[name] {
			indegree[target]++
		}
	}
	ready := make([]string, 0, len(names))
	for _, name := range names {
		if indegree[name] == 0 {
			ready = append(ready, name)
		}
	}
	order := make([]string, 0, len(names))
	for len(ready) > 0 {
		sort.Strings(ready)
		name := ready[0]
		ready = ready[1:]
		order = append(order, name)
		for _, target := range slices.Sorted(maps.Keys(adjacency[name])) {
			indegree[target]--
			if indegree[target] == 0 {
				ready = append(ready, target)
			}
		}
	}
	if len(order) != len(names) {
		return nil, fmt.Errorf("Workflow Graph contains a next Transition Cycle")
	}
	return order, nil
}

type workflowOutputFlow struct {
	initialized bool
	must        map[string]struct{}
	may         map[string]struct{}
}

func newWorkflowOutputFlow() workflowOutputFlow {
	return workflowOutputFlow{
		initialized: true,
		must:        make(map[string]struct{}),
		may:         make(map[string]struct{}),
	}
}

func (f workflowOutputFlow) clone() workflowOutputFlow {
	result := newWorkflowOutputFlow()
	for name := range f.must {
		result.must[name] = struct{}{}
	}
	for name := range f.may {
		result.may[name] = struct{}{}
	}
	return result
}

func mergeWorkflowOutputFlow(current, incoming workflowOutputFlow) workflowOutputFlow {
	if !current.initialized {
		return incoming.clone()
	}
	result := current.clone()
	for name := range result.must {
		if _, present := incoming.must[name]; !present {
			delete(result.must, name)
		}
	}
	for name := range incoming.may {
		result.may[name] = struct{}{}
	}
	return result
}

func applyWorkflowTransition(
	stageName string,
	action TransitionAction,
	flow workflowOutputFlow,
	outputs map[string]ArtifactSlot,
	flows map[string]workflowOutputFlow,
) error {
	action = transitionContinuation(action)
	switch action.Kind {
	case TransitionNext:
		flows[action.NextStage] = mergeWorkflowOutputFlow(flows[action.NextStage], flow)
	case TransitionSucceed:
		for outputName, slot := range outputs {
			if _, bound := flow.must[outputName]; slot.Required && !bound {
				return fmt.Errorf(
					"Workflow Graph may succeed at Stage %q without required output %q",
					stageName,
					outputName,
				)
			}
		}
	case TransitionFail:
		return nil
	default:
		return fmt.Errorf("Workflow Graph has unresolved Transition action %q", action.Kind)
	}
	return nil
}
