package config

import (
	"errors"
	"fmt"
	"strings"
	"unicode/utf8"

	artifactpolicy "github.com/grauwolf32/contractor/internal/artifacts/policy"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"go.yaml.in/yaml/v4"
)

func (l *loader) resolveWorkflow(selector resolved.Selector, spec *workflowSpecSource) (resolved.ResolvedWorkflow, error) {
	if spec == nil {
		return resolved.ResolvedWorkflow{}, fmt.Errorf("spec is required")
	}
	if err := validateCallDeclaration(spec); err != nil {
		return resolved.ResolvedWorkflow{}, workflowField(err, "spec.actions", "Check the call and its exact choices.")
	}
	if err := expandWorkflowRepeat(spec); err != nil {
		return resolved.ResolvedWorkflow{}, workflowField(err, "spec.repeat", "Check the bounded repeat, state bindings and terminal exits.")
	}
	stageTimeout, err := resolveWorkflowStageTimeout(spec.StageTimeoutSeconds)
	if err != nil {
		return resolved.ResolvedWorkflow{}, err
	}
	maxSubtasks, err := resolveWorkflowMaxSubtasks(spec.MaxSubtasks)
	if err != nil {
		return resolved.ResolvedWorkflow{}, err
	}
	presentation, err := resolveWorkflowPresentation(spec.Presentation)
	if err != nil {
		return resolved.ResolvedWorkflow{}, err
	}
	parameters, err := resolveParameters(spec.Parameters)
	if err != nil {
		return resolved.ResolvedWorkflow{}, err
	}
	inputs, err := resolveArtifactSlots("spec.inputs", spec.Inputs, false)
	if err != nil {
		return resolved.ResolvedWorkflow{}, err
	}
	outputs, err := resolveArtifactSlots("spec.outputs", spec.Outputs, true)
	if err != nil {
		return resolved.ResolvedWorkflow{}, err
	}
	if spec.Stages == nil || len(*spec.Stages) == 0 {
		return resolved.ResolvedWorkflow{}, fmt.Errorf("spec.stages must be a non-empty mapping")
	}
	if err := resolved.ValidateWorkflowName("spec.entryStage", spec.EntryStage); err != nil {
		return resolved.ResolvedWorkflow{}, err
	}
	if _, ok := (*spec.Stages)[spec.EntryStage]; !ok {
		return resolved.ResolvedWorkflow{}, fmt.Errorf("spec.entryStage %q does not name a Stage", spec.EntryStage)
	}

	stages := make(map[string]resolved.ResolvedStage, len(*spec.Stages))
	for name, source := range *spec.Stages {
		if err := resolved.ValidateWorkflowName("Stage name", name); err != nil {
			return resolved.ResolvedWorkflow{}, err
		}
		if source.Call.Kind != 0 {
			// The join is an ordinary copy. Its source is replaced with each
			// selected terminal binding during expansion.
			required := true
			source.Operation = &resolved.ServerOperationConfig{Ref: contracts.ArtifactCopyOperation, Arguments: map[string]contracts.ToolArgumentBinding{}}
			source.Context = &stageContextSource{Artifacts: &map[string]contextArtifactSource{"source": {Namespace: "inputs", Name: "source", Required: &required}}}
		}
		stage, stageErr := l.resolveStage(name, source, outputs, *spec.Stages)
		if stageErr != nil {
			return resolved.ResolvedWorkflow{}, workflowField(fmt.Errorf("spec.stages.%s: %w", name, stageErr), "spec.stages."+name, "Check the Stage fields and execution settings.")
		}
		if source.TokenGrant.Kind != 0 {
			if source.TokenGrant.Kind != yaml.MappingNode || source.Call.Kind != 0 {
				return resolved.ResolvedWorkflow{}, fmt.Errorf("invalid tokenGrant on %s", name)
			}
			grant, err := resolveTokenGrant(source.TokenGrant)
			if err != nil {
				return resolved.ResolvedWorkflow{}, fmt.Errorf("spec.stages.%s.tokenGrant: %w", name, err)
			}
			stage.TokenGrant = grant
		}
		stage.StageTimeoutSeconds = stageTimeout
		stage.MaxSubtasks = maxSubtasks
		stages[name] = stage
	}
	// As for Stages, the decoded auditTask belongs to this load alone.
	workflow := resolved.ResolvedWorkflow{
		StageTimeoutSeconds: stageTimeout,
		MaxSubtasks:         maxSubtasks,
		Ref:                 resolved.WorkflowRef{Name: selector.ID, Version: selector.Version},
		AuditTask:           spec.AuditTask,
		Presentation:        presentation,
		Description:         spec.Description,
		Parameters:          parameters,
		Inputs:              inputs,
		Outputs:             outputs,
		EntryStage:          spec.EntryStage,
		Stages:              stages,
	}
	if spec.TokenBudget.Kind != 0 {
		var b struct {
			Max     yaml.Node `yaml:"maxTotalTokens"`
			Reserve yaml.Node `yaml:"verificationReserve"`
		}
		if err := spec.TokenBudget.Load(&b, yaml.WithKnownFields(), yaml.WithUniqueKeys()); err != nil {
			return resolved.ResolvedWorkflow{}, err
		}
		budget := new(resolved.TokenBudget)
		if b.Max.ShortTag() != "!!int" || b.Max.Decode(&budget.MaxTotalTokens) != nil || b.Reserve.Kind != 0 && (b.Reserve.ShortTag() != "!!int" || b.Reserve.Decode(&budget.VerificationReserve) != nil) {
			return resolved.ResolvedWorkflow{}, fmt.Errorf("tokenBudget requires integer maxTotalTokens and optional verificationReserve")
		}
		workflow.TokenBudget = budget
	}
	if err := l.resolveWorkflowExecutionConfig(&workflow, spec.ExecutionConfig); err != nil {
		return resolved.ResolvedWorkflow{}, executionConfigError(err)
	}
	if err := l.expandWorkflowCalls(spec, &workflow); err != nil {
		return resolved.ResolvedWorkflow{}, workflowField(err, "spec.actions", "Check the pinned workflows, bindings and expanded graph.")
	}
	for name, source := range *spec.Stages {
		if node := source.Fork; node.Kind != 0 {
			var f struct {
				Count    yaml.Node `yaml:"count"`
				Branches []string  `yaml:"branches"`
				Join     struct {
					Worker string    `yaml:"worker"`
					Resume yaml.Node `yaml:"resume"`
				} `yaml:"join"`
			}
			var count int
			var resume bool
			if node.Kind != yaml.MappingNode || node.Load(&f, yaml.WithKnownFields(), yaml.WithUniqueKeys()) != nil ||
				f.Count.ShortTag() != "!!int" || f.Count.Decode(&count) != nil || f.Join.Resume.ShortTag() != "!!bool" || f.Join.Resume.Decode(&resume) != nil ||
				source.AskHuman.Kind != 0 || name != workflow.EntryStage {
				return resolved.ResolvedWorkflow{}, fmt.Errorf("invalid fork on %q", name)
			}
			if err := workflow.CompileFork(count, f.Branches, f.Join.Worker, resume); err != nil {
				return resolved.ResolvedWorkflow{}, err
			}
		}
		if source.AskHuman.Kind == 0 {
			continue
		}
		var form struct {
			resolved.HumanInputForm `yaml:",inline"`
			MaxQuestions            yaml.Node `yaml:"maxQuestions,omitempty"`
		}
		if source.AskHuman.Kind != yaml.MappingNode || source.AskHuman.Load(&form, yaml.WithKnownFields(), yaml.WithUniqueKeys()) != nil || form.Validate() != nil {
			return resolved.ResolvedWorkflow{}, fmt.Errorf("invalid askHuman form on %q", name)
		}
		limit := 1
		if n := form.MaxQuestions; n.Kind != 0 && (n.ShortTag() != "!!int" || n.Decode(&limit) != nil || limit < 1 || limit > 2) {
			return resolved.ResolvedWorkflow{}, fmt.Errorf("askHuman.maxQuestions must be 1 or 2")
		}
		if err := workflow.CompileHumanQuestion(name, form.HumanInputForm, limit); err != nil {
			return resolved.ResolvedWorkflow{}, err
		}
	}
	if err := resolved.ValidateWorkflowGraph(workflow); err != nil {
		return resolved.ResolvedWorkflow{}, workflowField(err, "spec.stages", "Check transitions, required artifacts on every incoming path and output media types.")
	}
	if _, err := resolved.WorkflowSkillRefs(workflow); err != nil {
		return resolved.ResolvedWorkflow{}, err
	}
	// A Run without execution overrides stores exactly this snapshot, so it
	// must fit its bound (CAT-R76); ResolveRunWorkflow measures overrides.
	if _, err := resolved.EncodeResolvedWorkflowSnapshot(workflow); err != nil {
		return resolved.ResolvedWorkflow{}, err
	}
	return workflow, nil
}

func resolveWorkflowStageTimeout(source yaml.Node) (resolved.StageTimeoutSeconds, error) {
	if source.Kind == 0 {
		return 0, nil
	}
	var value int
	if source.Kind != yaml.ScalarNode || source.Tag != "!!int" {
		return 0, fmt.Errorf("spec.stageTimeoutSeconds must be an integer from 1 to %d", resolved.MaxStageTimeoutSeconds)
	}
	if err := source.Decode(&value); err != nil {
		return 0, fmt.Errorf("spec.stageTimeoutSeconds: %w", err)
	}
	selection := resolved.StageTimeoutSeconds(value)
	if value == 0 {
		return 0, fmt.Errorf("spec.stageTimeoutSeconds must be positive when present")
	}
	if err := selection.Validate(); err != nil {
		return 0, fmt.Errorf("spec.stageTimeoutSeconds: %w", err)
	}
	return selection, nil
}

func resolveWorkflowMaxSubtasks(source yaml.Node) (contracts.PlannerSubtaskLimit, error) {
	if source.Kind == 0 {
		return 0, nil
	}
	var value int
	if source.Kind != yaml.ScalarNode || source.Tag != "!!int" {
		return 0, fmt.Errorf("spec.maxSubtasks must be an integer from 1 to %d", contracts.MaxPlannerSubtasks)
	}
	if err := source.Decode(&value); err != nil {
		return 0, fmt.Errorf("spec.maxSubtasks: %w", err)
	}
	limit := contracts.PlannerSubtaskLimit(value)
	if value == 0 {
		return 0, fmt.Errorf("spec.maxSubtasks must be an integer from 1 to %d", contracts.MaxPlannerSubtasks)
	}
	if err := limit.Validate(); err != nil {
		return 0, fmt.Errorf("spec.maxSubtasks: %w", err)
	}
	return limit, nil
}

func resolveWorkflowPresentation(source *workflowPresentationSource) (*resolved.WorkflowPresentation, error) {
	if source == nil {
		return nil, nil
	}
	for _, field := range []struct {
		name    string
		value   string
		maximum int
	}{
		{name: "displayName", value: source.DisplayName, maximum: 160},
		{name: "description", value: source.Description, maximum: 2000},
	} {
		if !utf8.ValidString(field.value) || strings.TrimSpace(field.value) == "" {
			return nil, fmt.Errorf("spec.presentation.%s must be non-empty UTF-8", field.name)
		}
		if utf8.RuneCountInString(field.value) > field.maximum {
			return nil, fmt.Errorf(
				"spec.presentation.%s must contain at most %d Unicode characters",
				field.name, field.maximum,
			)
		}
	}
	return &resolved.WorkflowPresentation{
		DisplayName: source.DisplayName,
		Description: source.Description,
	}, nil
}

func resolveParameters(source *map[string]parameterSlotSource) (map[string]resolved.ParameterSlot, error) {
	if source == nil {
		return nil, fmt.Errorf("spec.parameters is required (use {} for none)")
	}
	result := make(map[string]resolved.ParameterSlot, len(*source))
	for name, slot := range *source {
		if err := resolved.ValidateMapKey("parameter name", name); err != nil {
			return nil, err
		}
		if slot.Required == nil {
			return nil, fmt.Errorf("spec.parameters.%s.required is required", name)
		}
		v := resolved.ParameterSlot{Required: *slot.Required, Description: slot.Description, Enum: slot.Enum, MinLength: slot.MinLength}
		if slot.MaxLength != nil {
			if *slot.MaxLength <= 0 {
				return nil, fmt.Errorf("positive maxLength required")
			}
			v.MaxLength = *slot.MaxLength
		}
		if err := v.Validate(); err != nil {
			return nil, err
		}
		result[name] = v
	}
	return result, nil
}

func resolveArtifactSlots(
	field string,
	source *map[string]artifactSlotSource,
	allowPrimary bool,
) (map[string]resolved.ArtifactSlot, error) {
	if source == nil {
		return nil, fmt.Errorf("%s is required (use {} for none)", field)
	}
	return resolveArtifactSlotMap(field, *source, false, allowPrimary)
}

func resolveArtifactSlotMap(
	field string,
	source map[string]artifactSlotSource,
	allowFrom bool,
	allowPrimary bool,
) (map[string]resolved.ArtifactSlot, error) {
	result := make(map[string]resolved.ArtifactSlot, len(source))
	for name, slot := range source {
		scope := ""
		if slot.SourceScope.Kind != 0 {
			if field != "spec.inputs" || slot.SourceScope.Kind != yaml.ScalarNode || slot.SourceScope.Tag != "!!str" || slot.SourceScope.Value != "user" {
				return nil, fmt.Errorf("sourceScope user is allowed only on Workflow inputs")
			}
			scope = slot.SourceScope.Value
		}
		if err := resolved.ValidateArtifactComponent(field+" slot name", name); err != nil {
			return nil, err
		}
		if slot.Required == nil {
			return nil, fmt.Errorf("%s.%s.required is required", field, name)
		}
		mediaTypes, err := resolved.ValidateMediaTypes(field+"."+name, slot.MediaTypes)
		if err != nil {
			return nil, err
		}
		if slot.From != nil && !allowFrom {
			return nil, fmt.Errorf("%s.%s.from is allowed only for Stage result artifacts", field, name)
		}
		if slot.Primary != nil && !allowPrimary {
			return nil, fmt.Errorf("%s.%s.primary is allowed only for Workflow outputs", field, name)
		}
		var from *resolved.ArtifactBinding
		if slot.From != nil {
			if err := resolved.ValidateArtifactComponent(field+"."+name+".from.namespace", slot.From.Namespace); err != nil {
				return nil, err
			}
			if err := resolved.ValidateArtifactComponent(field+"."+name+".from.name", slot.From.Name); err != nil {
				return nil, err
			}
			if artifactpolicy.IsPurposeReservedNamespace(slot.From.Namespace) ||
				artifactpolicy.IsReservedMemoryBinding(slot.From.Namespace, slot.From.Name) {
				return nil, fmt.Errorf("%s.%s.from identifies a Runtime-reserved binding", field, name)
			}
			from = &resolved.ArtifactBinding{Namespace: slot.From.Namespace, Name: slot.From.Name}
		}
		if slot.MaterialSet.Kind != 0 && (field != "spec.inputs" || slot.MaterialSet.Kind != yaml.ScalarNode || slot.MaterialSet.Tag != "!!bool" || slot.MaterialSet.Value != "true" || scope != "") {
			return nil, fmt.Errorf("materialSet true is allowed only on ordinary Workflow inputs")
		}
		var material *bool
		if marker := slot.ProjectMaterial; marker.Kind != 0 {
			if field != "spec.outputs" || marker.Kind != yaml.ScalarNode || marker.Tag != "!!bool" || (marker.Value != "true" && marker.Value != "false") {
				return nil, fmt.Errorf("%s.%s.projectMaterial must be a boolean on Workflow outputs only", field, name)
			}
			material = new(marker.Value == "true")
		}
		primary := false
		if slot.Primary != nil {
			primary = *slot.Primary
		}
		result[name] = resolved.ArtifactSlot{
			Required: *slot.Required, MediaTypes: mediaTypes, From: from, Primary: primary,
			ProjectMaterial: material, SourceScope: scope, MaterialSet: slot.MaterialSet.Kind != 0,
		}
	}
	return result, nil
}

func (l *loader) resolveStage(
	stageName string,
	source stageSource,
	workflowOutputs map[string]resolved.ArtifactSlot,
	allStages map[string]stageSource,
) (resolved.ResolvedStage, error) {
	if strings.TrimSpace(source.Objective) == "" && (source.Operation == nil || source.Objective != "") {
		return resolved.ResolvedStage{}, fmt.Errorf("objective must not be empty or whitespace-only")
	}
	session, err := resolveWorkerSessionMode(source.Session)
	if err != nil {
		return resolved.ResolvedStage{}, fmt.Errorf("session: %w", err)
	}
	var instructions contracts.ResolvedInstructions
	if source.Operation == nil {
		instructions, err = l.resolveInstructions(source.Instructions)
	} else if source.Instructions != nil {
		return resolved.ResolvedStage{}, fmt.Errorf("Server operation forbids instructions")
	}
	if err != nil {
		return resolved.ResolvedStage{}, workflowField(fmt.Errorf("instructions: %w", err), ".instructions.ref", "Select an installed instructions resource.")
	}
	var planner resolved.Selector
	if source.Operation == nil {
		planner, err = resolved.ParseSelector(source.Planner)
	}
	if err != nil {
		return resolved.ResolvedStage{}, fmt.Errorf("planner: %w", err)
	}
	plannerRef := resolved.PlannerRef{PlannerID: planner.ID, Version: planner.Version}
	if source.Operation == nil && !resolved.KnownPlanner(plannerRef) {
		return resolved.ResolvedStage{}, workflowField(fmt.Errorf("planner selects unknown PlannerFactory %q", planner), ".planner", "Select a supported Planner version.")
	}
	agents := map[string]resolved.ResolvedAgentBinding{}
	if source.Operation == nil || len(source.Agents) != 0 {
		agents, err = l.resolveAgentBindings(source.Agents)
	}
	if err != nil {
		return resolved.ResolvedStage{}, err
	}
	if source.Operation == nil {
		if err := resolved.ValidatePlannerAgents(plannerRef, len(agents)); err != nil {
			return resolved.ResolvedStage{}, workflowField(err, ".agents", "Check the number of Workers supported by the selected Planner.")
		}
	}
	context, err := resolveStageContext(source.Context)
	if err != nil {
		return resolved.ResolvedStage{}, err
	}
	result, err := resolveStageResult(source.Result)
	if err != nil {
		return resolved.ResolvedStage{}, err
	}
	if err := resolved.ValidateStageWorkspace(context, result, agents); err != nil {
		return resolved.ResolvedStage{}, err
	}
	if source.Operation == nil && resolved.PlannerBindsAgentResults(plannerRef) {
		if err := validateStageResultBindings(result, context.Workspace, agents); err != nil {
			return resolved.ResolvedStage{}, err
		}
	}
	mappings, err := resolveWorkflowOutputMappings(stageName, source.WorkflowOutputs, workflowOutputs, result.Artifacts)
	if err != nil {
		return resolved.ResolvedStage{}, err
	}
	transitions, err := l.resolveTransitions(source.On, allStages)
	if err != nil {
		return resolved.ResolvedStage{}, err
	}
	contextManagement, err := l.resolvePlannerContextManagement(
		source.PlannerContextManagement, source.Operation != nil,
	)
	if err != nil {
		return resolved.ResolvedStage{}, workflowField(fmt.Errorf("plannerContextManagement: %w", err), ".plannerContextManagement", "Check the Planner context strategy, instructions and compaction limits.")
	}

	// The decoded source belongs to this load alone and the Snapshot keeps
	// deep copies, so the Stage takes the scan policies without copying them.
	stage := resolved.ResolvedStage{
		ResultGate:               source.ResultGate,
		Operation:                source.Operation,
		Objective:                source.Objective,
		Instructions:             instructions,
		Planner:                  plannerRef,
		PlannerContextManagement: contextManagement,
		ScanPlan:                 source.ScanPlan,
		ScanPreparation:          source.ScanPreparation,
		Session:                  session,
		Agents:                   agents,
		Context:                  context,
		Result:                   result,
		WorkflowOutputs:          mappings,
		On:                       transitions,
	}

	if key := source.SandboxEnvironment; key.Kind != 0 {
		env, ok := l.environments[key.Value]
		if key.Kind != yaml.ScalarNode || key.Tag != "!!str" || !ok {
			return resolved.ResolvedStage{}, fmt.Errorf("sandboxEnvironment requires an installed exact selector")
		}
		stage.SandboxEnvironment = env
	}
	if source.Operation != nil && source.Planner != "" {
		return resolved.ResolvedStage{}, fmt.Errorf("Stage must select exactly one of planner or operation")
	}
	if stage.Operation != nil && stage.Objective == "" {
		stage.Objective = stage.Operation.Ref
	}
	if err := resolved.ValidateStageExecutor(stage); err != nil {
		return resolved.ResolvedStage{}, err
	}
	if err := resolved.ValidateScanPlanStage(stage); err != nil {
		return resolved.ResolvedStage{}, err
	}
	return stage, nil
}

func resolveWorkerSessionMode(source yaml.Node) (contracts.WorkerSessionMode, error) {
	if source.Kind == 0 {
		return contracts.WorkerSessionIsolated, nil
	}
	if source.Kind != yaml.ScalarNode || source.ShortTag() != "!!str" {
		return "", fmt.Errorf("must be isolated or shared")
	}
	mode := contracts.WorkerSessionMode(source.Value)
	if err := mode.Validate(); err != nil {
		return "", fmt.Errorf("must be isolated or shared")
	}
	return mode, nil
}

func (l *loader) resolveAgentBindings(source map[string]agentBindingSource) (map[string]resolved.ResolvedAgentBinding, error) {
	if len(source) == 0 {
		return nil, fmt.Errorf("agents must be a non-empty mapping")
	}
	result := make(map[string]resolved.ResolvedAgentBinding, len(source))
	for logicalName, binding := range source {
		if err := resolved.ValidateWorkflowName("logical Agent name", logicalName); err != nil {
			return nil, err
		}
		selector, err := resolved.ParseSelector(binding.Template)
		if err != nil {
			return nil, fmt.Errorf("agents.%s.template: %w", logicalName, err)
		}
		template, ok := l.templates[selector.String()]
		if !ok {
			return nil, workflowField(fmt.Errorf("agents.%s.template selects unknown AgentTemplate %q", logicalName, selector), ".agents."+logicalName+".template", "Select an installed AgentTemplate version.")
		}
		namespace := logicalName
		if binding.Namespace != nil {
			namespace = *binding.Namespace
		}
		if err := resolved.ValidateArtifactComponent("agents."+logicalName+".namespace", namespace); err != nil {
			return nil, err
		}
		if artifactpolicy.IsPurposeReservedNamespace(namespace) {
			return nil, fmt.Errorf("agents.%s.namespace %q is reserved", logicalName, namespace)
		}
		contextManagement, err := l.resolveContextManagement(binding.ContextManagement)
		if err != nil {
			return nil, workflowField(fmt.Errorf("agents.%s.contextManagement: %w", logicalName, err), ".agents."+logicalName+".contextManagement", "Check the Worker context strategy, instructions and compaction limits.")
		}
		var memoryNamespace *string
		if node := binding.MemoryNamespace; node.Kind != 0 {
			if node.Kind != yaml.ScalarNode || node.ShortTag() != "!!str" {
				return nil, workflowField(fmt.Errorf("agents.%s.memoryNamespace must be a string", logicalName), ".agents."+logicalName+".memoryNamespace", "Use a non-reserved namespace string or omit the field.")
			}
			memoryNamespace = &node.Value
			if err := template.ValidateMemoryNamespace(memoryNamespace); err != nil {
				return nil, workflowField(fmt.Errorf("agents.%s: %w", logicalName, err), ".agents."+logicalName+".memoryNamespace", "Check the namespace and the template's memory-tools@1 selection.")
			}
		}
		result[logicalName] = resolved.ResolvedAgentBinding{
			MemoryNamespace:   memoryNamespace,
			Template:          template.Clone(),
			Namespace:         namespace,
			ContextManagement: contextManagement,
		}
	}
	return result, nil
}

func resolveStageContext(source *stageContextSource) (resolved.StageContext, error) {
	result := resolved.StageContext{Artifacts: make(map[string]resolved.ContextArtifact)}
	if source == nil {
		return result, nil
	}
	if source.Artifacts == nil {
		return resolved.StageContext{}, fmt.Errorf("context.artifacts is required when context is present")
	}
	for localName, artifact := range *source.Artifacts {
		if artifact.Repeat.Kind != 0 {
			return resolved.StageContext{}, fmt.Errorf("context.artifacts.%s.repeat is allowed only inside a declared repeat", localName)
		}
		if err := resolved.ValidateMapKey("context artifact name", localName); err != nil {
			return resolved.StageContext{}, err
		}
		if err := resolved.ValidateArtifactComponent("context.artifacts."+localName+".namespace", artifact.Namespace); err != nil {
			return resolved.StageContext{}, err
		}
		if err := resolved.ValidateArtifactComponent("context.artifacts."+localName+".name", artifact.Name); err != nil {
			return resolved.StageContext{}, err
		}
		if artifactpolicy.IsReservedMemoryBinding(artifact.Namespace, artifact.Name) {
			return resolved.StageContext{}, fmt.Errorf(
				"context.artifacts.%s identifies a reserved Memory binding", localName,
			)
		}
		if artifact.Required == nil {
			return resolved.StageContext{}, fmt.Errorf("context.artifacts.%s.required is required", localName)
		}
		result.Artifacts[localName] = resolved.ContextArtifact{
			Namespace: artifact.Namespace,
			Name:      artifact.Name,
			Required:  *artifact.Required,
		}
	}
	workspace, err := resolveWorkspaceContext(source.Workspace, result.Artifacts)
	if err != nil {
		return resolved.StageContext{}, err
	}
	if source.Documents != nil && len(source.Documents) != 1 {
		return resolved.StageContext{}, fmt.Errorf("context.documents requires one document")
	}
	result.Documents = source.Documents
	result.Workspace = workspace
	return result, nil
}

func resolveWorkspaceContext(
	source *workspaceContextSource,
	artifacts map[string]resolved.ContextArtifact,
) (*resolved.WorkspaceContext, error) {
	if source == nil {
		return nil, nil
	}
	mode := contracts.WorkspaceMode(source.Mode)
	if err := mode.Validate(); err != nil {
		return nil, fmt.Errorf("context.workspace.mode must be direct or overlay")
	}
	if len(source.Sources) == 0 && source.Files == nil && source.Sets == nil || len(source.Sources) > 32 {
		return nil, fmt.Errorf("context.workspace requires a source, file or set and supports at most 32 sources")
	}
	result := &resolved.WorkspaceContext{Mode: mode, Sources: make([]resolved.WorkspaceSource, len(source.Sources))}
	if source.Files != nil && (len(source.Files) == 0 || len(source.Files) > contracts.MaxWorkspaceFiles) {
		return nil, fmt.Errorf("context.workspace.files requires 1 through %d files", contracts.MaxWorkspaceFiles)
	}
	for _, file := range source.Files {
		result.Files = append(result.Files, resolved.WorkspaceFile(file))
	}
	if source.Sets != nil && (len(source.Sets) == 0 || len(source.Sets) > contracts.MaxSelectedMaterials) {
		return nil, fmt.Errorf("invalid number of workspace sets")
	}
	for _, set := range source.Sets {
		result.Sets = append(result.Sets, resolved.WorkspaceSource{Artifact: set.Artifact, Target: set.Target})
	}
	for index, candidate := range source.Sources {
		if err := resolved.ValidateMapKey("context.workspace.sources artifact alias", candidate.Artifact); err != nil {
			return nil, err
		}
		_, exists := artifacts[candidate.Artifact]
		if !exists {
			return nil, fmt.Errorf("context.workspace.sources[%d].artifact names unknown context artifact %q", index, candidate.Artifact)
		}
		if err := validateWorkspaceTarget(candidate.Target); err != nil {
			return nil, fmt.Errorf("context.workspace.sources[%d].target: %w", index, err)
		}
		result.Sources[index] = resolved.WorkspaceSource{Artifact: candidate.Artifact, Target: candidate.Target}
	}
	for index, candidate := range result.Sources {
		for otherIndex, other := range result.Sources {
			if index == otherIndex {
				continue
			}
			if candidate.Target == other.Target || candidate.Target == "" || strings.HasPrefix(other.Target, candidate.Target+"/") {
				return nil, fmt.Errorf("context.workspace source targets must be unique and non-overlapping")
			}
		}
	}
	if source.State != nil {
		if err := resolved.ValidateMapKey("context.workspace.state.artifact", source.State.Artifact); err != nil {
			return nil, err
		}
		if _, exists := artifacts[source.State.Artifact]; !exists {
			return nil, fmt.Errorf("context.workspace.state.artifact names unknown context artifact %q", source.State.Artifact)
		}
		result.State = &resolved.WorkspaceStateInput{Artifact: source.State.Artifact}
	}
	if source.Export != nil {
		if mode != contracts.WorkspaceModeOverlay {
			return nil, fmt.Errorf("context.workspace.export requires overlay mode")
		}
		if err := resolved.ValidateMapKey("context.workspace.export.state", source.Export.State); err != nil {
			return nil, err
		}
		if err := resolved.ValidateMapKey("context.workspace.export.diff", source.Export.Diff); err != nil {
			return nil, err
		}
		if source.Export.State == source.Export.Diff {
			return nil, fmt.Errorf("context.workspace export slots must be distinct")
		}
		result.Export = &resolved.WorkspaceExport{State: source.Export.State, Diff: source.Export.Diff}
	}
	if !result.AllowsOptionalSource() {
		for index, candidate := range result.Sources {
			if !artifacts[candidate.Artifact].Required {
				return nil, fmt.Errorf("context.workspace.sources[%d].artifact must name a required context artifact", index)
			}
		}
	}
	return result, nil
}

// validateWorkspaceTarget accepts "" (the workspace root) or a relative
// directory of the workspace target grammar (WSP-R13) that allocation
// validation applies again.
func validateWorkspaceTarget(value string) error {
	if value == "" {
		return nil
	}
	if problem := contracts.RelativePathProblem(
		value, contracts.MaxWorkspaceTargetBytes, contracts.MaxWorkspaceTargetComponents,
	); problem != "" {
		return errors.New(problem)
	}
	return nil
}

func resolveStageResult(source *stageResultSource) (resolved.StageResultContract, error) {
	result := resolved.StageResultContract{Artifacts: make(map[string]resolved.ArtifactSlot)}
	if source == nil {
		return result, nil
	}
	if source.Artifacts == nil {
		return resolved.StageResultContract{}, fmt.Errorf("result.artifacts is required when result is present")
	}
	artifacts, err := resolveArtifactSlotMap("result.artifacts", *source.Artifacts, true, false)
	if err != nil {
		return resolved.StageResultContract{}, err
	}
	result.Artifacts = artifacts
	return result, nil
}

func validateStageResultBindings(
	result resolved.StageResultContract,
	workspace *resolved.WorkspaceContext,
	agents map[string]resolved.ResolvedAgentBinding,
) error {
	exports := map[string]struct{}{}
	if workspace != nil && workspace.Export != nil {
		exports[workspace.Export.State] = struct{}{}
		exports[workspace.Export.Diff] = struct{}{}
	}
	namespaces := make(map[string]struct{}, len(agents))
	for _, agent := range agents {
		namespaces[agent.Namespace] = struct{}{}
	}
	for name, slot := range result.Artifacts {
		if _, runtimeOwned := exports[name]; runtimeOwned {
			if slot.From != nil {
				return fmt.Errorf("result.artifacts.%s.from must be omitted for Runtime-owned workspace export", name)
			}
			continue
		}
		if slot.From == nil {
			return fmt.Errorf("result.artifacts.%s.from is required", name)
		}
		if _, assigned := namespaces[slot.From.Namespace]; !assigned {
			return fmt.Errorf(
				"result.artifacts.%s.from.namespace %q is not assigned to a Stage Agent",
				name,
				slot.From.Namespace,
			)
		}
	}
	return nil
}

func resolveWorkflowOutputMappings(
	stageName string,
	source map[string]string,
	workflowOutputs map[string]resolved.ArtifactSlot,
	stageResults map[string]resolved.ArtifactSlot,
) (map[string]string, error) {
	result := make(map[string]string, len(source))
	for outputName, resultName := range source {
		outputSlot, ok := workflowOutputs[outputName]
		if !ok {
			return nil, fmt.Errorf("workflowOutputs key %q is not a declared Workflow output", outputName)
		}
		resultSlot, ok := stageResults[resultName]
		if !ok {
			return nil, fmt.Errorf("workflowOutputs.%s value %q is not a result artifact of Stage %q", outputName, resultName, stageName)
		}
		if !resolved.MediaTypesIntersect(outputSlot.MediaTypes, resultSlot.MediaTypes) {
			return nil, fmt.Errorf("workflowOutputs.%s maps incompatible result and output media types", outputName)
		}
		result[outputName] = resultName
	}
	return result, nil
}

func (l *loader) resolveTransitions(source *stageTransitionsSource, stages map[string]stageSource) (resolved.StageTransitions, error) {
	if source == nil || source.Succeeded == nil || source.Failed == nil || source.Interrupted == nil {
		return resolved.StageTransitions{}, fmt.Errorf("on must contain succeeded, failed, and interrupted")
	}
	succeeded, err := l.resolveTransitionAction("on.succeeded", source.Succeeded, stages, map[resolved.TransitionKind]bool{
		resolved.TransitionNext: true, resolved.TransitionSucceed: true, resolved.TransitionFail: true,
	})
	if err != nil {
		return resolved.StageTransitions{}, err
	}
	failed, err := l.resolveTransitionAction("on.failed", source.Failed, stages, map[resolved.TransitionKind]bool{
		resolved.TransitionNext: true, resolved.TransitionRetry: true, resolved.TransitionEscalate: true, resolved.TransitionFail: true,
	})
	if err != nil {
		return resolved.StageTransitions{}, err
	}
	interrupted, err := l.resolveTransitionAction("on.interrupted", source.Interrupted, stages, map[resolved.TransitionKind]bool{
		resolved.TransitionNext: true, resolved.TransitionRetry: true, resolved.TransitionEscalate: true, resolved.TransitionFail: true,
	})
	if err != nil {
		return resolved.StageTransitions{}, err
	}
	result := resolved.StageTransitions{Succeeded: succeeded, Failed: failed, Interrupted: interrupted}
	if source.conflictPresent && source.Conflict == nil {
		return resolved.StageTransitions{}, fmt.Errorf("on.conflict must not be null")
	}
	if source.Conflict != nil {
		action, err := l.resolveTransitionAction("on.conflict", source.Conflict, stages, map[resolved.TransitionKind]bool{
			resolved.TransitionNext: true, resolved.TransitionFail: true,
		})
		if err != nil {
			return resolved.StageTransitions{}, err
		}
		result.Conflict = &action
	}
	if source.summarizedPresent && source.Summarized == nil {
		return resolved.StageTransitions{}, fmt.Errorf("on.summarized must not be null")
	}
	if source.Summarized != nil {
		action, err := l.resolveTransitionAction("on.summarized", source.Summarized, stages, map[resolved.TransitionKind]bool{
			resolved.TransitionEscalate: true,
		})
		if err != nil {
			return resolved.StageTransitions{}, err
		}
		result.Summarized = &action
	}
	return result, nil
}

func (l *loader) resolveTransitionAction(
	field string,
	source *transitionActionSource,
	stages map[string]stageSource,
	allowed map[resolved.TransitionKind]bool,
) (resolved.TransitionAction, error) {
	if source == nil {
		return resolved.TransitionAction{}, fmt.Errorf("%s is required", field)
	}
	count := 0
	if source.Next != nil {
		count++
	}
	if source.Retry != nil {
		count++
	}
	if source.Escalate != nil {
		count++
	}
	if source.Succeed != nil {
		count++
	}
	if source.Fail != nil {
		count++
	}
	if count != 1 {
		return resolved.TransitionAction{}, fmt.Errorf("%s must select exactly one of next, retry, escalate, succeed, or fail", field)
	}

	var action resolved.TransitionAction
	switch {
	case source.Next != nil:
		action = resolved.TransitionAction{Kind: resolved.TransitionNext, NextStage: *source.Next}
		if err := resolved.ValidateWorkflowName(field+".next", action.NextStage); err != nil {
			return resolved.TransitionAction{}, err
		}
		if _, ok := stages[action.NextStage]; !ok {
			return resolved.TransitionAction{}, fmt.Errorf("%s.next names unknown Stage %q", field, action.NextStage)
		}
	case source.Retry != nil:
		if source.Retry.MaxAttempts < 2 {
			return resolved.TransitionAction{}, fmt.Errorf("%s.retry.maxAttempts must be at least 2", field)
		}
		then, err := l.resolveTransitionAction(field+".retry.then", source.Retry.Then, stages, map[resolved.TransitionKind]bool{
			resolved.TransitionNext: true, resolved.TransitionFail: true,
		})
		if err != nil {
			return resolved.TransitionAction{}, err
		}
		action = resolved.TransitionAction{Kind: resolved.TransitionRetry, Retry: &resolved.RetryTransition{MaxAttempts: source.Retry.MaxAttempts, Then: then}}
	case source.Escalate != nil:
		if source.Escalate.MaxAttempts < 1 {
			return resolved.TransitionAction{}, fmt.Errorf("%s.escalate.maxAttempts must be at least 1", field)
		}
		plannerRef, deadlineSeconds, err := resolveEscalationPlanner(field, source.Escalate)
		if err != nil {
			return resolved.TransitionAction{}, err
		}
		if plannerRef == nil && source.Escalate.PlannerContextManagement.Kind != 0 {
			return resolved.TransitionAction{}, fmt.Errorf("%s: plannerContextManagement requires on.summarized Planner continuation", field)
		}
		plannerContext, err := l.resolvePlannerContextManagement(source.Escalate.PlannerContextManagement, false)
		if err != nil {
			return resolved.TransitionAction{}, fmt.Errorf("%s.escalate.plannerContextManagement: %w", field, err)
		}
		executionConfig, err := l.resolveEscalationExecutionConfig(
			field+".escalate.executionConfig", source.Escalate.ExecutionConfig,
		)
		if err != nil {
			return resolved.TransitionAction{}, err
		}
		var then resolved.TransitionAction
		if plannerRef == nil {
			then, err = l.resolveTransitionAction(
				field+".escalate.then", source.Escalate.Then, stages,
				map[resolved.TransitionKind]bool{resolved.TransitionNext: true, resolved.TransitionFail: true},
			)
			if err != nil {
				return resolved.TransitionAction{}, err
			}
		}
		action = resolved.TransitionAction{
			Kind: resolved.TransitionEscalate,
			Escalate: &resolved.EscalateTransition{
				PlannerContextManagement: plannerContext,
				MaxAttempts:              source.Escalate.MaxAttempts,
				Planner:                  plannerRef,
				DeadlineSeconds:          deadlineSeconds,
				ExecutionConfig:          executionConfig,
				Then:                     then,
			},
		}
	case source.Succeed != nil:
		action = resolved.TransitionAction{Kind: resolved.TransitionSucceed}
	case source.Fail != nil:
		action = resolved.TransitionAction{Kind: resolved.TransitionFail}
	}
	if !allowed[action.Kind] {
		return resolved.TransitionAction{}, fmt.Errorf("%s action %q is not allowed", field, action.Kind)
	}
	return action, nil
}

func (l *loader) resolveEscalationExecutionConfig(
	field string,
	source *escalationExecutionConfigSource,
) (resolved.ResolvedEscalationExecutionConfig, error) {
	if source == nil {
		return resolved.ResolvedEscalationExecutionConfig{}, fmt.Errorf("%s is required", field)
	}
	patch, err := stageExecutionConfigPatchFromEscalationSource(source, field)
	if err != nil {
		return resolved.ResolvedEscalationExecutionConfig{}, err
	}
	override, err := l.resolveStageExecutionConfigOverride(patch)
	if err != nil {
		return resolved.ResolvedEscalationExecutionConfig{}, fmt.Errorf("%s: %w", field, err)
	}
	return resolved.ResolvedEscalationExecutionConfig{Override: override}, nil
}

// Decode typed nodes before applying defaults. YAML null and fractional
// amounts must never silently become a zero share or acquire a purpose.
func resolveTokenGrant(node yaml.Node) (*resolved.TokenGrant, error) {
	var raw struct {
		Planner      yaml.Node            `yaml:"planner"`
		Agents       map[string]yaml.Node `yaml:"agents"`
		Verification yaml.Node            `yaml:"verification"`
	}
	if err := node.Load(&raw, yaml.WithKnownFields(), yaml.WithUniqueKeys()); err != nil {
		return nil, err
	}
	g := &resolved.TokenGrant{Agents: make(map[string]int64, len(raw.Agents))}
	if raw.Agents == nil || raw.Planner.ShortTag() != "!!int" || raw.Planner.Decode(&g.Planner) != nil {
		return nil, fmt.Errorf("planner integer and agents mapping required")
	}
	if raw.Verification.Kind != 0 && (raw.Verification.ShortTag() != "!!bool" || raw.Verification.Decode(&g.Verification) != nil) {
		return nil, fmt.Errorf("verification must be a boolean")
	}
	for name, value := range raw.Agents {
		var n int64
		if value.ShortTag() != "!!int" || value.Decode(&n) != nil {
			return nil, fmt.Errorf("agent %q requires an integer", name)
		}
		g.Agents[name] = n
	}
	return g, nil
}
