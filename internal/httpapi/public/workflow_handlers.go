package public

import (
	"context"
	"fmt"
	"net/http"
	"sort"

	"github.com/grauwolf32/contractor/internal/config"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/controlplane"
	"github.com/grauwolf32/contractor/internal/helpers/pagelimit"
	"github.com/grauwolf32/contractor/internal/runstore"
)

const workflowPageCursorKind = "workflows"
const maximumMCPConsumerPreview = 32

// CatalogReader is the atomically swappable read view of published
// configuration. Both a bootstrap Snapshot and the managed configuration
// Manager implement it.
type CatalogReader interface {
	ValidateWorkflowDraft(string) (*config.WorkflowDraftIssue, error)
	WorkflowDiscovery() (config.WorkflowDiscovery, error)
	Workflow(string) (resolved.ResolvedWorkflow, error)
	ConfigurationDiscovery(config.ConfigurationKind) (config.ConfigurationDiscovery, error)
	Configuration(config.ConfigurationKind, string) (config.ConfigurationResource, error)
	AgentInstructions(string) (config.AgentInstructions, error)
	AgentTemplateWorkflowBindings(string) (config.AgentTemplateWorkflowBindings, error)
}

type ConfigurationPublisher interface {
	Publish(context.Context, config.PublicationRequest) (config.PublicationResult, error)
}

// CatalogDependencies serve Workflow and configuration discovery and
// managed configuration publication.
type CatalogDependencies struct {
	Config                 CatalogReader
	ConfigurationPublisher ConfigurationPublisher
	OperationsInvalidator  OperationsInvalidator
}

type catalogHandlers struct {
	CatalogDependencies
	cursors pageCursors
}

func (h *catalogHandlers) listWorkflows(w http.ResponseWriter, r *http.Request) error {
	values, limit, encodedCursor, err := pageQuery(r.URL.RawQuery, "q", "name")
	if err != nil {
		return err
	}
	_, namePresent := values["name"]
	query, err := parseCatalogQuery(values.Get("q"), values.Get("name"), namePresent)
	if err != nil {
		return err
	}
	// The snapshot fingerprinted its Workflows once; a page copies only the
	// Workflows it returns (CAT-R67).
	discovery, err := h.Config.WorkflowDiscovery()
	if err != nil {
		return err
	}
	cursorKind := catalogPageCursorKind(workflowPageCursorKind, query, discovery.SourceFingerprint)
	cursor, err := h.cursors.decodePageCursor(encodedCursor, cursorKind, 1)
	if err != nil {
		return err
	}
	after := ""
	if len(cursor) != 0 {
		after = cursor[0]
	}

	workflows := discovery.Page(after, pagelimit.FetchRows(limit), func(
		ref resolved.WorkflowRef, presentation resolved.WorkflowPresentation,
	) bool {
		return catalogMatches(query, ref.Name, ref.Version, presentation.DisplayName, presentation.Description)
	})
	items := make([]workflowSummaryResponse, 0, len(workflows))
	for _, workflow := range workflows {
		items = append(items, workflowSummaryReadModel(workflow))
	}
	items, page, err := paginate(h.cursors, items, limit, cursorKind, func(last workflowSummaryResponse) []string {
		return []string{last.Ref.Name + "@" + last.Ref.Version}
	})
	if err != nil {
		return err
	}
	writeJSON(w, http.StatusOK, workflowPageResponse{Items: items, Page: page})
	return nil
}

func (h *catalogHandlers) getWorkflow(w http.ResponseWriter, r *http.Request) error {
	if _, err := exactQuery(r.URL.RawQuery); err != nil {
		return err
	}
	selector := r.PathValue("name") + "@" + r.PathValue("version")
	if _, err := resolved.ParseSelector(selector); err != nil {
		return fmt.Errorf("%w: invalid Workflow selector", errInvalidRequest)
	}
	workflow, err := h.Config.Workflow(selector)
	if err != nil {
		return fmt.Errorf("%w: Workflow was not found", runstore.ErrNotFound)
	}
	writeJSON(w, http.StatusOK, workflowResourceReadModel(workflow))
	return nil
}

func workflowSummaryReadModel(workflow resolved.ResolvedWorkflow) workflowSummaryResponse {
	return workflowSummaryResponse{
		Description:         workflow.Description,
		TokenBudget:         workflow.TokenBudget,
		StageTimeoutSeconds: workflow.StageTimeoutSeconds,
		MaxSubtasks:         workflow.MaxSubtasks,
		Ref:                 workflow.Ref, Presentation: workflow.Presentation, EntryStage: workflow.EntryStage,
		Parameters: workflow.Parameters, Inputs: workflow.Inputs, Outputs: workflow.Outputs,
	}
}

func workflowResourceReadModel(workflow resolved.ResolvedWorkflow) workflowResourceResponse {
	result := workflowResourceResponse{
		workflowSummaryResponse: workflowSummaryReadModel(workflow),
		Stages:                  make(map[string]workflowStageResponse, len(workflow.Stages)),
		MCPRequirements:         workflowMCPRequirementsResponse{Consumers: []workflowMCPConsumerResponse{}},
	}
	stageNames := make([]string, 0, len(workflow.Stages))
	for name := range workflow.Stages {
		stageNames = append(stageNames, name)
	}
	sort.Strings(stageNames)
	for _, name := range stageNames {
		stage := workflow.Stages[name]
		agents := make(map[string]workflowAgentBindingResponse, len(stage.Agents))
		agentNames := make([]string, 0, len(stage.Agents))
		for agent := range stage.Agents {
			agentNames = append(agentNames, agent)
		}
		sort.Strings(agentNames)
		for _, logicalName := range agentNames {
			binding := stage.Agents[logicalName]
			if resolved.TemplateUsesMCP(binding.Template) {
				result.MCPRequirements.Required = true
				result.MCPRequirements.TotalConsumers++
				if len(result.MCPRequirements.Consumers) < maximumMCPConsumerPreview {
					for _, selection := range binding.Template.Toolsets {
						if selection.Ref.ToolsetID == "mcp" && selection.Ref.Version == "1" {
							tools := append([]string{}, selection.Tools...)
							result.MCPRequirements.Consumers = append(result.MCPRequirements.Consumers,
								workflowMCPConsumerResponse{Stage: name, LogicalAgent: logicalName, Tools: tools})
						}
					}
				} else {
					result.MCPRequirements.Truncated = true
				}
			}
			agents[logicalName] = workflowAgentBindingResponse{
				Template: binding.Template.Ref, Namespace: binding.Namespace, MemoryNamespace: binding.MemoryNamespace,
				Skills: append(
					[]contracts.ArtifactRef{}, binding.Template.Skills...,
				),
				ContextManagement: newWorkflowContextManagementResponse(binding.ContextManagement),
			}
		}
		result.Stages[name] = workflowStageResponse{
			CheckBeforeNext:     stage.CheckBeforeNext,
			TokenGrant:          stage.TokenGrant,
			ActionGate:          publicActionGate(stage.ActionGate),
			ResultGate:          stage.ResultGate,
			StageTimeoutSeconds: stage.StageTimeoutSeconds,
			Objective:           stage.Objective,
			Instructions: instructionsRefResponse{
				Ref: stage.Instructions.Ref, Digest: stage.Instructions.Digest,
			},
			Planner: stage.Planner, Operation: stage.Operation, Session: stage.Session, Agents: agents,
			PlannerContextManagement: plannerContextManagementReadModel(stage),
			ExecutionConfig:          resolvedStageExecutionConfigReadModel(stage.ExecutionConfig),
			ContextArtifacts:         stage.Context.Artifacts,
			ResultArtifacts:          stage.Result.Artifacts,
			WorkflowOutputs:          stage.WorkflowOutputs,
			On: workflowTransitionsResponse{
				Succeeded:   workflowTransitionReadModel(stage.On.Succeeded),
				Failed:      workflowTransitionReadModel(stage.On.Failed),
				Interrupted: workflowTransitionReadModel(stage.On.Interrupted),
			},
		}
		if stage.On.Conflict != nil {
			response := result.Stages[name]
			action := workflowTransitionReadModel(*stage.On.Conflict)
			response.On.Conflict = &action
			result.Stages[name] = response
		}
		if stage.On.Summarized != nil {
			response := result.Stages[name]
			action := workflowTransitionReadModel(*stage.On.Summarized)
			response.On.Summarized = &action
			result.Stages[name] = response
		}
	}
	return result
}

func resolvedStageExecutionConfigReadModel(
	selection resolved.ResolvedStageExecutionConfig,
) resolvedStageExecutionConfigResponse {
	result := resolvedStageExecutionConfigResponse{
		Agents: make(map[string]consumerExecutionConfigRefsResponse, len(selection.Agents)),
	}
	if selection.Planner != nil {
		planner := consumerExecutionConfigRefs(*selection.Planner)
		result.Planner = &planner
	}
	for name, agent := range selection.Agents {
		result.Agents[name] = consumerExecutionConfigRefs(agent)
	}
	return result
}

func workflowTransitionReadModel(action resolved.TransitionAction) workflowTransitionResponse {
	result := workflowTransitionResponse{Kind: action.Kind, NextStage: action.NextStage}
	if action.Retry != nil {
		result.MaxAttempts = action.Retry.MaxAttempts
		then := workflowTransitionReadModel(action.Retry.Then)
		result.Then = &then
	}
	if action.Escalate != nil {
		result.MaxAttempts = action.Escalate.MaxAttempts
		result.Planner = action.Escalate.Planner
		if action.Escalate.PlannerContextManagement != nil {
			result.PlannerContextManagement = plannerContextManagementReadModel(resolved.ResolvedStage{
				PlannerContextManagement: action.Escalate.PlannerContextManagement,
			})
		}
		result.DeadlineSeconds = action.Escalate.DeadlineSeconds
		result.ExecutionConfig = &workflowEscalationConfigResponse{
			Effective: resolvedStageExecutionConfigReadModel(
				action.Escalate.ExecutionConfig.Effective,
			),
		}
		then := workflowTransitionReadModel(action.Escalate.Then)
		if action.Escalate.Planner == nil {
			result.Then = &then
		}
	}
	return result
}

func (h *catalogHandlers) publishWorkflow(w http.ResponseWriter, r *http.Request) error {
	if err := requireJSONMediaType(r); err != nil {
		return err
	}
	if _, err := exactQuery(r.URL.RawQuery); err != nil {
		return err
	}
	key, err := requireIdempotencyKey(r)
	if err != nil {
		return err
	}
	var request struct {
		ManifestYAML string `json:"manifestYaml"`
	}
	if err := decodeJSON(w, r, &request); err != nil {
		return err
	}
	result, err := h.ConfigurationPublisher.Publish(r.Context(), config.PublicationRequest{
		Kind: config.ConfigurationKind("workflows"), ManifestYAML: request.ManifestYAML,
		IdempotencyKey: key,
	})
	if err != nil {
		return err
	}
	if !result.Replayed {
		if err := h.OperationsInvalidator.InvalidateOperations(controlplane.OperationsConfiguration, ""); err != nil {
			return err
		}
	} else {
		w.Header().Set("Idempotency-Replayed", "true")
	}
	writeJSON(w, http.StatusCreated, workflowResourceReadModel(result.Resource.Body.(resolved.ResolvedWorkflow)))
	return nil
}

// Keep private source bindings (including literals) inside the Run closure.
func publicActionGate(g *resolved.ActionGate) *resolved.ActionGate {
	if g == nil {
		return nil
	}
	out := &resolved.ActionGate{AskHuman: g.AskHuman, Artifact: g.Artifact, Field: g.Field, Choices: make(map[string]resolved.ActionTarget, len(g.Choices))}
	for k, t := range g.Choices {
		t.Parameters = nil
		out.Choices[k] = t
	}
	return out
}
