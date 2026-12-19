package resolved

import "github.com/grauwolf32/contractor/internal/contracts"

// LaneClass is the Scheduler lane pool that progresses a StageExecution
// (SCH-R175): `tool` for a Stage that calls no model, `model` for every other
// Stage. It is derived from the pinned Stage spec, never from labels or
// Workflow names.
type LaneClass string

const (
	LaneClassModel LaneClass = "model"
	LaneClassTool  LaneClass = "tool"
)

// LaneClasses lists every lane class in the order the Scheduler starts its
// pools.
var LaneClasses = []LaneClass{LaneClassModel, LaneClassTool}

// Valid reports whether c is a known lane class.
func (c LaneClass) Valid() bool {
	return c == LaneClassModel || c == LaneClassTool
}

// StageLaneClass is the one definition of a Stage's lane class: `tool` when
// its Planner is model-free and every Worker it binds is a tool Worker.
// Retries and escalations change only model selections, never the Planner or
// the Worker templates, so every attempt of a Stage has the same class.
func StageLaneClass(stage ResolvedStage) LaneClass {
	if IsModelFreeStage(stage) && StageToolWorkersOnly(stage) {
		return LaneClassTool
	}
	return LaneClassModel
}

// EntryLaneClass is the lane class of workflow's first StageExecution, which
// a new Run carries until the Scheduler creates that StageExecution.
func EntryLaneClass(workflow ResolvedWorkflow) LaneClass {
	return StageLaneClass(workflow.Stages[workflow.EntryStage])
}

// WorkflowLaneClass is the class an Audit counts a child Run of workflow
// against (AUX-R3): `tool` when every Stage of workflow is `tool`, otherwise
// `model`, so a Workflow that scans and then calls a model counts as `model`.
func WorkflowLaneClass(workflow ResolvedWorkflow) LaneClass {
	for _, stage := range workflow.Stages {
		if StageLaneClass(stage) != LaneClassTool {
			return LaneClassModel
		}
	}
	return LaneClassTool
}

// StageToolWorkersOnly reports whether every Worker bound in stage is a tool
// Worker, which calls no model.
func StageToolWorkersOnly(stage ResolvedStage) bool {
	for _, binding := range stage.Agents {
		if !binding.Template.IsToolWorker() {
			return false
		}
	}
	return true
}

// RuntimeRequirements is the union needed by every Worker in one Run snapshot.
// It carries no material, implementation identity or remote availability claim.
type RuntimeRequirements struct {
	ModelFree bool
	MCP       bool
}

// TemplateUsesMCP identifies only an eligible ordinary ADK selection, before
// any MCP material or endpoint is requested for this consumer.
func TemplateUsesMCP(template contracts.ResolvedAgentTemplate) bool {
	if template.Runtime.RuntimeID != "adk" || template.Runtime.Version != "1" {
		return false
	}
	for _, selection := range template.Toolsets {
		if selection.Ref.ToolsetID == "mcp" && selection.Ref.Version == "1" && contracts.ValidateMCPToolSelection(selection) == nil {
			return true
		}
	}
	return false
}

// WorkflowRuntimeRequirements visits every Stage binding once, including
// inlined call closures and later Stages that have not executed yet.
func WorkflowRuntimeRequirements(workflow ResolvedWorkflow) RuntimeRequirements {
	result := RuntimeRequirements{ModelFree: true}
	for _, stage := range workflow.Stages {
		for _, binding := range stage.Agents {
			result.ModelFree = result.ModelFree && binding.Template.IsToolWorker()
			result.MCP = result.MCP || TemplateUsesMCP(binding.Template)
		}
	}
	return result
}
