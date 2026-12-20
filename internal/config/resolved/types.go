package resolved

import (
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/llmgateway"
	"github.com/grauwolf32/contractor/internal/contracts/scan"
)

// WorkflowRef identifies one exact Workflow configuration document.
type WorkflowRef struct {
	Name    string `json:"name"`
	Version string `json:"version"`
}

// WorkflowPresentation is optional, authored Catalog metadata. It is part of
// the immutable resolved Workflow snapshot but has no execution semantics.
type WorkflowPresentation struct {
	DisplayName string `json:"displayName"`
	Description string `json:"description"`
}

// PlannerRef identifies one registered PlannerFactory implementation.
type PlannerRef struct {
	PlannerID string `json:"plannerId"`
	Version   string `json:"version"`
}

// Selector returns the exact <id>@<version> selector of r, the form the
// descriptor registry keys and the Planner selector constants use.
func (r PlannerRef) Selector() string {
	return r.PlannerID + "@" + r.Version
}

// ParameterSlot permits an omitted description in an ordinary Workflow.
// Conversion to ActionParameter keeps constraints identical while the wire
// projection requires a description for every field offered to a Worker.
type ParameterSlot struct {
	Required    bool     `json:"required" strictjson:"required"`
	Description string   `json:"description,omitempty"`
	MinLength   int      `json:"minLength,omitempty"`
	MaxLength   int      `json:"maxLength,omitempty"`
	Enum        []string `json:"enum,omitempty"`
}

func (p ParameterSlot) Validate() error {
	return contracts.ActionParameter(p).Validate(false)
}

func (p ParameterSlot) Accepts(v string) bool {
	return contracts.ActionParameter(p).Accepts(v)
}

// ArtifactBinding identifies one versionless RunScope binding selected by
// trusted Workflow configuration.
type ArtifactBinding struct {
	Namespace string `json:"namespace"`
	Name      string `json:"name"`
}

// ArtifactSlot declares one versioned artifact input, output, or Stage result.
// From is present only on Stage result slots and lets Runtime map trusted tool
// observations to a result name without asking the Worker model to serialize
// Contractor transport data.
type ArtifactSlot struct {
	ProjectMaterial *bool            `json:"projectMaterial,omitempty"`
	MaterialSet     bool             `json:"materialSet,omitempty"`
	SourceScope     string           `json:"sourceScope,omitempty"`
	Required        bool             `json:"required"`
	MediaTypes      []string         `json:"mediaTypes"`
	From            *ArtifactBinding `json:"from,omitempty"`
	Primary         bool             `json:"primary,omitempty"`
}

// AcceptsInputMediaType checks the bytes bound to an input slot. A material
// set binds a JSON descriptor; its MediaTypes independently constrain members.
func (s ArtifactSlot) AcceptsInputMediaType(media string) bool {
	if s.MaterialSet {
		return media == "application/json"
	}
	return contracts.AcceptsMediaType(s.MediaTypes, media)
}

// ContextArtifact identifies a logical RunScope binding to pin for a Stage.
type ContextArtifact struct {
	Namespace string `json:"namespace"`
	Name      string `json:"name"`
	Required  bool   `json:"required"`
}

type WorkspaceDocument struct {
	// ProjectOutput opts the checked result into conditional Project writes.
	ProjectOutput string `json:"projectOutput,omitempty" yaml:"projectOutput,omitempty"`
	Scope         string `json:"scope,omitempty" yaml:"scope,omitempty"`
	Progress      string `json:"progress,omitempty" yaml:"progress,omitempty"`
	Artifact      string `json:"artifact" yaml:"artifact"`
	Toolset       string `json:"toolset" yaml:"toolset"`
	Target        string `json:"target" yaml:"target"`
}

type StageContext struct {
	Documents []WorkspaceDocument        `json:"documents,omitempty"`
	Artifacts map[string]ContextArtifact `json:"artifacts"`
	Workspace *WorkspaceContext          `json:"workspace,omitempty"`
}

type WorkspaceSource struct {
	Artifact string `json:"artifact"`
	Target   string `json:"target"`
}

type WorkspaceFile struct {
	Artifact string `json:"artifact" yaml:"artifact"`
	Target   string `json:"target" yaml:"target"`
	Output   string `json:"output,omitempty" yaml:"output,omitempty"`
}

type WorkspaceStateInput struct {
	Artifact string `json:"artifact"`
}

type WorkspaceExport struct {
	State string `json:"state"`
	Diff  string `json:"diff"`
}

type WorkspaceContext struct {
	Sets    []WorkspaceSource       `json:"sets,omitempty"`
	Files   []WorkspaceFile         `json:"files,omitempty"`
	Mode    contracts.WorkspaceMode `json:"mode"`
	Sources []WorkspaceSource       `json:"sources"`
	State   *WorkspaceStateInput    `json:"state,omitempty"`
	Export  *WorkspaceExport        `json:"export,omitempty"`
}

type StageResultContract struct {
	Artifacts map[string]ArtifactSlot `json:"artifacts"`
}

// ResolvedAgentBinding contains both the immutable template selected by a
// Workflow and the logical namespace assigned to that Stage binding.
type ResolvedAgentBinding struct {
	// MemoryNamespace is independent of the iteration-local artifact namespace.
	MemoryNamespace *string                         `json:"memoryNamespace,omitempty"`
	Template        contracts.ResolvedAgentTemplate `json:"template"`
	Namespace       string                          `json:"namespace"`
	// ContextManagement is the explicit Workflow selection (WFL-R91); a
	// snapshot reader never infers it.
	ContextManagement contracts.WorkerContextManagement `json:"contextManagement"`
}

// ExecutionConfigOrigins records which authoring layer selected each resolved
// field. Values are safe provenance strings, never secret material.
type ExecutionConfigOrigins struct {
	ModelPolicy           string `json:"modelPolicy,omitempty"`
	SummarizerModelPolicy string `json:"summarizerModelPolicy,omitempty"`
	CompactorModelPolicy  string `json:"compactorModelPolicy,omitempty"`
	LLMGateway            string `json:"llmGateway,omitempty"`
	Credential            string `json:"credential,omitempty"`
}

// ResolvedConsumerExecutionConfig is one complete immutable model-access
// selection. Credential is a non-secret identity; token bytes never enter a
// Workflow or Run snapshot.
type ResolvedConsumerExecutionConfig struct {
	SummarizerModelPolicy *contracts.ResolvedModelPolicy `json:"summarizerModelPolicy,omitempty"`
	// CompactorModelPolicy is the tool-free compactor of a compact@1 consumer
	// (TPL-R117), selected independently from context behavior.
	CompactorModelPolicy *contracts.ResolvedModelPolicy       `json:"compactorModelPolicy,omitempty"`
	ModelPolicy          contracts.ResolvedModelPolicy        `json:"modelPolicy,omitzero"`
	LLMGateway           *llmgateway.ResolvedLLMGatewayConfig `json:"llmGateway,omitempty"`
	Credential           *llmgateway.LLMCredentialRef         `json:"credential,omitempty"`
	Origins              ExecutionConfigOrigins               `json:"origins"`
}

type ResolvedStageExecutionConfig struct {
	Planner *ResolvedConsumerExecutionConfig           `json:"planner,omitempty"`
	Agents  map[string]ResolvedConsumerExecutionConfig `json:"agents"`
}

// ResolvedCredentialOverride preserves the escalation patch's selected/clear
// distinction. A nil *ResolvedCredentialOverride means inherit the lower
// layer; Clear and Ref are mutually exclusive.
type ResolvedCredentialOverride struct {
	Clear bool                         `json:"clear"`
	Ref   *llmgateway.LLMCredentialRef `json:"ref,omitempty"`
}

// ResolvedExecutionSelectionOverride is a partial, dependency-resolved
// selection. Nil fields inherit the Run's base Stage configuration.
type ResolvedExecutionSelectionOverride struct {
	SummarizerModelPolicy *contracts.ResolvedModelPolicy       `json:"summarizerModelPolicy,omitempty"`
	CompactorModelPolicy  *contracts.ResolvedModelPolicy       `json:"compactorModelPolicy,omitempty"`
	ModelPolicy           *contracts.ResolvedModelPolicy       `json:"modelPolicy,omitempty"`
	LLMGateway            *llmgateway.ResolvedLLMGatewayConfig `json:"llmGateway,omitempty"`
	Credential            *ResolvedCredentialOverride          `json:"credential,omitempty"`
}

type ResolvedStageExecutionConfigOverride struct {
	Planner *ResolvedExecutionSelectionOverride           `json:"planner,omitempty"`
	Agents  map[string]ResolvedExecutionSelectionOverride `json:"agents,omitempty"`
}

// ResolvedEscalationExecutionConfig pins the inline patch and its fully
// effective result for one consuming Stage.
type ResolvedEscalationExecutionConfig struct {
	Override  ResolvedStageExecutionConfigOverride `json:"override"`
	Effective ResolvedStageExecutionConfig         `json:"effective"`
}

type TransitionKind string

const (
	TransitionNext     TransitionKind = "next"
	TransitionRetry    TransitionKind = "retry"
	TransitionEscalate TransitionKind = "escalate"
	TransitionSucceed  TransitionKind = "succeed"
	TransitionFail     TransitionKind = "fail"
)

// TransitionAction is a validated tagged union. NextStage, Retry, and Escalate
// are set only for their matching kinds; succeed/fail carry no payload.
type TransitionAction struct {
	Kind      TransitionKind      `json:"kind"`
	NextStage string              `json:"nextStage,omitempty"`
	Retry     *RetryTransition    `json:"retry,omitempty"`
	Escalate  *EscalateTransition `json:"escalate,omitempty"`
}

type RetryTransition struct {
	MaxAttempts int              `json:"maxAttempts"`
	Then        TransitionAction `json:"then"`
}

type EscalateTransition struct {
	PlannerContextManagement *PlannerContextManagement         `json:"plannerContextManagement,omitempty"`
	MaxAttempts              int                               `json:"maxAttempts"`
	Planner                  *PlannerRef                       `json:"planner,omitempty"`
	DeadlineSeconds          int                               `json:"deadlineSeconds,omitempty"`
	ExecutionConfig          ResolvedEscalationExecutionConfig `json:"executionConfig"`
	Then                     TransitionAction                  `json:"then,omitzero"`
}

type StageTransitions struct {
	Succeeded   TransitionAction  `json:"succeeded"`
	Failed      TransitionAction  `json:"failed"`
	Conflict    *TransitionAction `json:"conflict,omitempty"`
	Interrupted TransitionAction  `json:"interrupted"`
	Summarized  *TransitionAction `json:"summarized,omitempty"`
}

type ResolvedStage struct {
	SandboxEnvironment   SandboxEnvironment                       `json:"sandboxEnvironment,omitzero"`
	Fork                 *ForkStep                                `json:"fork,omitempty"`
	CheckBeforeNext      bool                                     `json:"checkBeforeNext,omitempty"`
	ProjectModelDefaults bool                                     `json:"projectModelDefaults,omitempty"`
	TokenGrant           *TokenGrant                              `json:"tokenGrant,omitempty"`
	ActionGate           *ActionGate                              `json:"actionGate,omitempty"`
	ResultGate           *ResultGate                              `json:"resultGate,omitempty"`
	StageTimeoutSeconds  StageTimeoutSeconds                      `json:"stageTimeoutSeconds,omitempty"`
	Operation            *ServerOperationConfig                   `json:"operation,omitempty"`
	ModelDefaults        map[string]contracts.ResolvedModelPolicy `json:"modelDefaults,omitempty"`
	MaxSubtasks          contracts.PlannerSubtaskLimit            `json:"maxSubtasks,omitempty"`
	Objective            string                                   `json:"objective"`
	Instructions         contracts.ResolvedInstructions           `json:"instructions,omitzero"`
	Planner              PlannerRef                               `json:"planner,omitzero"`
	// PlannerContextManagement is nil for none and the complete compact@1
	// branch otherwise (PLN-R125).
	PlannerContextManagement *PlannerContextManagement       `json:"plannerContextManagement,omitempty"`
	ScanPlan                 *scan.ScanPlanPolicy            `json:"scanPlan,omitempty"`
	ScanPreparation          *ScanPreparationConfig          `json:"scanPreparation,omitempty"`
	Session                  contracts.WorkerSessionMode     `json:"session"`
	Agents                   map[string]ResolvedAgentBinding `json:"agents"`
	ExecutionConfig          ResolvedStageExecutionConfig    `json:"executionConfig"`
	Context                  StageContext                    `json:"context"`
	Result                   StageResultContract             `json:"result"`
	WorkflowOutputs          map[string]string               `json:"workflowOutputs"`
	On                       StageTransitions                `json:"on"`
}

// ResolvedWorkflow is the complete immutable-in-snapshot Workflow definition.
// Workflow digests are intentionally not part of v1alpha1; Runs persist this
// complete value as their execution authority.
type ResolvedWorkflow struct {
	Description         string                        `json:"description,omitempty"`
	TokenBudget         *TokenBudget                  `json:"tokenBudget,omitempty"`
	StageTimeoutSeconds StageTimeoutSeconds           `json:"stageTimeoutSeconds,omitempty"`
	MaxSubtasks         contracts.PlannerSubtaskLimit `json:"maxSubtasks,omitempty"`
	Ref                 WorkflowRef                   `json:"ref"`
	AuditTask           *AuditTaskExecution           `json:"auditTask,omitempty"`
	Presentation        *WorkflowPresentation         `json:"presentation,omitempty"`
	Parameters          map[string]ParameterSlot      `json:"parameters"`
	Inputs              map[string]ArtifactSlot       `json:"inputs"`
	Outputs             map[string]ArtifactSlot       `json:"outputs"`
	EntryStage          string                        `json:"entryStage"`
	Stages              map[string]ResolvedStage      `json:"stages"`
}
