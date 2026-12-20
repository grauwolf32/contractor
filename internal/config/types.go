package config

import (
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/scan"
	"go.yaml.in/yaml/v4"
)

const (
	modelPolicyKind      = "ModelPolicy"
	llmGatewayConfigKind = "LLMGatewayConfig"
	agentTemplateKind    = "AgentTemplate"
	workflowKind         = "Workflow"
)

// Counts summarizes a successfully published configuration snapshot.
type Counts struct {
	Workflows      int
	AgentTemplates int
	ModelPolicies  int
	LLMGateways    int
	AuditProfiles  int
	Instructions   int
}

type metadataSource struct {
	Name    string `yaml:"name"`
	Version string `yaml:"version"`
}

type instructionsRefSource struct {
	Ref string `yaml:"ref"`
}

type modelPolicyDocument struct {
	APIVersion string                 `yaml:"apiVersion"`
	Kind       string                 `yaml:"kind"`
	Metadata   *metadataSource        `yaml:"metadata"`
	Spec       *modelPolicySpecSource `yaml:"spec"`
}

type modelPolicySpecSource struct {
	Model               string   `yaml:"model"`
	SupportsImages      *bool    `yaml:"supportsImages,omitempty"`
	ContextWindowTokens *int     `yaml:"contextWindowTokens,omitempty"`
	MaxOutputTokens     *int     `yaml:"maxOutputTokens,omitempty"`
	MaxModelCalls       *int     `yaml:"maxModelCalls,omitempty"`
	MaxToolCalls        *int     `yaml:"maxToolCalls,omitempty"`
	MaxWorkerCalls      *int     `yaml:"maxWorkerCalls,omitempty"`
	MaxTotalTokens      *int     `yaml:"maxTotalTokens,omitempty"`
	Temperature         *float64 `yaml:"temperature,omitempty"`
}

type llmGatewayConfigDocument struct {
	APIVersion string                      `yaml:"apiVersion"`
	Kind       string                      `yaml:"kind"`
	Metadata   *metadataSource             `yaml:"metadata"`
	Spec       *llmGatewayConfigSpecSource `yaml:"spec"`
}

type llmGatewayConfigSpecSource struct {
	Protocol          string                             `yaml:"protocol"`
	URL               string                             `yaml:"url"`
	CredentialManager *llmCredentialManagerSpecSource    `yaml:"credentialManager,omitempty"`
	FailureSignatures *llmGatewayFailureSignaturesSource `yaml:"failureSignatures,omitempty"`
}

type llmGatewayFailureSignaturesSource struct {
	ModelUnavailable []llmGatewayFailureSignatureSource `yaml:"modelUnavailable,omitempty"`
	PermanentCodes   []string                           `yaml:"permanentCodes,omitempty"`
}

type llmGatewayFailureSignatureSource struct {
	Status         int    `yaml:"status"`
	MessageEquals  string `yaml:"messageEquals,omitempty"`
	LiteLLMWrapped string `yaml:"litellmWrapped,omitempty"`
}

type llmCredentialManagerSpecSource struct {
	Implementation string `yaml:"implementation"`
	ManagementURL  string `yaml:"managementUrl"`
}

type agentTemplateDocument struct {
	APIVersion string                   `yaml:"apiVersion"`
	Kind       string                   `yaml:"kind"`
	Metadata   *metadataSource          `yaml:"metadata"`
	Spec       *agentTemplateSpecSource `yaml:"spec"`
}

type agentTemplateSpecSource struct {
	Description  string                         `yaml:"description"`
	Runtime      string                         `yaml:"runtime"`
	Instructions *instructionsRefSource         `yaml:"instructions"`
	Execution    *contracts.ToolExecutionConfig `yaml:"execution,omitempty"`

	Summarizer     *workerSummarizerSource   `yaml:"summarizer,omitempty"`
	Sitemap        yaml.Node                 `yaml:"sitemap,omitempty"`
	Toolsets       *[]toolsetSelectionSource `yaml:"toolsets"`
	Skills         *[]artifactRefSource      `yaml:"skills,omitempty"`
	SandboxProfile string                    `yaml:"sandboxProfile"`
}

type workerSummarizerSource struct {
	Instructions       *instructionsRefSource `yaml:"instructions,omitempty"`
	ContextWindowRatio *float64               `yaml:"contextWindowRatio,omitempty"`
	CumulativeBudget   *int                   `yaml:"cumulativeBudget,omitempty"`
	// A node, so an explicit null or a non-boolean scalar is rejected rather
	// than read as omission (TPL-R47).
	IncludeReasoning yaml.Node `yaml:"includeReasoning,omitempty"`
}

type artifactRefSource struct {
	Namespace string  `yaml:"namespace"`
	Name      string  `yaml:"name"`
	Revision  *string `yaml:"revision,omitempty"`
}

type toolsetSelectionSource struct {
	Ref   string   `yaml:"ref"`
	Tools []string `yaml:"tools"`
}

type workflowDocument struct {
	APIVersion string              `yaml:"apiVersion"`
	Kind       string              `yaml:"kind"`
	Metadata   *metadataSource     `yaml:"metadata"`
	Spec       *workflowSpecSource `yaml:"spec"`
}

type workflowSpecSource struct {
	Description         string                          `yaml:"description,omitempty"`
	TokenBudget         yaml.Node                       `yaml:"tokenBudget,omitempty"`
	Actions             yaml.Node                       `yaml:"actions,omitempty"`
	Repeat              yaml.Node                       `yaml:"repeat,omitempty"`
	StageTimeoutSeconds yaml.Node                       `yaml:"stageTimeoutSeconds,omitempty"`
	MaxSubtasks         yaml.Node                       `yaml:"maxSubtasks,omitempty"`
	AuditTask           *resolved.AuditTaskExecution    `yaml:"auditTask,omitempty"`
	Presentation        *workflowPresentationSource     `yaml:"presentation,omitempty"`
	Parameters          *map[string]parameterSlotSource `yaml:"parameters"`
	Inputs              *map[string]artifactSlotSource  `yaml:"inputs"`
	Outputs             *map[string]artifactSlotSource  `yaml:"outputs"`
	ExecutionConfig     *workflowExecutionConfigSource  `yaml:"executionConfig,omitempty"`
	EntryStage          string                          `yaml:"entryStage"`
	Stages              *map[string]stageSource         `yaml:"stages"`
}

type workflowPresentationSource struct {
	DisplayName string `yaml:"displayName"`
	Description string `yaml:"description"`
}

type executionSelectionSource struct {
	SummarizerModelPolicy yaml.Node `yaml:"summarizerModelPolicy,omitempty"`
	CompactorModelPolicy  yaml.Node `yaml:"compactorModelPolicy,omitempty"`
	ModelPolicy           yaml.Node `yaml:"modelPolicy,omitempty"`
	LLMGateway            yaml.Node `yaml:"llmGateway,omitempty"`
	Credential            yaml.Node `yaml:"credential,omitempty"`
}

type workflowExecutionConfigSource struct {
	Planner *executionSelectionSource             `yaml:"planner,omitempty"`
	Workers *executionSelectionSource             `yaml:"workers,omitempty"`
	Stages  map[string]stageExecutionConfigSource `yaml:"stages,omitempty"`
}

type stageExecutionConfigSource struct {
	Planner *executionSelectionSource           `yaml:"planner,omitempty"`
	Agents  map[string]executionSelectionSource `yaml:"agents,omitempty"`
}

type parameterSlotSource struct {
	Description string   `yaml:"description,omitempty"`
	Enum        []string `yaml:"enum,omitempty"`
	MinLength   int      `yaml:"minLength,omitempty"`
	MaxLength   *int     `yaml:"maxLength,omitempty"`
	Required    *bool    `yaml:"required"`
}

type artifactSlotSource struct {
	ProjectMaterial yaml.Node              `yaml:"projectMaterial,omitempty"`
	MaterialSet     yaml.Node              `yaml:"materialSet,omitempty"`
	SourceScope     yaml.Node              `yaml:"sourceScope,omitempty"`
	Required        *bool                  `yaml:"required"`
	MediaTypes      []string               `yaml:"mediaTypes"`
	From            *artifactBindingSource `yaml:"from,omitempty"`
	Primary         *bool                  `yaml:"primary,omitempty"`
}

type artifactBindingSource struct {
	Namespace string `yaml:"namespace"`
	Name      string `yaml:"name"`
}

type stageSource struct {
	SandboxEnvironment yaml.Node `yaml:"sandboxEnvironment,omitempty"`
	Fork               yaml.Node `yaml:"fork,omitempty"`
	AskHuman           yaml.Node `yaml:"askHuman,omitempty"`
	TokenGrant         yaml.Node `yaml:"tokenGrant,omitempty"`
	Call               yaml.Node `yaml:"call,omitempty"`
	// ResultGate is generated only by the bounded repeat compiler.
	ResultGate   *resolved.ResultGate            `yaml:"-"`
	Operation    *resolved.ServerOperationConfig `yaml:"operation,omitempty"`
	Objective    string                          `yaml:"objective"`
	Instructions *instructionsRefSource          `yaml:"instructions,omitempty"`
	Planner      string                          `yaml:"planner,omitempty"`
	// PlannerContextManagement is decoded by resolvePlannerContextManagement,
	// which needs the node to reject an explicit null.
	PlannerContextManagement yaml.Node                       `yaml:"plannerContextManagement,omitempty"`
	ScanPlan                 *scan.ScanPlanPolicy            `yaml:"scanPlan,omitempty"`
	ScanPreparation          *resolved.ScanPreparationConfig `yaml:"scanPreparation,omitempty"`
	Session                  yaml.Node                       `yaml:"session,omitempty"`
	Agents                   map[string]agentBindingSource   `yaml:"agents"`
	Context                  *stageContextSource             `yaml:"context,omitempty"`
	Result                   *stageResultSource              `yaml:"result,omitempty"`
	WorkflowOutputs          map[string]string               `yaml:"workflowOutputs,omitempty"`
	On                       *stageTransitionsSource         `yaml:"on"`
}

type agentBindingSource struct {
	MemoryNamespace   yaml.Node                `yaml:"memoryNamespace,omitempty"`
	Template          string                   `yaml:"template"`
	Namespace         *string                  `yaml:"namespace,omitempty"`
	ContextManagement *contextManagementSource `yaml:"contextManagement,omitempty"`
}

// contextManagementSource is the closed authoring union of WFL-R91: strategy
// template@1 alone, or compact@1 with its policy members.
type contextManagementSource struct {
	Strategy           string                 `yaml:"strategy"`
	Instructions       *instructionsRefSource `yaml:"instructions,omitempty"`
	IncludeReasoning   yaml.Node              `yaml:"includeReasoning,omitempty"`
	ContextWindowRatio *float64               `yaml:"contextWindowRatio,omitempty"`
	KeepRecentGroups   *int                   `yaml:"keepRecentGroups,omitempty"`
	MaxCompactions     *int                   `yaml:"maxCompactions,omitempty"`
}

type stageContextSource struct {
	Documents []resolved.WorkspaceDocument      `yaml:"documents,omitempty"`
	Artifacts *map[string]contextArtifactSource `yaml:"artifacts"`
	Workspace *workspaceContextSource           `yaml:"workspace,omitempty"`
}

type workspaceContextSource struct {
	Sets    []workspaceSource     `yaml:"sets,omitempty"`
	Files   []workspaceFileSource `yaml:"files,omitempty"`
	Mode    string                `yaml:"mode"`
	Sources []workspaceSource     `yaml:"sources"`
	State   *workspaceStateInput  `yaml:"state,omitempty"`
	Export  *workspaceExport      `yaml:"export,omitempty"`
}

type workspaceFileSource resolved.WorkspaceFile

type workspaceSource struct {
	Artifact string `yaml:"artifact"`
	Target   string `yaml:"target"`
}

type workspaceStateInput struct {
	Artifact string `yaml:"artifact"`
}

type workspaceExport struct {
	State string `yaml:"state"`
	Diff  string `yaml:"diff"`
}

type contextArtifactSource struct {
	Repeat    yaml.Node `yaml:"repeat,omitempty"`
	Namespace string    `yaml:"namespace"`
	Name      string    `yaml:"name"`
	Required  *bool     `yaml:"required"`
}

type stageResultSource struct {
	Artifacts *map[string]artifactSlotSource `yaml:"artifacts"`
}

type stageTransitionsSource struct {
	Succeeded         *transitionActionSource `yaml:"succeeded"`
	Failed            *transitionActionSource `yaml:"failed"`
	Interrupted       *transitionActionSource `yaml:"interrupted"`
	Conflict          *transitionActionSource `yaml:"conflict,omitempty"`
	conflictPresent   bool
	Summarized        *transitionActionSource `yaml:"summarized,omitempty"`
	summarizedPresent bool
}

type transitionActionSource struct {
	Next     *string            `yaml:"next,omitempty"`
	Retry    *retrySource       `yaml:"retry,omitempty"`
	Escalate *escalateSource    `yaml:"escalate,omitempty"`
	Succeed  *emptyObjectSource `yaml:"succeed,omitempty"`
	Fail     *emptyObjectSource `yaml:"fail,omitempty"`
}

type retrySource struct {
	MaxAttempts int                     `yaml:"maxAttempts"`
	Then        *transitionActionSource `yaml:"then"`
}

type escalateSource struct {
	PlannerContextManagement yaml.Node                        `yaml:"plannerContextManagement,omitempty"`
	MaxAttempts              int                              `yaml:"maxAttempts"`
	Planner                  *string                          `yaml:"planner,omitempty"`
	DeadlineSeconds          *int                             `yaml:"deadlineSeconds,omitempty"`
	ExecutionConfig          *escalationExecutionConfigSource `yaml:"executionConfig"`
	Then                     *transitionActionSource          `yaml:"then"`
	plannerPresent           bool
	deadlinePresent          bool
	thenPresent              bool
}

type escalationExecutionConfigSource struct {
	Planner        *executionSelectionSource            `yaml:"planner,omitempty"`
	Agents         *map[string]executionSelectionSource `yaml:"agents,omitempty"`
	plannerPresent bool
	agentsPresent  bool
}

type emptyObjectSource struct{}
