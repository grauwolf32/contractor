package contracts

// Resolved AgentTemplate and model-policy values pinned into Runs and
// allocations, with the Worker budget bounds they are validated against.

import (
	"math"
	"strings"
	"unicode/utf8"

	artifactpolicy "github.com/grauwolf32/contractor/internal/artifacts/policy"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

type AgentTemplateRef struct {
	TemplateID string `json:"templateId" strictjson:"required"`
	Version    string `json:"version" strictjson:"required"`
	Digest     string `json:"digest" strictjson:"required"`
}

func (r AgentTemplateRef) ValidateRef() error {
	if err := ValidateSelector("agentTemplateRef", r.TemplateID+"@"+r.Version); err != nil {
		return err
	}
	return ValidateDigest("agentTemplateRef.digest", r.Digest)
}

type WorkerRuntimeRef struct {
	RuntimeID string `json:"runtimeId" strictjson:"required"`
	Version   string `json:"version" strictjson:"required"`
}

func (r WorkerRuntimeRef) ValidateRef() error {
	return ValidateSelector("workerRuntimeRef", r.RuntimeID+"@"+r.Version)
}

type ModelPolicyRef struct {
	PolicyID string `json:"policyId" strictjson:"required"`
	Version  string `json:"version" strictjson:"required"`
	Digest   string `json:"digest" strictjson:"required"`
}

func (r ModelPolicyRef) ValidateRef() error {
	if err := ValidateSelector("modelPolicyRef", r.PolicyID+"@"+r.Version); err != nil {
		return err
	}
	return ValidateDigest("modelPolicyRef.digest", r.Digest)
}

type ToolsetRef struct {
	ToolsetID string `json:"toolsetId" strictjson:"required"`
	Version   string `json:"version" strictjson:"required"`
}

type SandboxProfileRef struct {
	SandboxProfileID string `json:"sandboxProfileId" strictjson:"required"`
	Version          string `json:"version" strictjson:"required"`
}

func (p SandboxProfileRef) IsPodman() bool {
	return p.Version == "1" && (p.SandboxProfileID == "podman" || p.SandboxProfileID == "podman-network")
}

type ResolvedInstructions struct {
	Ref    string `json:"ref" strictjson:"required"`
	Digest string `json:"digest" strictjson:"required"`
	Text   string `json:"text" strictjson:"required"`
}

type ResolvedModelPolicy struct {
	Ref                 ModelPolicyRef `json:"ref" strictjson:"required"`
	Model               string         `json:"model" strictjson:"required"`
	SupportsImages      *bool          `json:"supportsImages,omitempty" strictjson:"nullable"`
	ContextWindowTokens int            `json:"contextWindowTokens,omitempty"`
	MaxOutputTokens     int            `json:"maxOutputTokens,omitempty"`
	MaxModelCalls       int            `json:"maxModelCalls,omitempty"`
	MaxToolCalls        int            `json:"maxToolCalls,omitempty"`
	MaxWorkerCalls      int            `json:"maxWorkerCalls,omitempty"`
	MaxTotalTokens      int            `json:"maxTotalTokens,omitempty"`
	Temperature         *float64       `json:"temperature,omitempty"`
	// ModelSource pins an auxiliary call's route and context separately from
	// this policy's unchanged instruction-independent spending limits. Both
	// complete policy bodies retain their own manifest identity and digest.
	ModelSource *ResolvedModelPolicy `json:"modelSource,omitempty"`
}

// UnmarshalJSON retains the distinction between omitted optional limits and
// present zeroes. Resolved in-process policies still use zero for omission.
func (p *ResolvedModelPolicy) UnmarshalJSON(data []byte) error {
	type wire ResolvedModelPolicy
	var value wire
	fields, err := DecodeStrictObject(data, &value)
	if err != nil {
		return err
	}
	for name, number := range map[string]int{
		"contextWindowTokens": value.ContextWindowTokens,
		"maxOutputTokens":     value.MaxOutputTokens,
		"maxModelCalls":       value.MaxModelCalls,
		"maxToolCalls":        value.MaxToolCalls,
		"maxWorkerCalls":      value.MaxWorkerCalls,
		"maxTotalTokens":      value.MaxTotalTokens,
	} {
		if fields[name] != nil && number == 0 {
			return Invalidf("modelPolicy %s must be positive when present", name)
		}
	}
	*p = ResolvedModelPolicy(value)
	return nil
}

func (p ResolvedModelPolicy) Validate() error { return validateModelPolicy(p) }

// InferencePolicy identifies the actual model and its operating context. The
// outer policy continues to own output, call, token and temperature limits.
func (p ResolvedModelPolicy) InferencePolicy() ResolvedModelPolicy {
	if p.ModelSource != nil {
		return *p.ModelSource
	}
	return p
}

// Clone returns a copy that shares no optional metadata pointers.
func (p ResolvedModelPolicy) Clone() ResolvedModelPolicy {
	if p.ModelSource != nil {
		source := p.ModelSource.Clone()
		p.ModelSource = &source
	}
	if p.SupportsImages != nil {
		supported := *p.SupportsImages
		p.SupportsImages = &supported
	}
	if p.Temperature != nil {
		temperature := *p.Temperature
		p.Temperature = &temperature
	}
	return p
}

func (p ResolvedModelPolicy) ValidateForWorker(hasTools bool) error {
	return validateWorkerModelPolicy(p, hasTools)
}

func (p ResolvedModelPolicy) ValidateForWorkerSummarizer() error {
	return validateWorkerSummarizerModelPolicy(p)
}

const (
	MaxWorkerModelCalls                       = 1_000
	MaxWorkerToolCalls                        = 10_000
	MaxPlannerWorkerCalls                     = 10_000
	MaxWorkerTotalTokens                      = 100_000_000
	MaxModelContextTokens                     = 100_000_000
	DefaultWorkerSummarizerContextWindowRatio = 0.9
)

var nativeSkillToolNames = map[string]struct{}{
	"list_skills": {}, "load_skill": {}, "load_skill_resource": {},
}

func IsNativeSkillToolName(name string) bool {
	_, exists := nativeSkillToolNames[name]
	return exists
}

type ToolsetSelection struct {
	Ref   ToolsetRef `json:"ref" strictjson:"required"`
	Tools []string   `json:"tools" strictjson:"required"`
}

// WorkerSummarizerConfig is an immutable, template-owned terminal
// summarization behavior. Workflow selects its ModelPolicy separately;
// the normalized context ratio is always present while the optional cumulative
// budget remains a pointer so strict decoding distinguishes omission from zero.
type WorkerSummarizerConfig struct {
	Instructions       *ResolvedInstructions `json:"instructions,omitempty"`
	ContextWindowRatio float64               `json:"contextWindowRatio" strictjson:"required"`
	CumulativeBudget   *int                  `json:"cumulativeBudget,omitempty"`
	// IncludeReasoning admits the Worker model's provider reasoning into the
	// terminal summarizer input (TPL-R47, WRK-R181). Both boolean values are
	// explicit in resolved snapshots and AllocationSpec (TPL-R116).
	IncludeReasoning bool `json:"includeReasoning" strictjson:"required"`
}

// UnmarshalJSON enforces the closed resolved shape, including required booleans,
// even when its parent is decoded through encoding/json.
func (c *WorkerSummarizerConfig) UnmarshalJSON(data []byte) error {
	type wire WorkerSummarizerConfig
	var value wire
	if err := strictjson.DecodeNonNull(data, &value); err != nil {
		return err
	}
	*c = WorkerSummarizerConfig(value)
	return nil
}

func (c WorkerSummarizerConfig) Validate() error { return validateWorkerSummarizerConfig(c) }

// ValidateForWorker checks template behavior against the effective Workflow policy.
func (c WorkerSummarizerConfig) ValidateForWorker(workerPolicy ResolvedModelPolicy) error {
	if err := c.Validate(); err != nil {
		return err
	}
	if workerPolicy.ContextWindowTokens <= 0 {
		return Invalidf("summarized Worker modelPolicy requires contextWindowTokens")
	}
	if c.CumulativeBudget != nil && (workerPolicy.MaxTotalTokens <= 0 || *c.CumulativeBudget >= workerPolicy.MaxTotalTokens) {
		return Invalidf("Worker summarizer cumulativeBudget must be below Worker maxTotalTokens")
	}
	return nil
}

type ResolvedAgentTemplate struct {
	Ref          AgentTemplateRef     `json:"ref" strictjson:"required"`
	Description  string               `json:"description" strictjson:"required"`
	Runtime      WorkerRuntimeRef     `json:"runtime" strictjson:"required"`
	Instructions ResolvedInstructions `json:"instructions,omitzero"`
	Execution    *ToolExecutionConfig `json:"execution,omitempty"`

	Summarizer     *WorkerSummarizerConfig `json:"summarizer,omitempty"`
	Sitemap        *ProjectSitemapPolicy   `json:"sitemap,omitempty"`
	Toolsets       []ToolsetSelection      `json:"toolsets" strictjson:"required"`
	Skills         []ArtifactRef           `json:"skills,omitempty"`
	SandboxProfile SandboxProfileRef       `json:"sandboxProfile" strictjson:"required"`
}

func (t ResolvedAgentTemplate) Validate() error { return validateResolvedAgentTemplate(t) }

// Clone returns a copy that shares no pointers, slices or Skill revisions
// with t.
func (t ResolvedAgentTemplate) Clone() ResolvedAgentTemplate {
	result := t
	result.Execution = t.Execution.Clone()
	result.Sitemap = t.Sitemap.Clone()
	if t.Summarizer != nil {
		summarizer := *t.Summarizer
		if t.Summarizer.Instructions != nil {
			instructions := *t.Summarizer.Instructions
			summarizer.Instructions = &instructions
		}
		if t.Summarizer.CumulativeBudget != nil {
			budget := *t.Summarizer.CumulativeBudget
			summarizer.CumulativeBudget = &budget
		}
		result.Summarizer = &summarizer
	}
	result.Toolsets = make([]ToolsetSelection, len(t.Toolsets))
	for index, toolset := range t.Toolsets {
		result.Toolsets[index] = toolset
		result.Toolsets[index].Tools = append([]string(nil), toolset.Tools...)
	}
	result.Skills = append([]ArtifactRef(nil), t.Skills...)
	for index, skill := range result.Skills {
		result.Skills[index] = skill.Clone()
	}
	return result
}

func validateResolvedAgentTemplate(template ResolvedAgentTemplate) error {
	if template.Sitemap != nil {
		if err := template.Sitemap.Validate(); err != nil {
			return err
		}
	}
	for _, selection := range template.Toolsets {
		if err := ValidateMCPToolSelection(selection); err != nil {
			return err
		}
		if selection.Ref.ToolsetID == "mcp" && (template.Runtime.RuntimeID != "adk" || template.Runtime.Version != "1") {
			return Invalidf("mcp@1 requires an adk@1 Worker")
		}
		if selection.Ref.ToolsetID == "sitemap" && (selection.Ref.Version != "1" || template.Sitemap == nil) {
			return Invalidf("sitemap@1 selection requires a pinned sitemap policy")
		}
	}
	if err := template.Ref.ValidateRef(); err != nil {
		return err
	}
	if strings.TrimSpace(template.Description) == "" {
		return Invalidf("agentTemplate.description must not be empty")
	}
	if err := template.Runtime.ValidateRef(); err != nil {
		return err
	}
	if err := template.ValidateToolExecution(); err != nil {
		return err
	}
	if !template.IsToolWorker() {
		if strings.TrimSpace(template.Instructions.Ref) == "" || strings.TrimSpace(template.Instructions.Text) == "" {
			return Invalidf("agentTemplate instructions ref/text must not be empty")
		}
		if err := ValidateDigest("agentTemplate.instructions.digest", template.Instructions.Digest); err != nil {
			return err
		}
	}
	if template.Summarizer != nil {
		if err := validateWorkerSummarizerConfig(*template.Summarizer); err != nil {
			return err
		}
	}
	seenToolsets := make(map[string]struct{})
	seenTools := make(map[string]struct{})
	for _, selection := range template.Toolsets {
		selector := selection.Ref.ToolsetID + "@" + selection.Ref.Version
		if err := ValidateSelector("agentTemplate.toolsets.ref", selector); err != nil {
			return err
		}
		if _, exists := seenToolsets[selector]; exists {
			return Invalidf("duplicate AgentTemplate toolset %q", selector)
		}
		seenToolsets[selector] = struct{}{}
		if len(selection.Tools) == 0 {
			return Invalidf("AgentTemplate toolset %q has no selected tools", selector)
		}
		for _, tool := range selection.Tools {
			if err := ValidateOpaqueID("selected tool", tool); err != nil {
				return err
			}
			if _, exists := seenTools[tool]; exists {
				return Invalidf("duplicate model-visible tool name %q", tool)
			}
			if len(template.Skills) > 0 && IsNativeSkillToolName(tool) {
				return Invalidf("model-visible tool name %q is reserved by Agent Skills", tool)
			}
			seenTools[tool] = struct{}{}
		}
	}
	if len(template.Skills) > MaxAgentTemplateSkills {
		return Invalidf("AgentTemplate may select at most %d skills", MaxAgentTemplateSkills)
	}
	previousSkill := ""
	for _, skill := range template.Skills {
		if err := skill.ValidateAgentSkillRef(); err != nil {
			return err
		}
		if previousSkill != "" && skill.Name <= previousSkill {
			return Invalidf("AgentTemplate skills must be sorted and unique")
		}
		previousSkill = skill.Name
	}
	return ValidateSelector(
		"agentTemplate.sandboxProfile",
		template.SandboxProfile.SandboxProfileID+"@"+template.SandboxProfile.Version,
	)
}

func validateModelPolicy(policy ResolvedModelPolicy) error {
	if policy.ModelSource != nil {
		source := policy.ModelSource
		if source.ModelSource != nil {
			return Invalidf("modelPolicy modelSource must not contain another modelSource")
		}
		if err := validateModelPolicy(*source); err != nil {
			return err
		}
		if source.ContextWindowTokens <= 0 || policy.MaxOutputTokens >= source.ContextWindowTokens {
			return Invalidf("auxiliary output limit must fit modelSource contextWindowTokens")
		}
	}
	if err := ValidateSelector("modelPolicyRef", policy.Ref.PolicyID+"@"+policy.Ref.Version); err != nil {
		return err
	}
	if err := ValidateDigest("modelPolicyRef.digest", policy.Ref.Digest); err != nil {
		return err
	}
	if strings.TrimSpace(policy.Model) == "" {
		return Invalidf("modelPolicy model is required")
	}
	if policy.ContextWindowTokens < 0 || policy.ContextWindowTokens > MaxModelContextTokens {
		return Invalidf("modelPolicy contextWindowTokens must be between 1 and %d when present", MaxModelContextTokens)
	}
	if policy.MaxOutputTokens < 0 {
		return Invalidf("modelPolicy maxOutputTokens must be positive when present")
	}
	if policy.MaxModelCalls < 0 || policy.MaxModelCalls > MaxWorkerModelCalls {
		return Invalidf("modelPolicy maxModelCalls must be between 1 and %d when present", MaxWorkerModelCalls)
	}
	if policy.MaxToolCalls < 0 || policy.MaxToolCalls > MaxWorkerToolCalls {
		return Invalidf("modelPolicy maxToolCalls must be between 1 and %d when present", MaxWorkerToolCalls)
	}
	if policy.MaxWorkerCalls < 0 || policy.MaxWorkerCalls > MaxPlannerWorkerCalls {
		return Invalidf("modelPolicy maxWorkerCalls must be between 1 and %d when present", MaxPlannerWorkerCalls)
	}
	if policy.MaxTotalTokens < 0 || policy.MaxTotalTokens > MaxWorkerTotalTokens {
		return Invalidf("modelPolicy maxTotalTokens must be between 1 and %d when present", MaxWorkerTotalTokens)
	}
	if policy.ContextWindowTokens > 0 && policy.MaxOutputTokens >= policy.ContextWindowTokens {
		return Invalidf("modelPolicy maxOutputTokens must be below contextWindowTokens")
	}
	if policy.Temperature != nil {
		temperature := *policy.Temperature
		if temperature < 0 || math.IsNaN(temperature) || math.IsInf(temperature, 0) {
			return Invalidf("modelPolicy temperature must be finite and non-negative")
		}
	}
	return nil
}

func validateWorkerModelPolicy(policy ResolvedModelPolicy, hasTools bool) error {
	if policy.ModelSource != nil {
		return Invalidf("main Worker modelPolicy must omit modelSource")
	}
	if err := validateModelPolicy(policy); err != nil {
		return err
	}
	if policy.MaxOutputTokens <= 0 {
		return Invalidf("Worker modelPolicy requires maxOutputTokens")
	}
	if policy.MaxModelCalls <= 0 {
		return Invalidf("Worker modelPolicy requires maxModelCalls")
	}
	if policy.MaxTotalTokens <= 0 {
		return Invalidf("Worker modelPolicy requires maxTotalTokens")
	}
	if hasTools && policy.MaxToolCalls <= 0 {
		return Invalidf("tool-using Worker modelPolicy requires maxToolCalls")
	}
	if policy.MaxWorkerCalls != 0 {
		return Invalidf("Worker modelPolicy must omit maxWorkerCalls")
	}
	return nil
}

func validateWorkerSummarizerModelPolicy(policy ResolvedModelPolicy) error {
	if err := validateModelPolicy(policy); err != nil {
		return err
	}
	if policy.MaxOutputTokens <= 0 {
		return Invalidf("Worker summarizer modelPolicy requires maxOutputTokens")
	}
	if policy.ContextWindowTokens <= 0 {
		return Invalidf("Worker summarizer modelPolicy requires contextWindowTokens")
	}
	if policy.MaxModelCalls != 1 {
		return Invalidf("Worker summarizer modelPolicy requires maxModelCalls=1")
	}
	if policy.MaxToolCalls != 0 {
		return Invalidf("Worker summarizer modelPolicy must omit maxToolCalls")
	}
	if policy.MaxWorkerCalls != 0 {
		return Invalidf("Worker summarizer modelPolicy must omit maxWorkerCalls")
	}
	return nil
}

func validateWorkerSummarizerConfig(
	config WorkerSummarizerConfig,
) error {
	if instructions := config.Instructions; instructions != nil {
		if strings.TrimSpace(instructions.Ref) == "" || strings.TrimSpace(instructions.Text) == "" {
			return Invalidf("Worker summarizer instructions ref and text must not be empty")
		}
		if !utf8.ValidString(instructions.Text) || utf8.RuneCountInString(instructions.Text) > 8000 {
			return Invalidf("Worker summarizer instructions must contain at most 8000 Unicode characters")
		}
		if err := ValidateDigest("summarizer.instructions.digest", instructions.Digest); err != nil {
			return err
		}
	}
	if config.ContextWindowRatio <= 0 || config.ContextWindowRatio >= 1 ||
		math.IsNaN(config.ContextWindowRatio) || math.IsInf(config.ContextWindowRatio, 0) {
		return Invalidf("Worker summarizer contextWindowRatio must be finite and between 0 and 1")
	}
	if config.CumulativeBudget != nil {
		if *config.CumulativeBudget <= 0 || *config.CumulativeBudget > MaxWorkerTotalTokens {
			return Invalidf("Worker summarizer cumulativeBudget must be between 1 and %d", MaxWorkerTotalTokens)
		}
	}
	return nil
}

// ValidateMemoryNamespace checks an optional, workflow-owned MemoryTools binding.
// An omitted selector uses the allocation's regular namespace.
func (t ResolvedAgentTemplate) ValidateMemoryNamespace(name *string) error {
	if name == nil {
		return nil
	}
	if ValidateArtifactName(*name) != nil || artifactpolicy.IsPurposeReservedNamespace(*name) {
		return Invalidf("memoryNamespace requires a non-reserved Agent namespace")
	}
	for _, selection := range t.Toolsets {
		if selection.Ref == (ToolsetRef{ToolsetID: "memory-tools", Version: "1"}) && len(selection.Tools) > 0 {
			return nil
		}
	}
	return Invalidf("memoryNamespace requires memory-tools@1")
}
