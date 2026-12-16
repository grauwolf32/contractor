package contracts

import (
	"crypto/sha256"
	"encoding/hex"
	"regexp"
	"slices"

	artifactpolicy "github.com/grauwolf32/contractor/internal/artifacts/policy"
)

// HumanQuestionPolicy identifies a single generation. Only the original execution
// can create its binding. The same policy on a fresh receiver requires an exact pin.
type HumanQuestionPolicy struct {
	SourceStageExecutionID string   `json:"sourceStageExecutionId" strictjson:"required"`
	Options                []string `json:"options" strictjson:"required"`
}

// The producer may only create its own versionless binding. Consumers
// receive one immutable revision through the same private stream.
const (
	CaptureContext = "capture"
	ForkContext    = "fork"
	JoinContext    = "join"
	ForkSummary    = "Conversation ready for branches"
)

var contextName = regexp.MustCompile("^conversation-[a-f0-9]{64}$")

func (w *WorkerCheckpoint) IsBranch() bool { return w != nil && w.Mode == ForkContext }

// ValidateForkWorker bounds the history that may cross template boundaries.
// Branches can publish their own text, but cannot select other Run artifacts.
func ValidateForkWorker(template ResolvedAgentTemplate, session WorkerSessionMode, management WorkerContextManagement, branch bool) error {
	if session != WorkerSessionIsolated || management.Strategy != ContextStrategyNone ||
		template.Runtime != (WorkerRuntimeRef{RuntimeID: "adk", Version: "1"}) || template.Summarizer != nil || len(template.Skills) != 0 {
		return Invalidf("invalid context fork participant")
	}
	reader, writer := false, false
	for _, set := range template.Toolsets {
		for _, tool := range set.Tools {
			switch {
			case !branch && set.Ref.ToolsetID == "run-artifacts" && set.Ref.Version == "1" && tool == "read_artifact":
				reader = true
			case set.Ref.Version == "1" && (set.Ref.ToolsetID == "text-artifacts" && tool == "write_text_artifact" || set.Ref.ToolsetID == "run-artifacts" && tool == "write_artifact"):
				writer = true
			default:
				return Invalidf("unsupported context fork tool")
			}
		}
	}
	if branch && !writer || !branch && !reader {
		return Invalidf("missing context fork tool")
	}
	return nil
}

// ResumeAndAsk permits exactly the intermediate author to upload a successor.
const ResumeAndAsk = "resume_and_ask"

type WorkerCheckpoint struct {
	Mode     string      `json:"mode" strictjson:"required"`
	Artifact ArtifactRef `json:"artifact" strictjson:"required"`
}

func (p *HumanQuestionPolicy) Clone() *HumanQuestionPolicy {
	if p == nil {
		return nil
	}
	return &HumanQuestionPolicy{SourceStageExecutionID: p.SourceStageExecutionID, Options: slices.Clone(p.Options)}
}

func (p *WorkerCheckpoint) Clone() *WorkerCheckpoint {
	if p == nil {
		return nil
	}
	return &WorkerCheckpoint{Mode: p.Mode, Artifact: p.Artifact.Clone()}
}

// CheckpointBinding is portable even when a Run or execution ID exceeds
// the artifact name length. The digest selects a name, never authority.
func CheckpointBinding(run, source string) ArtifactRef {
	digest := sha256.Sum256([]byte(run + "\x00" + source))
	return ArtifactRef{Namespace: artifactpolicy.CheckpointNamespace, Name: "conversation-" + hex.EncodeToString(digest[:])}
}

func ValidHumanOptions(options []string) bool {
	if len(options) < 2 || len(options) > 8 {
		return false
	}
	for i, s := range options {
		if len(s) > 64 || !ValidName(s) || slices.Contains(options[:i], s) {
			return false
		}
	}
	return true
}

func (p *HumanQuestionPolicy) Validate(run, stage string, resume *WorkerCheckpoint, template ResolvedAgentTemplate, session WorkerSessionMode, management WorkerContextManagement, incompatible bool) error {
	if p == nil && resume == nil {
		return nil
	}
	if p == nil && resume != nil && !incompatible && ValidResourceID(run) && ValidResourceID(stage) {
		ref := resume.Artifact
		own := CheckpointBinding(run, stage)
		if ref.Validate() != nil || ref.Namespace != own.Namespace || !contextName.MatchString(ref.Name) ||
			!(resume.Mode == CaptureContext && ref.Equal(own) ||
				(resume.Mode == ForkContext || resume.Mode == JoinContext) && ref.Revision != nil && ref.Name != own.Name) {
			return Invalidf("invalid fork assignment")
		}
		return ValidateForkWorker(template, session, management, resume.IsBranch())
	}
	if p == nil || !ValidResourceID(p.SourceStageExecutionID) || !ValidResourceID(run) || !ValidResourceID(stage) || incompatible {
		return Invalidf("invalid author assignment")
	}
	if err := ValidateQuestionAuthor(p.Options, template, session, management); err != nil {
		return err
	}
	if p.SourceStageExecutionID == stage && resume == nil {
		return nil
	}
	expected := CheckpointBinding(run, p.SourceStageExecutionID)
	if p.SourceStageExecutionID == stage || resume == nil || resume.Mode != "resume" && (resume.Mode != ResumeAndAsk || management.IsCompact()) || resume.Artifact.ValidateExact() != nil ||
		resume.Artifact.Namespace != expected.Namespace || resume.Artifact.Name != expected.Name {
		return Invalidf("invalid Worker checkpoint target")
	}
	return nil
}

func ValidateQuestionAuthor(options []string, template ResolvedAgentTemplate, session WorkerSessionMode, management WorkerContextManagement) error {
	if !ValidHumanOptions(options) ||
		session != WorkerSessionIsolated || !(management.Strategy == ContextStrategyNone ||
		management.IsCompact() && management.WorkerCompaction != nil && !management.IncludeReasoning) ||
		template.Runtime != (WorkerRuntimeRef{RuntimeID: "adk", Version: "1"}) || template.Summarizer != nil || len(template.Skills) != 0 {
		return Invalidf("invalid isolated author question policy")
	}
	for _, sel := range template.Toolsets {
		for _, tool := range sel.Tools {
			if sel.Ref.Version != "1" || !(sel.Ref.ToolsetID == "run-artifacts" && (tool == "read_artifact" || tool == "list_artifacts" || tool == "write_artifact") || sel.Ref.ToolsetID == "text-artifacts" && tool == "write_text_artifact") {
				return Invalidf("unsupported checkpoint tool")
			}
		}
	}
	return nil
}

const PauseSummary = "Owner input requested"

type WorkerPause struct {
	Artifact     ArtifactRef `json:"artifact" strictjson:"required"`
	InvocationID string      `json:"invocationId" strictjson:"required"`
}

func (p *WorkerPause) Clone() *WorkerPause {
	if p == nil {
		return nil
	}
	return &WorkerPause{Artifact: p.Artifact.Clone(), InvocationID: p.InvocationID}
}

func (p *WorkerPause) Valid() bool {
	return p != nil && ValidBoundedOpaqueWorkerID(p.InvocationID) && p.Artifact.ValidateExact() == nil && p.Artifact.Namespace == artifactpolicy.CheckpointNamespace
}
