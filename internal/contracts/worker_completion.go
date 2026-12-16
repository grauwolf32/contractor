package contracts

import (
	"regexp"
	"strings"
	"unicode/utf8"

	artifactpolicy "github.com/grauwolf32/contractor/internal/artifacts/policy"
)

const (
	WorkerObservationProfileLeanV1 = "lean@1"
	MaxWorkerResultBytes           = 64 * 1024
	MaxWorkerFailureMessageBytes   = 4 * 1024
	MaxWorkerResultArtifacts       = 128
	MaxWorkerObservationTools      = 256
	MaxWorkerFilesRead             = 25
	MaxWorkerCompletionBytes       = 256 * 1024
)

var (
	workerSubtaskIDPattern = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$`)
	workerFailureCode      = regexp.MustCompile(`^[a-z][a-z0-9_]{0,63}$`)
)

// ToolObservationCount is a content-free, Runtime-authored aggregate for one
// model-visible tool name.
type ToolObservationCount struct {
	Calls    uint64 `json:"calls" strictjson:"required"`
	Failures uint64 `json:"failures" strictjson:"required"`
}

// WorkspaceObservationSummary is the bounded lean@1 projection attached by
// Runtime. Detailed live paths remain in allocation-local Worker State.
type WorkspaceObservationSummary struct {
	ScopedFiles        uint64   `json:"scopedFiles" strictjson:"required"`
	ScopeComplete      bool     `json:"scopeComplete" strictjson:"required"`
	DiscoveredFiles    uint64   `json:"discoveredFiles" strictjson:"required"`
	ReadFiles          uint64   `json:"readFiles" strictjson:"required"`
	MatchedFiles       uint64   `json:"matchedFiles" strictjson:"required"`
	ModifiedFiles      uint64   `json:"modifiedFiles" strictjson:"required"`
	DetailComplete     bool     `json:"detailComplete" strictjson:"required"`
	UnreadFiles        *uint64  `json:"unreadFiles,omitempty"`
	FilesRead          []string `json:"filesRead" strictjson:"required"`
	FilesReadTruncated bool     `json:"filesReadTruncated" strictjson:"required"`
}

// WorkerObservations is authored only by Runtime, never by the Worker model.
type WorkerObservations struct {
	Profile   string                          `json:"profile" strictjson:"required"`
	Tools     map[string]ToolObservationCount `json:"tools" strictjson:"required"`
	Workspace *WorkspaceObservationSummary    `json:"workspace,omitempty"`
	Truncated bool                            `json:"truncated" strictjson:"required"`
}

// WorkerResult is the trusted semantic success returned to Planner.
type WorkerResult struct {
	SubtaskID    string                 `json:"subtaskId" strictjson:"required"`
	Result       string                 `json:"result" strictjson:"required"`
	Observations WorkerObservations     `json:"observations" strictjson:"required"`
	Artifacts    map[string]ArtifactRef `json:"artifacts" strictjson:"required"`
	Summarized   bool                   `json:"summarized" strictjson:"required"`
}

// WorkerFailure describes a technical Runtime/tool/provider/contract failure.
// It is not a model-authored semantic Stage outcome.
type WorkerFailure struct {
	Code      string `json:"code" strictjson:"required"`
	Message   string `json:"message" strictjson:"required"`
	Retryable bool   `json:"retryable" strictjson:"required"`
}

// WorkerCompletion is the strict private A2A response shared by Go and Python.
// Exactly one of Result and Failure is present. Every integer in it, the
// stateRevision and each observation count, is at most MaxExactInteger: the
// A2A DataPart carries numbers as doubles, so a larger value would arrive
// rounded (WRK-R164).
type WorkerCompletion struct {
	Pause         *ArtifactRef   `json:"pause,omitempty"`
	APIVersion    string         `json:"apiVersion" strictjson:"required"`
	Result        *WorkerResult  `json:"result,omitempty"`
	Failure       *WorkerFailure `json:"failure,omitempty"`
	InvocationID  string         `json:"invocationId" strictjson:"required"`
	StateRevision uint64         `json:"stateRevision" strictjson:"required"`
}

func (c ToolObservationCount) validate() error {
	if c.Calls > MaxExactInteger || c.Failures > MaxExactInteger {
		return Invalidf("Worker observation counts must not exceed 2^53-1")
	}
	if c.Failures > c.Calls {
		return Invalidf("Worker observation failures exceed calls")
	}
	return nil
}

func (s WorkspaceObservationSummary) validate() error {
	for _, count := range []uint64{s.ScopedFiles, s.DiscoveredFiles, s.ReadFiles, s.MatchedFiles, s.ModifiedFiles} {
		if count > MaxExactInteger {
			return Invalidf("Worker workspace observation counts must not exceed 2^53-1")
		}
	}
	if s.UnreadFiles != nil && *s.UnreadFiles > MaxExactInteger {
		return Invalidf("Worker workspace observation counts must not exceed 2^53-1")
	}
	if s.FilesRead == nil || len(s.FilesRead) > MaxWorkerFilesRead {
		return Invalidf("Worker filesRead must be a non-null list of at most %d paths", MaxWorkerFilesRead)
	}
	seen := make(map[string]struct{}, len(s.FilesRead))
	for _, path := range s.FilesRead {
		if path == "" {
			return Invalidf("Worker observed workspace path must not be empty")
		}
		if err := validateWorkspaceTarget(path); err != nil {
			return Invalidf("Worker observed workspace path is invalid")
		}
		if _, exists := seen[path]; exists {
			return Invalidf("Worker filesRead paths must be unique")
		}
		seen[path] = struct{}{}
	}
	if uint64(len(s.FilesRead)) > s.ReadFiles {
		return Invalidf("Worker filesRead detail exceeds readFiles")
	}
	if s.FilesReadTruncated != (uint64(len(s.FilesRead)) < s.ReadFiles) {
		return Invalidf("Worker filesRead truncation is inconsistent")
	}
	coverageComplete := s.ScopeComplete && s.DetailComplete
	if coverageComplete != (s.UnreadFiles != nil) {
		return Invalidf("Worker unreadFiles completeness is inconsistent")
	}
	if s.UnreadFiles != nil && *s.UnreadFiles > s.ScopedFiles {
		return Invalidf("Worker unreadFiles exceeds scopedFiles")
	}
	return nil
}

func (o WorkerObservations) validate() error {
	if o.Profile != WorkerObservationProfileLeanV1 {
		return Invalidf("unknown Worker observation profile")
	}
	if o.Tools == nil || len(o.Tools) > MaxWorkerObservationTools {
		return Invalidf("Worker observation tools must be a non-null bounded map")
	}
	for name, count := range o.Tools {
		if len(name) > 128 || !ValidIdentifier(name) {
			return Invalidf("Worker observation tool name is invalid")
		}
		if err := count.validate(); err != nil {
			return err
		}
	}
	if o.Workspace != nil {
		if err := o.Workspace.validate(); err != nil {
			return err
		}
		if (!o.Workspace.ScopeComplete || !o.Workspace.DetailComplete ||
			o.Workspace.FilesReadTruncated) && !o.Truncated {
			return Invalidf("Worker observation truncation is inconsistent")
		}
	}
	return nil
}

func (r WorkerResult) validate() error {
	if err := ValidateWorkerSubtaskID(r.SubtaskID); err != nil {
		return err
	}
	if !utf8.ValidString(r.Result) || strings.TrimSpace(r.Result) == "" ||
		len([]byte(r.Result)) > MaxWorkerResultBytes {
		return Invalidf("Worker result must contain 1..%d UTF-8 bytes", MaxWorkerResultBytes)
	}
	if err := r.Observations.validate(); err != nil {
		return err
	}
	if r.Artifacts == nil || len(r.Artifacts) > MaxWorkerResultArtifacts {
		return Invalidf("Worker result artifacts must be a non-null bounded map")
	}
	for slot, ref := range r.Artifacts {
		if err := ValidateOpaqueID("Worker result artifact slot", slot); err != nil {
			return err
		}
		if err := ref.ValidateExact(); err != nil {
			return err
		}
		if isReservedWorkerResultBinding(ref.Namespace, ref.Name) {
			return Invalidf("Worker result artifact identifies a reserved binding")
		}
	}
	return nil
}

func (f WorkerFailure) validate() error {
	if !workerFailureCode.MatchString(f.Code) {
		return Invalidf("Worker failure code is invalid")
	}
	if !utf8.ValidString(f.Message) || strings.TrimSpace(f.Message) == "" ||
		len([]byte(f.Message)) > MaxWorkerFailureMessageBytes {
		return Invalidf("Worker failure message must contain 1..%d UTF-8 bytes", MaxWorkerFailureMessageBytes)
	}
	return nil
}

func (c WorkerCompletion) Validate() error {
	if err := ValidateAPIVersion(c.APIVersion); err != nil {
		return err
	}
	if c.Pause != nil && (c.Pause.ValidateExact() != nil || c.Pause.Namespace != artifactpolicy.CheckpointNamespace || c.Result == nil || c.Result.Result != PauseSummary && c.Result.Result != ForkSummary || c.Result.Summarized || len(c.Result.Artifacts) != 0) {
		return Invalidf("invalid Worker pause")
	}
	if (c.Result == nil) == (c.Failure == nil) {
		return Invalidf("WorkerCompletion requires exactly one result or failure")
	}
	if c.Result != nil {
		if err := c.Result.validate(); err != nil {
			return err
		}
	} else if err := c.Failure.validate(); err != nil {
		return err
	}
	if !ValidBoundedOpaqueWorkerID(c.InvocationID) {
		return Invalidf("Worker invocationId is invalid")
	}
	if c.StateRevision == 0 || c.StateRevision > MaxExactInteger {
		return Invalidf("Worker stateRevision must be 1..2^53-1")
	}
	size, err := ResultJSONSize(c)
	if err != nil || size > MaxWorkerCompletionBytes {
		return Invalidf("WorkerCompletion exceeds its bounded contract")
	}
	return nil
}

// ValidWorkerFailureCode reports whether value is a bounded snake_case Worker
// failure code, as WorkerFailure and the Worker reports require.
func ValidWorkerFailureCode(value string) bool {
	return workerFailureCode.MatchString(value)
}

// ValidateWorkerSubtaskID checks the subtask ID shared by Stage requests,
// Worker results and Worker State.
func ValidateWorkerSubtaskID(value string) error {
	if !workerSubtaskIDPattern.MatchString(value) {
		return Invalidf("subtaskId is invalid")
	}
	return nil
}

// ValidBoundedOpaqueWorkerID reports whether value is a trimmed opaque Worker
// identifier of 1 through 128 UTF-8 bytes without control separators.
func ValidBoundedOpaqueWorkerID(value string) bool {
	return utf8.ValidString(value) && value == strings.TrimSpace(value) &&
		len([]byte(value)) >= 1 && len([]byte(value)) <= 128 &&
		!strings.ContainsAny(value, "\r\n\t\x00")
}

// isReservedWorkerResultBinding reports whether a Worker result may not name a
// binding: one in a purpose-reserved Namespace or a reserved Memory binding
// (ART-R114, ART-R20), the rule Stage results and the Runtime apply too.
func isReservedWorkerResultBinding(namespace, name string) bool {
	return artifactpolicy.IsPurposeReservedNamespace(namespace) ||
		artifactpolicy.IsReservedMemoryBinding(namespace, name)
}
