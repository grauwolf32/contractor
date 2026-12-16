package planner

import (
	"context"
	"fmt"
	"time"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/llmgateway"
	"github.com/grauwolf32/contractor/internal/contracts/reporting"
	"github.com/grauwolf32/contractor/internal/stageresult"
	"github.com/grauwolf32/contractor/internal/telemetry"
)

// StageContext is the immutable input snapshot visible to one Planner
// invocation. A nil artifact records an explicitly absent optional binding.
type StageContext struct {
	Parameters   map[string]string
	Artifacts    map[string]*contracts.ArtifactRef
	Continuation *stageresult.SummaryContinuation
}

// Invocation contains only Stage-local semantic input and already prepared
// Workers. It deliberately has no capacity or Runtime Agent selection API.
type Invocation struct {
	// A live owner reply continues the recorded passthrough request once.
	HoldAuthor       bool
	LiveAuthor       *SessionIdentity
	CoveredReply     string
	RuntimeExecutor  *contracts.WorkerHandle
	StageExecutionID string
	// SchedulerClaimID fences scan job intents against durable Run ownership.
	SchedulerClaimID string
	RunID            string
	Stage            resolved.ResolvedStage
	Context          StageContext
	Workers          map[string]contracts.WorkerHandle
	ModelAccess      *ModelAccess
	Instrumentation  telemetry.PlannerInstrumentation
	Deadline         time.Time
}

func InvocationInstrumentation(invocation Invocation) telemetry.PlannerInstrumentation {
	if invocation.Instrumentation == nil {
		return telemetry.NoopPlannerInstrumentation()
	}
	return invocation.Instrumentation
}

// ModelAccess carries the non-secret selection verified against the Planner
// allocation. Only the prepared Runtime executor receives the inference token.
type ModelAccess struct {
	ModelPolicy contracts.ResolvedModelPolicy
	LLMGateway  llmgateway.ResolvedLLMGatewayConfig
	Credential  *llmgateway.LLMCredentialRef
}

type ArtifactMetadata struct {
	MediaType string
}

// ArtifactInspector resolves metadata for an exact ref inside one RunScope.
// The Planner never receives artifact bytes through this interface. An error
// that artifacts.IsExactReferenceRejection reports rejects the ref, and
// inspecting it again gives the same answer; any other error leaves the ref
// unverified (PLN-R118).
type ArtifactInspector interface {
	Inspect(context.Context, string, contracts.ArtifactRef) (ArtifactMetadata, error)
}

// WorkerInvoker is the framework-neutral A2A boundary used by Planner code.
type WorkerInvoker interface {
	Invoke(
		context.Context,
		string,
		contracts.WorkerHandle,
		contracts.StageContentRequest,
	) (contracts.WorkerCompletion, error)
}

// WorkerStateReader is the framework-neutral live-State boundary used only by
// modeled Planner projections. Implementations own physical Runtime routing;
// callers supply a previously validated WorkerHandle and an optional strong
// ETag, never a model-selected URL or allocation identity. A returned Snapshot
// has passed AgentStateSnapshot.Validate and belongs to the caller: the reader
// keeps no reference to it. A Runtime failure is a
// *reporting.WorkerStateReadError.
type WorkerStateReader interface {
	ReadWorkerState(context.Context, contracts.WorkerHandle, string) (reporting.WorkerStateReadResult, error)
}

type SessionIdentity struct {
	SessionID        string
	StageExecutionID string
	InvocationID     string
}

type Completion struct {
	Pause   *contracts.WorkerPause          `json:"pause,omitempty"`
	Result  *stageresult.StageContentResult `json:"result,omitempty"`
	Failure *Failure                        `json:"failure,omitempty"`
}

// SessionStart grants invocation ownership only for a newly created durable
// session. A completed session instead returns its recorded completion.
type SessionStart struct {
	Identity   SessionIdentity
	Invoke     bool
	Completion *Completion
}

// RequestFacts is the bounded audit representation of one Worker request.
// Parameter values, objective text, instruction text, and artifact bytes are
// intentionally absent.
type RequestFacts struct {
	Bindings           []string
	ObjectiveDigest    string
	InstructionsDigest string
	ParameterNames     []string
	Artifacts          map[string]contracts.ArtifactRef
}

type SessionService interface {
	Begin(context.Context, string) (SessionStart, error)
	RecordRequest(context.Context, SessionIdentity, RequestFacts) error
	Complete(context.Context, SessionIdentity, Completion) error
}

// PlannerEventKind is the closed public fact vocabulary emitted by modeled
// Planners. Generic ADK payloads and model text are not event kinds.
type PlannerEventKind string

const (
	PlannerEventStarted           PlannerEventKind = "planner.started"
	PlannerEventRequestRecorded   PlannerEventKind = "planner.request_recorded"
	PlannerEventActivity          PlannerEventKind = "planner.activity"
	PlannerEventPlanChanged       PlannerEventKind = "planner.plan_changed"
	PlannerEventCurrentChanged    PlannerEventKind = "planner.current_changed"
	PlannerEventDispatchSelected  PlannerEventKind = "planner.dispatch_selected"
	PlannerEventDispatchStarted   PlannerEventKind = "planner.dispatch_started"
	PlannerEventDispatchCompleted PlannerEventKind = "planner.dispatch_completed"
	PlannerEventFinishRequested   PlannerEventKind = "planner.finish_requested"
	PlannerEventCompleted         PlannerEventKind = "planner.completed"
	PlannerEventFailed            PlannerEventKind = "planner.failed"
)

// PlannerPlanTransition compares one authoritative durable plan revision with
// its proposed successor. ExpectedRevision is the caller's compare value.
type PlannerPlanTransition struct {
	Kind             PlannerEventKind
	ExpectedRevision uint64
	Plan             PlannerPlanProjection
}

// PlannerFact is a bounded event that does not itself change the plan. Key is
// a stable adapter-generated idempotency identity, never model-provided text.
type PlannerFact struct {
	Kind         PlannerEventKind
	Key          string
	PlanRevision uint64
	SubtaskID    string
	CallID       string
	WorkerName   string
	Outcome      string
	Code         string
}

// PlanSessionService is the modeled-Planner extension of SessionService.
// Passthrough does not create a subtask plan and only needs SessionService.
type PlanSessionService interface {
	RecordActivity(context.Context, SessionIdentity, Activity) error
	SessionService
	RecordPlan(context.Context, SessionIdentity, PlannerPlanTransition) error
	RecordFact(context.Context, SessionIdentity, PlannerFact) error
}

type Planner interface {
	Run(context.Context) (stageresult.StageContentResult, error)
}

// ReportProvider exposes telemetry collected by a Planner implementation after
// Run returns. Scheduler treats it as best-effort and never as semantic input.
type ReportProvider interface {
	ExecutionReport() (reporting.ExecutionReport, bool)
}

type Factory interface {
	Ref() string
	Create(Invocation) (Planner, error)
}

// Activity is the bounded, content-free projection of one confirmed model/tool
// operation. Arguments and conversation text never enter this type.
type Activity struct {
	Kind              string   `json:"kind"`
	Author            string   `json:"author"`
	FunctionCalls     []string `json:"functionCalls"`
	FunctionResults   []string `json:"functionResults"`
	InputTokens       int64    `json:"inputTokens,omitempty"`
	OutputTokens      int64    `json:"outputTokens,omitempty"`
	SkipSummarization bool     `json:"skipSummarization,omitempty"`
	Escalate          bool     `json:"escalate,omitempty"`
	Truncated         bool     `json:"truncated,omitempty"`
}

func (a Activity) Validate() error {
	if a.Kind != "adk_event" || (a.Author != "streamline_planner" && a.Author != "router_planner") || len(a.FunctionCalls) > 32 || len(a.FunctionResults) > 32 || a.InputTokens < 0 || a.OutputTokens < 0 {
		return fmt.Errorf("invalid Planner activity")
	}
	for _, names := range [][]string{a.FunctionCalls, a.FunctionResults} {
		for _, name := range names {
			if len(name) == 0 || len(name) > 128 {
				return fmt.Errorf("invalid Planner activity function")
			}
		}
	}
	return nil
}
