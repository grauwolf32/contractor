package scheduler

import (
	"context"
	"errors"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/blob"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/configload"
	"github.com/grauwolf32/contractor/internal/configtest"
	"github.com/grauwolf32/contractor/internal/contracts"
	persistencepostgres "github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/grauwolf32/contractor/internal/planner"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/grauwolf32/contractor/internal/stageresult"
	"github.com/jackc/pgx/v5/pgconn"
)

func configureSummaryWorkflow(t *testing.T, workflow *resolved.ResolvedWorkflow) {
	t.Helper()
	workflow.MaxSubtasks = 64
	for name, stage := range workflow.Stages {
		stage.MaxSubtasks = workflow.MaxSubtasks
		workflow.Stages[name] = stage
	}
	catalog, _, err := configload.LoadUnionReadOnly(configtest.CopyWithPolicies(t, "../../testdata/configs"), filepath.Join(t.TempDir(), "managed"))
	if err != nil {
		t.Fatal(err)
	}
	policy, err := catalog.ModelPolicy("test-planner@1")
	if err != nil {
		t.Fatal(err)
	}
	stage := workflow.Stages[workflow.EntryStage]
	binding := stage.Agents["builder"]
	worker := stage.ExecutionConfig.Agents["builder"]
	worker.ModelPolicy.ContextWindowTokens = 131072
	stage.ExecutionConfig.Agents["builder"] = worker
	summaryPolicy := worker.ModelPolicy.Clone()
	summaryPolicy.MaxModelCalls, summaryPolicy.MaxToolCalls, summaryPolicy.MaxWorkerCalls = 1, 0, 0
	binding.Template.Summarizer = &contracts.WorkerSummarizerConfig{ContextWindowRatio: 0.9}
	worker.SummarizerModelPolicy = &summaryPolicy
	worker.Origins.SummarizerModelPolicy = "workflow.executionConfig.workers"
	stage.ExecutionConfig.Agents["builder"] = worker
	stage.Agents["builder"] = binding
	stage.On.Failed = resolved.TransitionAction{Kind: resolved.TransitionFail}
	stage.On.Interrupted = resolved.TransitionAction{Kind: resolved.TransitionFail}
	gateway := *worker.LLMGateway
	stage.On.Summarized = &resolved.TransitionAction{
		Kind: resolved.TransitionEscalate,
		Escalate: &resolved.EscalateTransition{
			MaxAttempts: 1, Planner: &resolved.PlannerRef{PlannerID: "streamline", Version: "1"}, DeadlineSeconds: 10,
			ExecutionConfig: resolved.ResolvedEscalationExecutionConfig{
				Override: resolved.ResolvedStageExecutionConfigOverride{
					Planner: &resolved.ResolvedExecutionSelectionOverride{ModelPolicy: &policy, LLMGateway: &gateway},
				},
			},
		},
	}
	workflow.Stages[workflow.EntryStage] = stage
	if err := resolved.ResolveEscalationVariants(workflow); err != nil {
		t.Fatal(err)
	}
}

func summarizedCandidate() stageresult.StageContentResult {
	result := failedStageResult(stageresult.SummaryRequiredCode, false)
	result.Summarized, result.Summary = true, "Partial analysis; write and verify the report."
	return result
}

func TestSchedulerSummaryContinuationPreservesOriginalContextAndRetriesStrategy(t *testing.T) {
	h := newSchedulerHarness(t)
	configureSummaryWorkflow(t, &h.workflow)
	stage := h.workflow.Stages[h.workflow.EntryStage]
	policy := stage.On.Summarized.Escalate
	policy.PlannerContextManagement = &resolved.PlannerContextManagement{
		Strategy:           resolved.PlannerContextCompact,
		Instructions:       contracts.ResolvedInstructions{Ref: "instructions/compact.md", Digest: "sha256:" + strings.Repeat("a", 64), Text: "Preserve decisions and evidence."},
		ContextWindowRatio: 0.75, KeepRecentGroups: 4, MaxCompactions: 8,
	}
	policy.ExecutionConfig.Override.Planner.ModelPolicy.ContextWindowTokens = 131072
	compactor := policy.ExecutionConfig.Override.Planner.ModelPolicy.Clone()
	compactor.MaxModelCalls, compactor.MaxWorkerCalls, compactor.MaxToolCalls = 1, 0, 0
	compactor.MaxTotalTokens = 140000
	policy.ExecutionConfig.Override.Planner.CompactorModelPolicy = &compactor
	if err := resolved.ResolveEscalationVariants(&h.workflow); err != nil {
		t.Fatal(err)
	}
	configureRetryWorkflow(t, h, 3)
	h.planners.results = []stageresult.StageContentResult{summarizedCandidate(), failedStageResult("gateway_unavailable", true), h.planners.result}
	for index := range 3 {
		if worked, err := h.scheduler.RunOnce(t.Context()); !worked || err != nil {
			t.Fatalf("pass %d: %v %v", index, worked, err)
		}
		want := 1
		if index > 0 {
			want++ // the continuation and its retry both need a Planner executor
		}
		if h.allocator.reserveCalls != index+1 || h.workers.prepareCalls != index+1 ||
			len(h.workers.preparedReservations[index]) != want || len(h.planners.invocation.Workers) != 1 ||
			(h.planners.invocation.RuntimeExecutor != nil) != (index > 0) {
			t.Fatalf("pass %d did not use a single role-correct placement", index)
		}
		if index == 0 {
			source, target := h.store.stages[0], h.store.stages[1]
			if source.AcceptedResult == nil || source.AcceptedResult.SummaryArtifact == nil || target.StageContext.Continuation == nil {
				t.Fatalf("summary was not durably handed off: %+v", h.store.stages)
			}
			h.artifacts.current["run-1/inputs/source"] = "advanced-head"
			if !reflect.DeepEqual(source.StageContext.Artifacts, target.StageContext.Artifacts) ||
				target.ExecutionConfigVariant != runstore.StageExecutionConfigSummaryEscalation {
				t.Fatalf("continuation changed original context: %+v", target)
			}
		}
	}
	if h.store.run.State != runstore.RunSucceeded || len(h.store.stages) != 3 || len(h.artifacts.summaries) != 1 {
		t.Fatalf("continuation/retry result: %s stages=%d summaries=%d", h.store.run.State, len(h.store.stages), len(h.artifacts.summaries))
	}
	for _, attempt := range h.store.stages[1:] {
		stage, err := resolved.DecodeResolvedStageSnapshot(attempt.StageSpecSnapshot)
		if err != nil || stage.MaxSubtasks != h.workflow.MaxSubtasks ||
			!reflect.DeepEqual(stage.PlannerContextManagement, policy.PlannerContextManagement) ||
			stage.ExecutionConfig.Planner.CompactorModelPolicy == nil {
			t.Fatalf("continuation/retry lost its Workflow subtask limit: %v", err)
		}
		if attempt.ExecutionConfigVariant != runstore.StageExecutionConfigSummaryEscalation || *attempt.EscalationOrdinal != 1 ||
			!reflect.DeepEqual(attempt.StageContext, h.store.stages[1].StageContext) {
			t.Fatalf("retry changed strategy/context: %+v", attempt)
		}
	}
	if exists, err := h.store.HasSummaryEscalation(t.Context(), "run-1", h.workflow.EntryStage); err != nil || !exists {
		t.Fatalf("retry lost its escalation root: %v %v", exists, err)
	}
}

func TestSchedulerSummaryWithoutPolicyIsSavedAndFailsNormally(t *testing.T) {
	h := newSchedulerHarness(t)
	h.planners.result = summarizedCandidate()
	if worked, err := h.scheduler.RunOnce(t.Context()); !worked || err != nil {
		t.Fatalf("completion: %v %v", worked, err)
	}
	if h.store.run.State != runstore.RunFailed || h.store.run.StateReason.Code != stageresult.SummaryRequiredCode ||
		len(h.store.stages) != 1 || len(h.artifacts.summaries) != 1 || h.store.stages[0].AcceptedResult.SummaryArtifact == nil {
		t.Fatalf("summary without policy was lost or escalated: %+v", h.store.stages)
	}
}

func TestSchedulerSummaryPublicationCannotTurnResultOverflowIntoAnEndlessRetry(t *testing.T) {
	h := newSchedulerHarness(t)
	candidate := summarizedCandidate()
	base, err := contracts.ResultJSONSize(candidate)
	if err != nil {
		t.Fatal(err)
	}
	candidate.Summary += strings.Repeat("\x01", (stageresult.MaxStageResultBytes-base-16)/6)
	if err := candidate.Validate(); err != nil {
		t.Fatalf("source candidate was not within its bound: %v", err)
	}
	h.planners.result = candidate
	if worked, err := h.scheduler.RunOnce(t.Context()); !worked || err != nil {
		t.Fatalf("overflow remained retryable: %v %v", worked, err)
	}
	if h.store.run.State != runstore.RunFailed || len(h.artifacts.summaries) != 1 ||
		h.store.stages[0].Termination == nil || h.store.stages[0].Termination.Code != "result_contract_violation" ||
		h.store.stages[0].Termination.Retryable {
		t.Fatal("enriched result overflow did not fail permanently while retaining the summary")
	}
}

func TestSchedulerSummarySourceAndRetryLineageRejectCorruption(t *testing.T) {
	h := newSchedulerHarness(t)
	configureSummaryWorkflow(t, &h.workflow)
	installHarnessWorkflow(t, h)
	h.planners.result = summarizedCandidate()
	if _, err := h.scheduler.RunOnce(t.Context()); err != nil {
		t.Fatal(err)
	}
	source, target := h.store.stages[0], h.store.stages[1]
	for _, corrupt := range []func(*runstore.StageExecution){
		func(e *runstore.StageExecution) { e.StageContext.Continuation.Summary = "changed" },
		func(e *runstore.StageExecution) { e.StageContext.Parameters["objective"] = "broader scope" },
		func(e *runstore.StageExecution) { *e.StageContext.Artifacts["source"].Artifact.Revision = "new" },
		func(e *runstore.StageExecution) { e.StageContext.Continuation.SourceStageExecutionID = "missing" },
		func(e *runstore.StageExecution) { e.PreviousExecutionID = stringPointer("missing-parent") },
		func(e *runstore.StageExecution) { e.Attempt++ },
	} {
		changed := target
		changed.StageContext = target.StageContext.Clone()
		corrupt(&changed)
		if err := h.scheduler.validateSummarySource(t.Context(), h.store.run, changed); !errors.Is(err, errInvalidRunState) {
			t.Fatalf("corruption accepted: %v", err)
		}
	}
	target.State = runstore.StageFailed
	retry := target
	retry.StageExecutionID, retry.PreviousExecutionID, retry.Attempt = "retry", &target.StageExecutionID, target.Attempt+1
	retry.StageContext = target.StageContext.Clone()
	h.store.stages = []runstore.StageExecution{source, target, retry}
	if err := h.scheduler.validateSummarySource(t.Context(), h.store.run, retry); err != nil {
		t.Fatalf("valid retry rejected: %v", err)
	}
	h.store.stages[2].Attempt++
	if err := h.scheduler.validateSummarySource(t.Context(), h.store.run, h.store.stages[2]); !errors.Is(err, errInvalidRunState) {
		t.Fatalf("corrupt lineage admitted: %v", err)
	}
}

func TestSchedulerSummaryDeadlineStartsAtAdmissionForEveryAttempt(t *testing.T) {
	h := newSchedulerHarness(t)
	configureSummaryWorkflow(t, &h.workflow)
	stage := h.workflow.Stages[h.workflow.EntryStage]
	execution := runstore.StageExecution{StageContext: runstore.StageContextSnapshot{Continuation: &stageresult.SummaryContinuation{}}}
	for _, elapsed := range []time.Duration{0, 24 * time.Hour} {
		now := h.clock.now.Add(elapsed)
		h.scheduler.options.Clock = staticClock{now: now}
		if deadline := h.scheduler.stageDeadline(execution, stage); !deadline.Equal(now.Add(10 * time.Second)) {
			t.Fatalf("queue consumed allowance: %v", deadline)
		}
		admitted := now.Add(-time.Second)
		execution.AdmittedAt = &admitted
		if deadline := h.scheduler.stageDeadline(execution, stage); !deadline.Equal(admitted.Add(10 * time.Second)) {
			t.Fatalf("admission allowance: %v", deadline)
		}
		execution.AdmittedAt = nil
	}
	h.scheduler.options.PlannerTimeout = 5 * time.Second
	if deadline := h.scheduler.stageDeadline(execution, stage); !deadline.Equal(h.scheduler.now().Add(5 * time.Second)) {
		t.Fatalf("enclosing timeout was extended: %v", deadline)
	}
}

func TestWorkflowStageDeadlineKeepsAdmissionAndSummaryCap(t *testing.T) {
	h := newSchedulerHarness(t)
	configureSummaryWorkflow(t, &h.workflow)
	stage := h.workflow.Stages[h.workflow.EntryStage]
	stage.StageTimeoutSeconds = 3600
	admitted := h.clock.now
	execution := runstore.StageExecution{AdmittedAt: &admitted}
	for _, elapsed := range []time.Duration{0, 31 * time.Minute, 2 * time.Hour} {
		h.scheduler.options.Clock = staticClock{now: admitted.Add(elapsed)}
		if got := h.scheduler.stageDeadline(execution, stage); !got.Equal(admitted.Add(time.Hour)) {
			t.Fatalf("recovery reset or capped explicit allowance: %v", got)
		}
	}
	// A fresh admitted attempt gets its own full allowance; old admission is
	// never reused for a retry or manual resume.
	fresh := admitted.Add(2 * time.Hour)
	execution.AdmittedAt = &fresh
	if got := h.scheduler.stageDeadline(execution, stage); !got.Equal(fresh.Add(time.Hour)) {
		t.Fatalf("fresh attempt allowance = %v", got)
	}
	execution.StageContext.Continuation = &stageresult.SummaryContinuation{}
	if got := h.scheduler.stageDeadline(execution, stage); !got.Equal(fresh.Add(10 * time.Second)) {
		t.Fatalf("summary cap lost: %v", got)
	}
	stage.On.Summarized.Escalate.DeadlineSeconds = 7200
	if got := h.scheduler.stageDeadline(execution, stage); !got.Equal(fresh.Add(time.Hour)) {
		t.Fatalf("summary extended Workflow allowance: %v", got)
	}
}

func TestSummaryPublicationRetriesOnlyKnownTransientFailures(t *testing.T) {
	for _, err := range []error{context.Canceled, context.DeadlineExceeded, blob.ErrIO, pgconn.ErrConnClosed, &pgconn.PgError{Code: persistencepostgres.SQLStateSerializationFailure}, &pgconn.PgError{Code: persistencepostgres.SQLStateConnectionFailure}} {
		if !summaryPublicationRetryable(err) {
			t.Fatalf("transient error rejected: %v", err)
		}
	}
	for _, err := range []error{errors.New("unclassified"), artifacts.ErrInvalidScope, artifacts.ErrInvalidName, artifacts.ErrInvalidMediaType,
		artifacts.ErrVersionedWriteTarget, blob.ErrIntegrity, artifacts.ErrScopeDeleting, blob.ErrBackend,
		blob.ErrMissing, artifacts.ErrRunRevisionLimit, errSummaryArtifactConflict} {
		if summaryPublicationRetryable(err) {
			t.Fatalf("permanent error retried: %v", err)
		}
	}
}

// The Scheduler follows the retryability of the error a Planner returns when
// it cannot record its outcome (PLN-R106): an unwritten summarized Worker
// result ends the Stage without a retry, a saved summary or a continuation,
// while an unwritten successful candidate is retried.
func TestSchedulerUnwrittenPlannerOutcomeFollowsItsRetryability(t *testing.T) {
	for _, test := range []struct {
		name       string
		summarized bool
		retryable  bool
	}{
		{name: "summarized Worker result", summarized: true, retryable: false},
		{name: "successful candidate", retryable: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			h := newSchedulerHarness(t)
			configureSummaryWorkflow(t, &h.workflow)
			configureRetryWorkflow(t, h, 3)
			candidate := h.planners.result.Clone()
			if test.summarized {
				candidate = summarizedCandidate()
			}
			h.planners.runErrors = []error{planner.CompletionWriteError(
				planner.Completion{Result: &candidate}, errors.New("database write failed"),
			)}
			if worked, err := h.scheduler.RunOnce(t.Context()); !worked || err != nil {
				t.Fatalf("RunOnce = (%t, %v)", worked, err)
			}
			source := h.store.stages[0]
			if source.Termination == nil || source.Termination.Code != "planner_session_unavailable" ||
				source.Termination.Retryable != test.retryable || len(h.artifacts.summaries) != 0 ||
				h.planners.runCalls != 1 {
				t.Fatalf("termination = %+v, summaries = %d, Planner runs = %d",
					source.Termination, len(h.artifacts.summaries), h.planners.runCalls)
			}
			if test.retryable {
				if len(h.store.stages) != 2 || h.store.stages[1].StageContext.Continuation != nil ||
					h.store.stages[1].ExecutionConfigVariant != runstore.StageExecutionConfigBase {
					t.Fatalf("retryable outcome was not retried as the same Stage: %+v", h.store.stages)
				}
				return
			}
			if h.store.run.State != runstore.RunFailed || len(h.store.stages) != 1 {
				t.Fatalf("final outcome: Run %s with %d StageExecutions", h.store.run.State, len(h.store.stages))
			}
		})
	}
}
