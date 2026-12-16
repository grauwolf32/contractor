package scheduler

import (
	"context"
	"errors"
	"fmt"
	"sort"
	"strings"

	"github.com/grauwolf32/contractor/internal/artifactops"
	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/blob"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/controlplane"
	"github.com/grauwolf32/contractor/internal/helpers/clone"
	persistencepostgres "github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/grauwolf32/contractor/internal/planner"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/grauwolf32/contractor/internal/stageresult"
)

// enterFinalizing validates and fences before the atomic candidate transition.
func (s *Scheduler) enterFinalizing(ctx context.Context, run runstore.WorkflowRun, workflow executableWorkflow, execution runstore.StageExecution, reservations []controlplane.Reservation, candidate stageresult.StageContentResult) error {
	s.endModelRoutes(run.RunID, execution.StageExecutionID)
	var gateTarget resolved.Selection
	validation := workflow
	if workflow.pause != nil && workflow.stage.CanAskHuman() && candidate.Summary == contracts.PauseSummary && candidate.Outcome == stageresult.StageSucceeded && !candidate.Summarized && len(candidate.Artifacts) == 0 {
		validation.stage.Result.Artifacts = map[string]resolved.ArtifactSlot{}
		validation.stage.WorkflowOutputs = nil
	}
	if workflow.stage.Fork.Capture() && candidate.Outcome == stageresult.StageSucceeded && (workflow.pause == nil || candidate.Summary != contracts.ForkSummary) {
		return s.beginAbort(ctx, run, workflow, execution, reservations, planner.Failure{Code: "invalid_worker_result", Message: "Missing settled conversation"})
	}
	err := s.validateCandidate(ctx, run.RunID, validation, candidate)
	if err == nil {
		gateTarget, err = s.resultGateTarget(ctx, run, execution, workflow.stage, candidate)
	}
	if err != nil {
		failure := planner.Failure{
			Code: "result_contract_violation", Message: "Stage candidate violates the Stage result contract", Retryable: false,
		}
		var unavailable *candidateVerificationError
		if errors.As(err, &unavailable) {
			failure = planner.Failure{
				Code: "result_verification_unavailable", Message: "Stage result artifact metadata could not be verified", Retryable: true,
			}
		}
		return s.beginAbort(ctx, run, workflow, execution, reservations, failure)
	}
	if candidate.Summarized {
		namespace := ""
		for _, binding := range workflow.stage.Agents {
			namespace = binding.Namespace
		}
		publicationContext, cancelPublication := context.WithTimeout(ctx, s.options.OperationTimeout)
		ref, err := s.artifacts.SaveSummary(publicationContext, run.RunID, namespace, execution.StageExecutionID, candidate.Summary)
		cancelPublication()
		if err != nil {
			if !summaryPublicationRetryable(err) {
				return s.beginAbort(ctx, run, workflow, execution, reservations, planner.Failure{
					Code: "summary_publication_failed", Message: "Worker summary could not be published", Retryable: false,
				})
			}
			return planner.NewError("summary_publication_unavailable", "Worker summary publication is unavailable", true, err)
		}
		if err := ref.ValidateExact(); err != nil || ref.Namespace != namespace ||
			ref.Name != stageresult.SummaryArtifactPrefix+execution.StageExecutionID {
			return s.failInvalidRunState(ctx, run.RunID, fmt.Errorf("summary publication returned an invalid reference"))
		}
		candidate = candidate.Clone()
		candidate.SummaryArtifact = &ref
		if err := candidate.Validate(); err != nil {
			return s.beginAbort(ctx, run, workflow, execution, reservations, planner.Failure{
				Code: "result_contract_violation", Message: "Saved summary exceeds the Stage result contract", Retryable: false,
			})
		}
	}
	if err := s.fenceRecordedAllocations(ctx, execution.StageExecutionID, reservations); err != nil {
		return s.beginAbort(ctx, run, workflow, execution, reservations, planner.Failure{
			Code: "allocation_fence_failed", Message: "Stage allocations could not be write-fenced", Retryable: true,
		})
	}
	finalizationID, err := s.newID("finalization_")
	if err != nil {
		return err
	}
	deadline := s.now().Add(s.options.FinalizationTimeout)
	transitionContext, cancelTransition := context.WithTimeout(ctx, s.options.OperationTimeout)
	completionCode := "planner_completed"
	if workflow.stage.Operation != nil {
		completionCode = "server_operation_completed"
	}
	err = s.persistence.EnterFinalizingWithResult(transitionContext, runstore.EnterFinalizingParams{
		Pause: workflow.pause, ActiveDeadline: s.stageDeadline(execution, workflow.stage),
		StageExecutionID:    execution.StageExecutionID,
		ResultSchemaVersion: contracts.APIVersion,
		Candidate:           candidate,
		FinalizationID:      finalizationID,
		Deadline:            deadline,
		Reason:              runstore.Reason{Code: completionCode},
	})
	cancelTransition()
	if err != nil {
		return err
	}
	execution.State = runstore.StageFinalizing
	execution.CandidateResultSchemaVersion = stringPointer(contracts.APIVersion)
	clonedCandidate := candidate.Clone()
	execution.CandidateResult = &clonedCandidate
	execution.FinalizationID = &finalizationID
	execution.FinalizationDeadline = &deadline
	return s.resumeFinalizing(ctx, run, workflow, execution, reservations, gateTarget)
}

// candidateVerificationError is a failure to verify a candidate artifact
// that leaves it unverified, such as an unavailable store: a later attempt
// may succeed. A rejected exact reference is never one (SCH-R177).
type candidateVerificationError struct{ cause error }

func (e *candidateVerificationError) Error() string { return e.cause.Error() }
func (e *candidateVerificationError) Unwrap() error { return e.cause }

// verificationFailure classifies the failure to resolve an exact candidate
// artifact as the Planners do (artifacts.IsExactReferenceRejection): a
// rejected reference stays a contract violation, any other failure is a
// candidateVerificationError.
func verificationFailure(err error) error {
	if artifacts.IsExactReferenceRejection(err) {
		return err
	}
	return &candidateVerificationError{cause: err}
}

func (s *Scheduler) validateCandidate(
	ctx context.Context,
	runID string,
	workflow executableWorkflow,
	result stageresult.StageContentResult,
) error {
	stage := workflow.stage
	if err := result.Validate(); err != nil {
		return err
	}
	if result.Summarized && (stage.Planner.Selector() != resolved.PassthroughPlanner || len(stage.Agents) != 1) {
		return fmt.Errorf("only a passthrough Worker completion can request summary continuation")
	}
	if result.SummaryArtifact != nil {
		metadata, err := s.artifacts.Resolve(ctx, runID, *result.SummaryArtifact)
		if err != nil {
			return verificationFailure(fmt.Errorf("verify summary artifact: %w", err))
		}
		if !metadata.Ref.SameExact(*result.SummaryArtifact) || metadata.MediaType != "text/plain" {
			return fmt.Errorf("summary artifact differs from its exact text version")
		}
	}
	slots, violation := stage.Result.OrderedSlots(result)
	if violation != nil {
		if violation.MissingRequired {
			return fmt.Errorf("required Stage result artifact %q is missing", violation.Name)
		}
		return fmt.Errorf("undeclared Stage result artifact %q", violation.Name)
	}
	refs := make([]contracts.ArtifactRef, len(slots))
	for i, slot := range slots {
		if slot.Reserved() {
			return fmt.Errorf("Stage result artifact %q identifies a reserved Memory binding", slot.Name)
		}
		refs[i] = slot.Ref
	}
	var resolvedArtifacts []*ResolvedArtifact
	if len(refs) > 0 {
		var err error
		resolvedArtifacts, err = s.artifacts.ResolveBatch(ctx, runID, refs)
		if err != nil {
			return verificationFailure(fmt.Errorf("verify Stage result artifacts: %w", err))
		}
	}
	if len(resolvedArtifacts) != len(slots) {
		return verificationFailure(fmt.Errorf("incomplete Stage result metadata batch"))
	}
	mediaTypes := make(map[string]string, len(slots))
	for i, slot := range slots {
		name, resolvedArtifact := slot.Name, resolvedArtifacts[i]
		if resolvedArtifact == nil {
			return verificationFailure(fmt.Errorf("verify Stage result artifact %q: %w", name, artifacts.ErrArtifactNotFound))
		}
		if !slot.Ref.SameExact(resolvedArtifact.Ref) || !slot.Accepts(resolvedArtifact.MediaType) {
			return fmt.Errorf("Stage result artifact %q differs from its declared exact version or media type", name)
		}
		mediaTypes[name] = resolvedArtifact.MediaType
	}
	if result.Outcome == stageresult.StageSucceeded {
		outputNames := make([]string, 0, len(stage.WorkflowOutputs))
		for outputName := range stage.WorkflowOutputs {
			outputNames = append(outputNames, outputName)
		}
		sort.Strings(outputNames)
		for _, outputName := range outputNames {
			resultName := stage.WorkflowOutputs[outputName]
			slot, declared := workflow.workflow.Outputs[outputName]
			if !declared {
				return fmt.Errorf("mapped Workflow output %q is undeclared", outputName)
			}
			mediaType, present := mediaTypes[resultName]
			if !present {
				if slot.Required {
					return fmt.Errorf("required Workflow output %q has no Stage result", outputName)
				}
				continue
			}
			if !contracts.AcceptsMediaType(slot.MediaTypes, mediaType) {
				return fmt.Errorf("Workflow output %q has incompatible media type", outputName)
			}
		}
	}
	return nil
}

func (s *Scheduler) resultGateTarget(ctx context.Context, run runstore.WorkflowRun, producer runstore.StageExecution, stage resolved.ResolvedStage, result stageresult.StageContentResult) (resolved.Selection, error) {
	if (stage.ResultGate == nil && stage.ActionGate == nil) || result.Outcome != stageresult.StageSucceeded || result.Summarized {
		return resolved.Selection{}, nil
	}
	if stage.CanAskHuman() {
		if len(result.Artifacts) == 0 && result.Summary == contracts.PauseSummary {
			return stage.SelectQuestion()
		}
		return resolved.Selection{}, nil
	}
	var slot string
	if stage.ActionGate != nil {
		slot = stage.ActionGate.Artifact
	} else {
		slot = stage.ResultGate.Artifact
	}
	ref, ok := result.Artifacts[slot]
	if !ok {
		return resolved.Selection{}, fmt.Errorf("resultGate artifact is missing")
	}
	data, err := s.artifacts.ReadExactJSON(ctx, run.RunID, ref, resolved.MaxResultGateBytes)
	if err != nil {
		return resolved.Selection{}, verificationFailure(err)
	}
	if stage.ProposesQuestions() {
		state := producer.StageContext.Artifacts["state"].Artifact
		if state == nil {
			return resolved.Selection{}, fmt.Errorf("proposal has no pinned state")
		}
		stop, err := artifactops.QuestionProposal(data, *state)
		if err != nil {
			return resolved.Selection{}, err
		}
		if stop {
			return resolved.Selection{Next: stage.ResultGate.NextStage}, nil
		}
		return resolved.Selection{Next: stage.On.Succeeded.NextStage}, nil
	}
	return stage.SelectDecision(data, producer.StageExecutionID, run.Parameters)
}

func (s *Scheduler) resumeFinalizing(
	ctx context.Context,
	run runstore.WorkflowRun,
	workflow executableWorkflow,
	execution runstore.StageExecution,
	reservations []controlplane.Reservation,
	gateTarget resolved.Selection,
) error {
	if execution.CandidateResult == nil || execution.FinalizationID == nil ||
		execution.FinalizationDeadline == nil {
		return s.failInvalidRunState(ctx, run.RunID, fmt.Errorf("finalizing StageExecution is incomplete"))
	}
	reservations = s.collectTerminalReports(ctx, run, workflow, execution, reservations)

	stateContext, cancelState := s.terminalOperationContext(ctx)
	state, err := s.store.GetRunState(stateContext, run.RunID)
	cancelState()
	if err != nil {
		return err
	}
	if state == runstore.RunCancelling {
		return s.acceptFinalizingDuringCancellation(ctx, run, execution, reservations)
	}
	action := workflow.stage.On.Succeeded
	retryable := false
	reasonCode := "workflow_succeeded"
	escalationVariant := runstore.StageExecutionConfigBase
	if execution.CandidateResult.Outcome == stageresult.StageFailed {
		action = workflow.stage.On.Failed
		retryable = execution.CandidateResult.Error != nil && execution.CandidateResult.Error.Retryable
		escalationVariant = runstore.StageExecutionConfigFailedEscalation
		reasonCode = "stage_failed"
		if execution.CandidateResult.Error != nil {
			reasonCode = execution.CandidateResult.Error.Code
		}
	}
	if execution.CandidateResult.Summarized && workflow.stage.On.Summarized != nil {
		action = *workflow.stage.On.Summarized
		escalationVariant = runstore.StageExecutionConfigSummaryEscalation
	}
	commitContext, cancelCommit := s.terminalOperationContext(ctx)
	// Only recovery lacks a verified target for a gated success. Re-select
	// from its pinned revision after checking cancellation, within the saved deadline.
	var gateErr error
	if gateTarget.Next == "" {
		gateTarget, gateErr = s.resultGateTarget(commitContext, run, execution, workflow.stage, *execution.CandidateResult)
	}
	if gateErr != nil {
		cancelCommit()
		var unavailable *candidateVerificationError
		if errors.As(gateErr, &unavailable) {
			if execution.FinalizationDeadline.After(s.now()) {
				return gateErr
			}
			// A queue pause may outlive finalization, so a successful exact read
			// can still progress. An unavailable condition cannot renew that budget.
			gateErr = fmt.Errorf("resultGate verification exceeded its finalization deadline: %w", gateErr)
		}
		return s.failInvalidRunState(ctx, run.RunID, gateErr)
	}
	transfer := action.Kind == resolved.TransitionNext && (workflow.stage.Fork != nil || workflow.stage.Operation != nil && workflow.stage.Operation.Ref == contracts.HumanInputOperation && run.WorkerCheckpoint != nil)
	if gateTarget.Next != "" {
		if workflow.stage.CanAskHuman() {
			workflow.stage.WorkflowOutputs = nil
			transfer = true
		}
		workflow.selection = gateTarget
		action = resolved.TransitionAction{Kind: resolved.TransitionNext, NextStage: gateTarget.Next}
	}
	progression, err := s.buildProgression(
		commitContext, run, workflow, execution, action, retryable, reasonCode, escalationVariant,
	)
	if err == nil {
		outputs, checkpoint := documentPublication(run, workflow, execution)
		err = s.persistence.CommitResultProgression(commitContext, ResultProgression{
			checkpoint: checkpoint, workerTransfer: transfer,
			RunID: run.RunID, StageExecutionID: execution.StageExecutionID,
			Result:          execution.CandidateResult.Clone(),
			WorkflowOutputs: clone.Map(workflow.stage.WorkflowOutputs),
			OutputContracts: outputs,
			Progression:     progression,
		})
	}
	cancelCommit()
	if errors.Is(err, errInvalidRunState) || (transfer && errors.Is(err, runstore.ErrInvalid)) {
		// No replay can progress this candidate, such as an escalation
		// history that the budget cannot count, a mapping onto an output
		// the Run already bound at another revision, or an output source
		// revision that no longer exists (ART-R90): end the Run as durable
		// state the Scheduler cannot progress (SCH-R102).
		return s.failInvalidRunState(ctx, run.RunID, err)
	}
	if errors.Is(err, errDocumentConflict) {
		return s.failActiveRun(ctx, run.RunID, "conflict", err)
	}
	if errors.Is(err, errTransientOutputPublication) {
		err = errors.Join(err, s.countTransientOutputPublication(ctx, execution))
	}
	if errors.Is(err, runstore.ErrConflict) {
		stateContext, cancelState := s.terminalOperationContext(ctx)
		state, loadErr := s.store.GetRunState(stateContext, run.RunID)
		cancelState()
		if loadErr == nil && state == runstore.RunCancelling {
			return s.acceptFinalizingDuringCancellation(ctx, run, execution, reservations)
		}
	}
	return s.releaseAfterProgression(execution.StageExecutionID, reservations, err)
}

// countTransientOutputPublication records, as its own store operation, a
// terminal commit that a transient publication failure aborted, so that
// finalization recovery stops attempting publication after LIM-PRJ-4 such
// failures (PRJ-R58). A failure it cannot count, because the database is
// unavailable or the claim was lost, does not consume the bound. A finalizing
// Stage that has since left finalizing needs no count.
func (s *Scheduler) countTransientOutputPublication(ctx context.Context, execution runstore.StageExecution) error {
	operation, cancel := s.terminalOperationContext(ctx)
	defer cancel()
	err := s.store.RecordStageOutputPublicationFailure(operation, execution.RunID, execution.StageExecutionID)
	if errors.Is(err, runstore.ErrConflict) {
		return nil
	}
	return err
}

// buildProgression decides the progression of execution's outcome under
// action, the Transition the Run's pinned Workflow declares for it. A check
// of that durable state, the Transition policy, the Stages it names or the
// escalation history its budget counts, fails as errInvalidRunState, which no
// replay changes; a store failure, such as reading the history, stays an
// ordinary error that a later pass retries.
func (s *Scheduler) buildProgression(
	ctx context.Context,
	run runstore.WorkflowRun,
	workflow executableWorkflow,
	execution runstore.StageExecution,
	action resolved.TransitionAction,
	retryable bool,
	reasonCode string,
	escalationVariant runstore.StageExecutionConfigVariant,
) (StageProgression, error) {
	selected := action
	var nextEscalationOrdinal *int
	var exhaustedEscalationOrdinal *int
	if action.Kind == resolved.TransitionRetry {
		if action.Retry == nil {
			return StageProgression{}, fmt.Errorf("%w: retry Transition has no bounded policy", errInvalidRunState)
		}
		if !retryable || execution.Attempt >= action.Retry.MaxAttempts {
			selected = action.Retry.Then
		}
	}
	if action.Kind == resolved.TransitionEscalate {
		if action.Escalate == nil ||
			(escalationVariant != runstore.StageExecutionConfigFailedEscalation &&
				escalationVariant != runstore.StageExecutionConfigInterruptedEscalation &&
				escalationVariant != runstore.StageExecutionConfigSummaryEscalation) {
			return StageProgression{}, fmt.Errorf(
				"%w: escalate Transition has no bounded policy or outcome identity", errInvalidRunState,
			)
		}
		used := 0
		var err error
		if escalationVariant == runstore.StageExecutionConfigSummaryEscalation {
			var exists bool
			exists, err = s.store.HasSummaryEscalation(ctx, run.RunID, execution.StageName)
			if exists {
				used = 1
			}
		} else {
			used, err = s.escalationAttempts(ctx, run.RunID, execution.StageName, escalationVariant)
		}
		if err != nil {
			return StageProgression{}, err
		}
		if used >= action.Escalate.MaxAttempts {
			if escalationVariant == runstore.StageExecutionConfigSummaryEscalation {
				return StageProgression{}, fmt.Errorf("%w: summary strategy escalation was already consumed", errInvalidRunState)
			}
			selected = action.Escalate.Then
			exhaustedEscalationOrdinal = intPointer(used)
		} else {
			nextEscalationOrdinal = intPointer(used + 1)
		}
	}
	decision := runstore.RecordStageTransitionDecisionParams{
		SourceExecutionID: execution.StageExecutionID,
		RunID:             run.RunID,
	}
	if exhaustedEscalationOrdinal != nil {
		decision.EscalationOrdinal = exhaustedEscalationOrdinal
		decision.EscalationExhausted = true
	}
	switch selected.Kind {
	case resolved.TransitionRetry:
		targetWorkflow, err := workflow.selectStage(execution.StageName)
		if err != nil {
			return StageProgression{}, fmt.Errorf("%w: %w", errInvalidRunState, err)
		}
		previous := execution.StageExecutionID
		configuration := stageExecutionConfiguration{variant: runstore.StageExecutionConfigBase}
		if execution.StageContext.Action != nil {
			configuration.context = &execution.StageContext
		}
		if execution.ExecutionConfigVariant == runstore.StageExecutionConfigSummaryEscalation {
			if workflow.stage.On.Summarized == nil || workflow.stage.On.Summarized.Escalate == nil {
				return StageProgression{}, fmt.Errorf("%w: retry lost its summary policy", errInvalidRunState)
			}
			policy := workflow.stage.On.Summarized.Escalate
			configuration = stageExecutionConfiguration{
				variant: runstore.StageExecutionConfigSummaryEscalation,
				ordinal: execution.EscalationOrdinal, effective: &policy.ExecutionConfig.Effective,
				planner: policy.Planner, context: &execution.StageContext,
				plannerContextManagement: policy.PlannerContextManagement,
			}
		}
		creation, err := s.buildStageCreation(
			ctx, run, targetWorkflow, execution.Attempt+1, &previous,
			configuration,
		)
		if err != nil {
			return StageProgression{}, err
		}
		targetStage, targetExecution := creation.Params.StageName, creation.Params.StageExecutionID
		decision.Action = runstore.StageTransitionRetry
		decision.TargetStageName = &targetStage
		decision.TargetExecutionID = &targetExecution
		return StageProgression{Decision: decision, NextStage: &creation}, nil
	case resolved.TransitionEscalate:
		if action.Escalate == nil || nextEscalationOrdinal == nil {
			return StageProgression{}, fmt.Errorf("%w: escalate Transition selection is incomplete", errInvalidRunState)
		}
		targetWorkflow, err := workflow.selectStage(execution.StageName)
		if err != nil {
			return StageProgression{}, fmt.Errorf("%w: %w", errInvalidRunState, err)
		}
		previous := execution.StageExecutionID
		effective := action.Escalate.ExecutionConfig.Effective
		configuration := stageExecutionConfiguration{
			variant: escalationVariant, ordinal: nextEscalationOrdinal, effective: &effective,
		}
		if execution.StageContext.Action != nil {
			configuration.context = &execution.StageContext
		}
		if escalationVariant == runstore.StageExecutionConfigSummaryEscalation {
			configuration, err = summaryEscalationConfiguration(
				execution, *action.Escalate,
			)
			if err != nil {
				return StageProgression{}, err
			}
		}
		creation, err := s.buildStageCreation(
			ctx, run, targetWorkflow, execution.Attempt+1, &previous,
			configuration,
		)
		if err != nil {
			return StageProgression{}, err
		}
		targetStage, targetExecution := creation.Params.StageName, creation.Params.StageExecutionID
		decision.Action = runstore.StageTransitionEscalate
		decision.TargetStageName = &targetStage
		decision.TargetExecutionID = &targetExecution
		decision.EscalationOrdinal = nextEscalationOrdinal
		return StageProgression{Decision: decision, NextStage: &creation}, nil
	case resolved.TransitionNext:
		targetWorkflow, err := workflow.selectStage(selected.NextStage)
		if err != nil {
			return StageProgression{}, fmt.Errorf("%w: %w", errInvalidRunState, err)
		}
		creation, err := s.buildStageCreation(
			ctx, run, targetWorkflow, 1, nil,
			stageExecutionConfiguration{variant: runstore.StageExecutionConfigBase, previous: &execution, selection: workflow.selection},
		)
		if err != nil {
			return StageProgression{}, err
		}
		targetStage, targetExecution := creation.Params.StageName, creation.Params.StageExecutionID
		decision.Action = runstore.StageTransitionNext
		decision.TargetStageName = &targetStage
		decision.TargetExecutionID = &targetExecution
		return StageProgression{Decision: decision, NextStage: &creation}, nil
	case resolved.TransitionSucceed:
		decision.Action = runstore.StageTransitionSucceed
		return StageProgression{
			Decision: decision, TerminalRunState: runstore.RunSucceeded,
			RunReason: runstore.Reason{Code: "workflow_succeeded"},
		}, nil
	case resolved.TransitionFail:
		if strings.TrimSpace(reasonCode) == "" {
			reasonCode = "stage_failed"
		}
		decision.Action = runstore.StageTransitionFail
		return StageProgression{
			Decision: decision, TerminalRunState: runstore.RunFailed,
			RunReason: runstore.Reason{Code: reasonCode},
		}, nil
	default:
		return StageProgression{}, fmt.Errorf("%w: unknown Workflow Transition action %q", errInvalidRunState, selected.Kind)
	}
}

// escalationAttempts counts the automatic escalation attempts of stageName's
// variant branch in the Run's Stage history (SCH-R89). It reads only the
// lineage of that Stage's attempts, no snapshot (SCH-R164); a manual
// continuation whose source is not an attempt of the same Stage is therefore
// not found and fails like any other broken lineage. A history the
// Scheduler cannot have written, such as an ordinal that is missing,
// duplicated or not contiguous or a manual continuation that does not repeat
// its source, is errInvalidRunState; a failed read of the history is a store
// error and stays retryable.
func (s *Scheduler) escalationAttempts(
	ctx context.Context,
	runID string,
	stageName string,
	variant runstore.StageExecutionConfigVariant,
) (int, error) {
	executions, err := s.store.ListStageLineage(ctx, runID, stageName)
	if err != nil {
		return 0, err
	}
	byID := make(map[string]runstore.StageLineage, len(executions))
	for _, execution := range executions {
		byID[execution.StageExecutionID] = execution
	}
	maxOrdinal := 0
	seen := make(map[int]struct{})
	for _, current := range executions {
		if current.StageName != stageName || current.ExecutionConfigVariant != variant {
			continue
		}
		if current.EscalationOrdinal == nil || *current.EscalationOrdinal <= 0 {
			return 0, fmt.Errorf("%w: persisted escalation attempt has an invalid ordinal", errInvalidRunState)
		}
		if current.ResumeSourceExecutionID != nil {
			previous, exists := byID[*current.ResumeSourceExecutionID]
			if !exists || current.PreviousExecutionID == nil ||
				*current.PreviousExecutionID != previous.StageExecutionID ||
				previous.RunID != current.RunID || previous.StageName != current.StageName ||
				previous.Attempt+1 != current.Attempt ||
				previous.ExecutionConfigVariant != current.ExecutionConfigVariant ||
				previous.EscalationOrdinal == nil || *previous.EscalationOrdinal != *current.EscalationOrdinal ||
				(previous.State != runstore.StageFailed && previous.State != runstore.StageInterrupted) {
				return 0, fmt.Errorf(
					"%w: persisted manual escalation continuation has invalid lineage", errInvalidRunState,
				)
			}
			// A manual continuation repeats the pinned configuration; only the
			// original automatic attempt consumes an escalation budget position.
			continue
		}
		ordinal := *current.EscalationOrdinal
		if _, duplicate := seen[ordinal]; duplicate {
			return 0, fmt.Errorf(
				"%w: persisted escalation attempts have duplicate ordinal %d", errInvalidRunState, ordinal,
			)
		}
		seen[ordinal] = struct{}{}
		if ordinal > maxOrdinal {
			maxOrdinal = ordinal
		}
	}
	for ordinal := 1; ordinal <= maxOrdinal; ordinal++ {
		if _, present := seen[ordinal]; !present {
			return 0, fmt.Errorf("%w: persisted escalation attempts have a non-contiguous ordinal", errInvalidRunState)
		}
	}
	return maxOrdinal, nil
}

// A completed Planner session is replayed without another Worker dispatch.
// Publication retries remain bounded by the admitted source Stage deadline;
// prepareStageWorkers checks it before replaying the stored completion.
func summaryPublicationRetryable(err error) bool {
	return errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) ||
		errors.Is(err, blob.ErrIO) || persistencepostgres.IsTransientFailure(err)
}

func (s *Scheduler) acceptFinalizingDuringCancellation(
	ctx context.Context,
	run runstore.WorkflowRun,
	execution runstore.StageExecution,
	reservations []controlplane.Reservation,
) error {
	commitContext, cancelCommit := s.terminalOperationContext(ctx)
	err := s.persistence.AcceptResultDuringCancellation(
		commitContext,
		run.RunID,
		execution.StageExecutionID,
		execution.CandidateResult.Clone(),
	)
	cancelCommit()
	return s.releaseAfterCancellation(execution.StageExecutionID, reservations, err)
}
