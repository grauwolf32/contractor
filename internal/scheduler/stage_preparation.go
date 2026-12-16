package scheduler

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"slices"
	"sort"
	"time"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/controlplane"
	"github.com/grauwolf32/contractor/internal/helpers/clone"
	"github.com/grauwolf32/contractor/internal/planner"
	"github.com/grauwolf32/contractor/internal/runstore"
)

func (s *Scheduler) createStageExecution(
	ctx context.Context,
	run runstore.WorkflowRun,
	workflow executableWorkflow,
) (runstore.StageExecution, error) {
	creation, err := s.buildStageCreation(
		ctx, run, workflow, 1, nil,
		stageExecutionConfiguration{variant: runstore.StageExecutionConfigBase},
	)
	if err != nil {
		return runstore.StageExecution{}, err
	}
	operationContext, cancel := context.WithTimeout(ctx, s.options.OperationTimeout)
	defer cancel()
	return s.persistence.CreateStageWithContext(operationContext, creation.Params, creation.ContextPins)
}

// Only the entry operation consumes the raw JSON parameter. Later stages pin
// the resulting artifact and must not also receive it in their prompt.
func (w executableWorkflow) stageParameters(parameters map[string]string) map[string]string {
	// The common case is also used during recovery validation. Leave it
	// allocation-free and clone at the StageContext ownership boundary.
	if g := w.stage.ActionGate; g != nil && g.Menu != nil {
		visible := map[string]string{}
		for _, key := range g.VisibleParameters {
			if value, ok := parameters[key]; ok {
				visible[key] = value
			}
		}
		return visible
	}
	entry := w.workflow.Stages[w.workflow.EntryStage].Operation
	if entry == nil || entry.Ref != contracts.ParameterToArtifact || w.stageName == w.workflow.EntryStage {
		return parameters
	}
	selected := maps.Clone(parameters)
	delete(selected, entry.Arguments[contracts.ParameterArtifactArgument].Name)
	return selected
}

func (s *Scheduler) buildStageCreation(
	ctx context.Context,
	run runstore.WorkflowRun,
	workflow executableWorkflow,
	attempt int,
	previousExecutionID *string,
	configuration stageExecutionConfiguration,
) (NextStageCreation, error) {
	stageExecutionID, err := s.newID("stage_execution_")
	if err != nil {
		return NextStageCreation{}, fmt.Errorf("generate StageExecution ID: %w", err)
	}
	if h := run.WorkerCheckpoint; h != nil && h.HoldUntilUS != 0 && workflow.stage.Operation != nil && workflow.stage.Operation.Ref == contracts.HumanInputOperation {
		if run.InputStageID == nil {
			return NextStageCreation{}, errInvalidRunState
		}
		stageExecutionID = *run.InputStageID
	}
	contextSnapshot := runstore.StageContextSnapshot{
		Parameters: clone.Map(workflow.stageParameters(run.Parameters)),
		Artifacts:  make(map[string]runstore.PinnedContextArtifact, len(workflow.stage.Context.Artifacts)),
	}
	if workflow.resumedAuthor() {
		h := run.WorkerCheckpoint
		if h == nil || h.Phase != "waiting" || configuration.previous == nil || h.Holder != configuration.previous.StageExecutionID || run.InputActiveUntil == nil {
			return NextStageCreation{}, errInvalidRunState
		}
		original, err := s.store.GetStageExecution(ctx, h.Source)
		if err != nil {
			return NextStageCreation{}, err
		}
		target, err := workflow.workflow.Stages[original.StageName].SelectQuestion()
		if err != nil || original.RunID != run.RunID || target.Next != configuration.previous.StageName || workflow.workflow.Stages[target.Next].On.Succeeded.NextStage != workflow.stageName {
			return NextStageCreation{}, errInvalidRunState
		}
		configuration.context = &original.StageContext
	}
	if workflow.stage.Fork.Join() {
		pins, err := forkInputs(run, workflow, configuration.previous)
		if err != nil {
			return NextStageCreation{}, err
		}
		contextSnapshot.Artifacts = pins
	} else if configuration.context != nil {
		contextSnapshot = configuration.context.Clone()
	} else if err := s.pinActionContext(ctx, run, workflow, configuration, &contextSnapshot); err != nil {
		return NextStageCreation{}, err
	} else if declarations := workflow.stage.Context.Artifacts; len(declarations) != 0 {
		names := slices.Sorted(maps.Keys(declarations))
		refs := make([]contracts.ArtifactRef, len(names))
		prev := configuration.previous
		fromAction := prev != nil && prev.StageContext.Action != nil
		fromProposal := prev != nil && workflow.workflow.Stages[prev.StageName].ProposesQuestions()
		for i, name := range names {
			declaration := declarations[name]
			refs[i] = auditPinnedContextRef(run, contracts.ArtifactRef{Namespace: declaration.Namespace, Name: declaration.Name})
			if a := contextSnapshot.Action; a != nil {
				if ref, ok := actionPin(a, declaration); ok {
					refs[i] = ref
				} else if a.Alias != "" {
					return NextStageCreation{}, fmt.Errorf("%w: missing exact action input", errInvalidRunState)
				}
			} else if (fromAction || fromProposal) && prev.CandidateResult != nil {
				// A named input on this edge points to the accepted result or the
				// exact state already read by the proposing Worker.
				if fromProposal {
					if state := prev.StageContext.Artifacts["state"].Artifact; state != nil && state.Namespace == declaration.Namespace && state.Name == declaration.Name {
						refs[i] = state.Clone()
					}
				}
				for _, ref := range prev.CandidateResult.Artifacts {
					if ref.Namespace == declaration.Namespace && ref.Name == declaration.Name {
						refs[i] = ref.Clone()
					}
				}
			}
		}
		values, err := s.artifacts.ResolveBatch(ctx, run.RunID, refs)
		if err != nil {
			return NextStageCreation{}, fmt.Errorf("resolve StageContext artifacts: %w", err)
		}
		for i, name := range names {
			pin := runstore.PinnedContextArtifact{Required: declarations[name].Required}
			if value := values[i]; value != nil {
				ref := refs[i]
				if value.Ref.Namespace != ref.Namespace || value.Ref.Name != ref.Name || (ref.Revision != nil && !ref.SameExact(value.Ref)) {
					return NextStageCreation{}, fmt.Errorf("ArtifactStore resolved StageContext artifact %q to another binding", name)
				}
				exact := value.Ref.Clone()
				pin.Artifact = &exact
			}
			contextSnapshot.Artifacts[name] = pin
		}
	}
	pins := contextSnapshot.Pins()
	stage := workflow.stage
	if configuration.planner != nil {
		stage.Planner = *configuration.planner
		stage.PlannerContextManagement = configuration.plannerContextManagement.Clone()
	}
	if configuration.variant == "" {
		configuration.variant = runstore.StageExecutionConfigBase
	}
	switch configuration.variant {
	case runstore.StageExecutionConfigBase:
		if configuration.ordinal != nil || configuration.effective != nil {
			return NextStageCreation{}, fmt.Errorf("base Stage execution configuration has escalation data")
		}
	case runstore.StageExecutionConfigFailedEscalation,
		runstore.StageExecutionConfigInterruptedEscalation,
		runstore.StageExecutionConfigSummaryEscalation:
		if configuration.ordinal == nil || *configuration.ordinal <= 0 || configuration.effective == nil {
			return NextStageCreation{}, fmt.Errorf("escalated Stage execution configuration is incomplete")
		}
		stage.ExecutionConfig = *configuration.effective
	default:
		return NextStageCreation{}, fmt.Errorf("unknown Stage execution configuration %q", configuration.variant)
	}
	encodedStage, err := stageSnapshot(stage)
	if err != nil {
		return NextStageCreation{}, err
	}
	return NextStageCreation{Params: runstore.CreateStageExecutionParams{
		PinOperationBalance: workflow.workflow.TokenBudget != nil && stage.Operation != nil && configuration.context == nil,
		StageExecutionID:    stageExecutionID,
		RunID:               run.RunID, StageName: workflow.stageName, Attempt: attempt,
		PreviousExecutionID:    previousExecutionID,
		ExecutionConfigVariant: configuration.variant,
		EscalationOrdinal:      configuration.ordinal,
		StageSpecSchemaVersion: contracts.APIVersion, StageSpecSnapshot: encodedStage,
		StageContextSchemaVersion: contracts.APIVersion, StageContext: contextSnapshot,
		LaneClass: resolved.StageLaneClass(stage),
	}, ContextPins: pins}, nil
}

type stageExecutionConfiguration struct {
	previous                 *runstore.StageExecution
	selection                resolved.Selection
	plannerContextManagement *resolved.PlannerContextManagement
	variant                  runstore.StageExecutionConfigVariant
	ordinal                  *int
	effective                *resolved.ResolvedStageExecutionConfig
	planner                  *resolved.PlannerRef
	context                  *runstore.StageContextSnapshot
}

func missingRequiredContext(execution runstore.StageExecution) string {
	names := make([]string, 0, len(execution.StageContext.Artifacts))
	for name := range execution.StageContext.Artifacts {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, name := range names {
		value := execution.StageContext.Artifacts[name]
		if value.Required && value.Artifact == nil {
			return name
		}
	}
	return ""
}

func configurationRejectedFailure() planner.Failure {
	return planner.Failure{Code: "worker_execution_config_unavailable", Message: "Live compatible Runtime Agents reject the selected Worker configuration", Retryable: false}
}

// prepareAndPlan retains one Stage deadline across allocation and Planner phases.
func (s *Scheduler) prepareAndPlan(ctx context.Context, run runstore.WorkflowRun, workflow executableWorkflow, execution runstore.StageExecution) error {
	deadline := workflow.activeDeadline(run, s.stageDeadline(execution, workflow.stage))
	if workflow.stage.Operation != nil {
		return s.executeServerOperation(ctx, run, workflow, execution, deadline)
	}
	// A continued author's clock already started on its first eligible
	// claim. Capacity and placement cannot extend that deadline.
	if h := run.WorkerCheckpoint; h != nil && (h.Phase == "holding" || h.Phase == "resume") && run.InputActiveUntil != nil && !s.now().Before(*run.InputActiveUntil) {
		return s.beginAbort(ctx, run, workflow, execution, nil, stageDeadlineFailure())
	}
	if workflow.stage.Fork != nil && !s.now().Before(deadline) {
		return s.beginAbort(ctx, run, workflow, execution, nil, stageDeadlineFailure())
	}
	if step := workflow.stage.Fork; step != nil && step.Position == 1 {
		if err := s.requireCheckpointRelease(ctx, run.WorkerCheckpoint); errors.Is(err, errInvalidRunState) {
			return s.failInvalidRunState(ctx, run.RunID, err)
		} else if err != nil {
			return err
		}
	}
	if workflow.stage.SandboxEnvironment.Ref != "" && execution.AdmittedAt == nil {
		if err := s.ensureSandboxImages(ctx, run, workflow, execution); err != nil {
			if errors.Is(err, controlplane.ErrConfigurationRejected) {
				return s.beginAbort(ctx, run, workflow, execution, nil, configurationRejectedFailure())
			}
			var failure *controlplane.SandboxImageFailure
			if errors.As(err, &failure) {
				return s.beginAbort(ctx, run, workflow, execution, nil, planner.Failure{Code: "allocation_preparation_failed", Message: failure.Error(), Retryable: false})
			}
			return err
		}
	}
	if resolved.StageLaneClass(workflow.stage) == resolved.LaneClassModel {
		profiles, err := stageProfiles(workflow.stage.ExecutionConfig, s.options.Inventory)
		if err != nil {
			return s.failInvalidRunState(ctx, run.RunID, err)
		}
		if !s.capacity.ready() {
			if _, err := s.readLaneLimits(ctx); err != nil {
				return err
			}
		}
		claim, err := claimIDForRun(ctx, run.RunID)
		if err != nil {
			return err
		}
		grant, ok := s.capacity.reserve(execution.StageExecutionID, claim, profiles, capacityWait{run.RunID, s.now().Add(runstore.DeferredClaimYield)})
		if !ok {
			if ctx.Err() != nil {
				s.capacity.forget(run.RunID)
			}
			return ErrDeferred
		}
		// Invocation recovery and Gateway waits live inside the call. All work
		// is joined before returning control to the lane and releasing its claim.
		defer s.capacity.release(grant)
	}
	if h := run.WorkerCheckpoint; h != nil && h.Phase == "holding" {
		return s.dispatchHeldAuthor(ctx, run, workflow, execution)
	}
	prepared, err := s.prepareStageWorkers(ctx, run, workflow, execution, deadline)
	if err != nil || prepared == nil {
		return err
	}
	return s.invokeStagePlanner(ctx, run, workflow, execution, prepared.deadline, prepared)
}

// A nil prepared Stage means a durable abort/defer path has already handled it.
type preparedStageWorkers struct {
	liveAuthor   *planner.SessionIdentity
	coveredReply string
	deadline     time.Time
	reservations []controlplane.Reservation
	workers      map[string]contracts.WorkerHandle
	executor     *contracts.WorkerHandle
	modelAccess  *planner.ModelAccess
}

func (s *Scheduler) prepareStageWorkers(ctx context.Context, run runstore.WorkflowRun, workflow executableWorkflow, execution runstore.StageExecution, stageDeadline time.Time) (*preparedStageWorkers, error) {
	placed, err := s.liveOrNewReservations(ctx, run, workflow, execution)
	reservations := placed.reservations
	if errors.Is(err, controlplane.ErrConfigurationRejected) {
		return nil, s.beginAbort(ctx, run, workflow, execution, nil, configurationRejectedFailure())
	}
	if errors.Is(err, controlplane.ErrInsufficientCapacity) {
		if execution.AdmittedAt != nil && !s.now().Before(stageDeadline) {
			return nil, s.beginAbort(ctx, run, workflow, execution, nil, stageDeadlineFailure())
		}
		return nil, ErrDeferred
	}
	if errors.Is(err, errControlPlaneStateLost) {
		return nil, s.beginAbort(ctx, run, workflow, execution, nil, planner.Failure{
			Code: "control_plane_state_lost", Message: "Control Plane lost the active allocation set", Retryable: true,
		})
	}
	if errors.Is(err, errControlPlaneAllocationLost) {
		cleanupContext, cancelCleanup := claimCleanupContext(ctx)
		defer cancelCleanup()
		code, message := allocationLossFailure(err)
		return nil, s.beginAbort(cleanupContext, run, workflow, execution, reservations, planner.Failure{
			Code: code, Message: message, Retryable: true,
		})
	}
	if err != nil {
		return nil, err
	}
	if execution.AdmittedAt != nil && !s.now().Before(stageDeadline) {
		return nil, s.beginAbort(ctx, run, workflow, execution, reservations, stageDeadlineFailure())
	}
	if cause := context.Cause(ctx); errors.Is(cause, ErrAllocationLeaseLost) {
		return nil, cause
	}
	if execution.AdmittedAt == nil {
		admissionContext, cancelAdmission := context.WithTimeout(ctx, s.options.OperationTimeout)
		admitted, err := s.persistence.AdmitStage(admissionContext, run.RunID, execution.StageExecutionID)
		cancelAdmission()
		if err != nil {
			if errors.Is(err, runstore.ErrRunTokenLimit) {
				return nil, s.beginAbort(ctx, run, workflow, execution, reservations, planner.Failure{
					Code: "run_token_limit", Message: "The Run cannot reserve this Stage within its remaining token budget.", Retryable: false,
				})
			}
			if errors.Is(err, runstore.ErrQueuePaused) {
				// The owner's queue paused between the pre-placement probe and
				// atomic admission. The Stage was never admitted, so no Runtime
				// prepared its allocations: discard the placement instead of
				// pinning Runtime slots for the whole pause, and the first claim
				// after resume places the Stage again (SCH-R152).
				_ = s.discardUnadmittedPlacement(ctx, run.RunID, execution.StageExecutionID)
			}
			// Otherwise placement stays durable and live, and the next claim
			// reuses it instead of finding pinned rows without grants.
			return nil, err
		}
		execution = admitted
		stageDeadline = workflow.activeDeadline(run, s.stageDeadline(execution, workflow.stage))
	}

	modelAccess, err := plannerModelAccess(workflow.stage, placed.executor)
	if err != nil {
		return nil, s.beginAbort(ctx, run, workflow, execution, reservations, s.credentialFailure(
			run, execution, "planner_execution_config_unavailable", "Planner execution configuration is unavailable", err,
		))
	}

	// A lost AdmitStage reply leaves a preparing Stage with committed
	// allocations and no bindings. Bind is idempotent while preparing.
	// A running Stage may be replaying a completion after EndStage.
	if execution.State == runstore.StagePreparing {
		if err := s.bindModelRoutes(ctx, run, reservations); err != nil {
			return nil, s.beginAbort(ctx, run, workflow, execution, reservations, planner.Failure{Code: "model_route_binding_failed", Message: "Model recovery route could not be bound", Retryable: true})
		}
	}

	workerSettings, err := s.workerExecutionSettingsForRun(ctx, run, reservations)
	if err != nil {
		return nil, s.beginAbort(ctx, run, workflow, execution, reservations, s.credentialFailure(
			run, execution, "worker_execution_config_unavailable", "Worker execution configuration is unavailable", err,
		))
	}
	// Report persistence of this Stage redacts with exactly the values the
	// Runtime Agents may receive below, even when preparation then fails
	// part-way (SCH-R178).
	s.preparedSecrets.store(execution.StageExecutionID, reservations, workerSettings)
	// The WorkerController bounds the batch by its own prepare deadline
	// (runtimeLifecycle.prepareTimeout); ctx contributes only cancellation.
	handles, err := s.workers.PrepareAll(ctx, reservations, workerSettings)
	clearWorkerExecutionSettings(workerSettings)
	if err != nil {
		if errors.Is(err, controlplane.ErrAllocationLost) {
			return nil, s.beginAbort(ctx, run, workflow, execution, nil, planner.Failure{
				Code: "control_lease_expired", Message: "Runtime Agent allocation control lease was lost", Retryable: true,
			})
		}
		failure := infrastructureFailure("allocation_preparation_failed", "Worker allocation preparation failed", err)
		return nil, s.beginAbort(ctx, run, workflow, execution, nil, failure)
	}
	if cause := context.Cause(ctx); errors.Is(cause, ErrAllocationLeaseLost) {
		return nil, cause
	}
	if execution.AdmittedAt != nil && !s.now().Before(stageDeadline) {
		return nil, s.beginAbort(ctx, run, workflow, execution, reservations, stageDeadlineFailure())
	}

	prepared, err := collectPreparedHandles(reservations, handles, stageDeadline)
	if err != nil {
		return nil, s.beginAbort(ctx, run, workflow, execution, reservations, infrastructureFailure("allocation_preparation_failed", "Invalid prepared allocation set", err))
	}
	prepared.modelAccess = modelAccess
	return prepared, nil
}

// Collect by verified allocation identity. A returned handle cannot select
// its own role, replace a sibling, or leak a partial roster to the Planner.
func collectPreparedHandles(reservations []controlplane.Reservation, handles map[string]contracts.WorkerHandle, deadline time.Time) (*preparedStageWorkers, error) {
	if len(handles) != len(reservations) {
		return nil, fmt.Errorf("incomplete prepared allocation set")
	}
	prepared := &preparedStageWorkers{reservations: reservations, deadline: deadline, workers: make(map[string]contracts.WorkerHandle, len(handles))}
	for _, r := range reservations {
		name := r.Grant.LogicalAgentName
		h, ok := handles[name]
		if !ok || h.AllocationID != r.Grant.AllocationID || h.AgentTemplateRef != r.AgentTemplate.Ref || h.WorkerRuntimeRef != r.AgentTemplate.Runtime {
			return nil, fmt.Errorf("prepared allocation differs from reservation for %q", name)
		}
		if r.AgentTemplate.Runtime.IsPlanner() {
			if prepared.executor != nil {
				return nil, fmt.Errorf("multiple Planner executors")
			}
			detached := h.Clone()
			prepared.executor = &detached
		} else {
			prepared.workers[name] = h
		}
	}
	return prepared, nil
}

// discardUnadmittedPlacement deletes a deferred Stage's durable allocation
// rows and its live reservation. A failed COMMIT can retain rows after the
// live discard; liveOrNewReservations reconciles them before another placement.
func (s *Scheduler) discardUnadmittedPlacement(ctx context.Context, runID, stageID string) error {
	discardContext, cancel := context.WithTimeout(ctx, s.options.OperationTimeout)
	defer cancel()
	if err := s.persistence.DiscardUnadmittedPlacement(discardContext, runID, stageID, func() error {
		if s.options.GatewayRecovery != nil {
			s.options.GatewayRecovery.ReleaseAdmission(runID, stageID)
		}
		return s.allocator.DiscardUnprepared(stageID)
	}); err != nil {
		s.options.Logger.Warn("deferred Stage placement discard needs reconciliation", "stage_execution_id", stageID)
		return err
	}
	return nil
}

func (s *Scheduler) stageDeadline(execution runstore.StageExecution, stage resolved.ResolvedStage) time.Time {
	allowance := stage.StageTimeoutSeconds.Duration(s.options.PlannerTimeout)
	if execution.StageContext.Continuation != nil {
		// The policy is validated before preparation. Every retry/manual resume
		// gets this explicitly declared per-attempt allowance, never a copied
		// expired absolute deadline. Queue time consumes no execution budget.
		allowance = min(allowance, time.Duration(stage.On.Summarized.Escalate.DeadlineSeconds)*time.Second)
	}
	if execution.AdmittedAt != nil {
		return execution.AdmittedAt.Add(allowance)
	}
	return s.now().Add(allowance)
}

func stageDeadlineFailure() planner.Failure {
	return planner.Failure{
		Code:      "stage_deadline_exceeded",
		Message:   "Stage execution deadline expired before Planner completion",
		Retryable: true,
	}
}
