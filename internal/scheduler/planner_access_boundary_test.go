package scheduler

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/llmgateway"
	"github.com/grauwolf32/contractor/internal/contracts/runtimesettings"
	"github.com/grauwolf32/contractor/internal/controlplane"
	"github.com/grauwolf32/contractor/internal/credentials"
	persistencepostgres "github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/grauwolf32/contractor/internal/runtimeconfig"
	"github.com/grauwolf32/contractor/internal/telemetry"
	"github.com/jackc/pgx/v5/pgconn"
)

func plannerAccessStage(t *testing.T, h *schedulerHarness) resolved.ResolvedStage {
	t.Helper()
	configureSummaryWorkflow(t, &h.workflow)
	stage := h.workflow.Stages[h.workflow.EntryStage]
	stage.Planner = *stage.On.Summarized.Escalate.Planner
	stage.ExecutionConfig = stage.On.Summarized.Escalate.ExecutionConfig.Effective
	stage.On.Summarized = nil
	return stage
}

func TestPlannerModelAccessRejectsMismatchedExecutor(t *testing.T) {
	for _, mismatch := range []string{"policy", "gateway", "credential", "missing credential", "unexpected credential", "worker only"} {
		t.Run(mismatch, func(t *testing.T) {
			stage := plannerAccessStage(t, newSchedulerHarness(t))
			selection := stage.ExecutionConfig.Planner
			selection.Credential = &llmgateway.LLMCredentialRef{CredentialID: "planner-pin"}
			binding, err := plannerRequirement(stage)
			if err != nil {
				t.Fatal(err)
			}
			executor := controlplane.Reservation{AgentTemplate: binding.AgentTemplate, ExecutionConfig: binding.ExecutionConfig}
			switch mismatch {
			case "policy":
				executor.ExecutionConfig.ModelPolicy.Digest = "another-digest"
			case "gateway":
				executor.ExecutionConfig.LLMGateway.Digest = "another-digest"
			case "credential":
				executor.ExecutionConfig.Credential.CredentialID = "worker-pin"
			case "missing credential":
				executor.ExecutionConfig.Credential = nil
			case "unexpected credential":
				selection.Credential = nil
			case "worker only":
				executor.AgentTemplate = stage.Agents["builder"].Template
			}
			if access, err := plannerModelAccess(stage, &executor); err == nil || access != nil {
				t.Fatal("accepted a different executor selection")
			}
		})
	}
}

// A consistent allocation can still name the wrong credential for the Stage.
func TestPlannerRejectsSubstitutedCredentialBeforeMaterialization(t *testing.T) {
	h := newSchedulerHarness(t)
	stage := plannerAccessStage(t, h)
	stage.ExecutionConfig.Planner.Credential = &llmgateway.LLMCredentialRef{CredentialID: "planner-pin"}
	h.workflow.Stages[h.workflow.EntryStage] = stage
	pin := h.allocator.pin
	h.allocator.pin = func(ctx context.Context, reservations []controlplane.Reservation) error {
		for i := range reservations {
			r := &reservations[i]
			if r.AgentTemplate.Runtime.IsPlanner() {
				other := *stage.ExecutionConfig.Planner
				other.Credential = &llmgateway.LLMCredentialRef{CredentialID: "other-pin"}
				cfg, err := schedulerTestResolvedWorkerConfig(other, false)
				if err != nil {
					return err
				}
				r.ExecutionConfig = allocationExecutionConfig(other)
				r.ResolvedRuntimeConfig = &cfg
			}
		}
		return pin(ctx, reservations)
	}
	h.scheduler.options.Credentials = credentialResolverFunc(func(context.Context, llmgateway.LLMCredentialRef, llmgateway.LLMGatewayConfigRef) (contracts.SecretString, error) {
		t.Fatal("opened an inference credential for a mismatched batch")
		return contracts.SecretString{}, nil
	})
	execution := h.persistedExecution(t, runstore.StagePreparing)
	h.store.stages = []runstore.StageExecution{execution}
	workflow := executableWorkflow{workflow: h.workflow, stage: stage, stageName: h.workflow.EntryStage}
	if err := h.scheduler.prepareAndPlan(memoryFixtureClaim(t.Context(), h), h.store.run, workflow, execution); err != nil {
		t.Fatal(err)
	}
	end := h.store.stages[0].Termination
	if end == nil || end.Code != "planner_execution_config_unavailable" || end.Retryable ||
		h.workers.prepareCalls != 0 || h.planners.createCalls != 0 || len(h.workers.releasedBatches) != 1 || h.workers.releasedBatches[0] != 2 {
		t.Fatalf("unexpected selection failure or cleanup: %+v", end)
	}
}

// The executor obtains its own credential during preparation. The host can
// start even when the provider becomes unavailable immediately afterwards.
func TestPlannerAvailabilityAfterPreparation(t *testing.T) {
	for _, tc := range []struct {
		name  string
		cause error
		retry bool
	}{
		{"uncredentialed", nil, false},
		{"available", nil, false},
		{"missing", credentials.ErrNotFound, false},
		{"invalid", credentials.ErrInvalid, false},
		{"unreadable", credentials.ErrCrypto, false},
		{"empty", nil, false},
		{"storage", &pgconn.PgError{Code: persistencepostgres.SQLStateConnectionFailure}, true},
		{"cancelled", context.Canceled, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			h := newSchedulerHarness(t)
			stage := plannerAccessStage(t, h)
			worker := stage.ExecutionConfig.Agents["builder"]
			worker.Credential = &llmgateway.LLMCredentialRef{CredentialID: "worker-pin"}
			stage.ExecutionConfig.Agents["builder"] = worker
			if tc.name != "uncredentialed" {
				stage.ExecutionConfig.Planner.Credential = &llmgateway.LLMCredentialRef{CredentialID: "planner-pin"}
			}
			h.workflow.Stages[h.workflow.EntryStage] = stage
			var log bytes.Buffer
			h.scheduler.options.Logger = slog.New(slog.NewTextHandler(&log, nil))
			workerReads, before, after := 0, 0, 0
			h.scheduler.options.Credentials = credentialResolverFunc(func(_ context.Context, ref llmgateway.LLMCredentialRef, gateway llmgateway.LLMGatewayConfigRef) (contracts.SecretString, error) {
				if ref.CredentialID == "worker-pin" {
					workerReads++
					return contracts.NewSecretString("worker-sentinel"), nil
				}
				if ref.CredentialID != "planner-pin" || gateway != stage.ExecutionConfig.Planner.LLMGateway.Ref {
					t.Fatal("wrong selection")
				}
				if h.workers.prepareCalls == 0 {
					before++
				} else {
					after++
					return contracts.SecretString{}, credentials.ErrNotFound
				}
				if tc.cause != nil {
					return contracts.SecretString{}, fmt.Errorf("private-sentinel: %w", tc.cause)
				}
				if tc.name == "empty" {
					return contracts.SecretString{}, nil
				}
				return contracts.NewSecretString("planner-sentinel"), nil
			})
			execution := h.persistedExecution(t, runstore.StagePreparing)
			h.store.stages = []runstore.StageExecution{execution}
			workflow := executableWorkflow{workflow: h.workflow, stage: stage, stageName: h.workflow.EntryStage}
			if err := h.scheduler.prepareAndPlan(memoryFixtureClaim(t.Context(), h), h.store.run, workflow, execution); err != nil {
				t.Fatal(err)
			}
			want := 1
			if tc.name == "uncredentialed" {
				want = 0
			}
			if before != want || after != 0 {
				t.Fatalf("reads before=%d after=%d worker=%d prepares=%d", before, after, workerReads, h.workers.prepareCalls)
			}
			if strings.Contains(log.String(), "sentinel") {
				t.Fatal("private material in log")
			}
			if tc.cause == nil && tc.name != "empty" {
				if h.planners.runCalls != 1 || workerReads != 1 || h.workers.prepareCalls != 1 {
					t.Fatalf("runs=%d worker reads=%d prepares=%d", h.planners.runCalls, workerReads, h.workers.prepareCalls)
				}
				return
			}
			end := h.store.stages[0].Termination
			if h.workers.prepareCalls != 0 || h.planners.createCalls != 0 || end == nil || end.Code != "worker_execution_config_unavailable" || end.Retryable != tc.retry || len(h.workers.releasedBatches) != 1 || h.workers.releasedBatches[0] != 2 {
				t.Fatalf("preparation failure changed disposition: %+v", end)
			}
		})
	}
}

func TestPlannerCancellationAfterPreparation(t *testing.T) {
	for _, cause := range []error{ErrRunCancellationRequested, ErrAllocationLeaseLost, ErrClaimLost, context.Canceled, context.DeadlineExceeded} {
		t.Run(cause.Error(), func(t *testing.T) {
			checkCancelledPlannerHandoff(t, cause, false)
		})
	}
	t.Run("during telemetry header lookup", func(t *testing.T) {
		checkCancelledPlannerHandoff(t, ErrRunCancellationRequested, true)
	})
}

func checkCancelledPlannerHandoff(t *testing.T, cause error, duringLookup bool) {
	t.Helper()
	h := newSchedulerHarness(t)
	stage := plannerAccessStage(t, h)
	h.workflow.Stages[h.workflow.EntryStage] = stage
	workflow := executableWorkflow{workflow: h.workflow, stage: stage, stageName: h.workflow.EntryStage}
	execution := h.persistedExecution(t, runstore.StagePreparing)
	h.store.stages = []runstore.StageExecution{execution}
	ctx, cancel := context.WithCancelCause(memoryFixtureClaim(t.Context(), h))
	defer cancel(nil)
	// prepareAndPlan normally reserves the effective model routes before
	// entering this handoff. Exercise the same admission on the direct path.
	if _, err := h.scheduler.readLaneLimits(ctx); err != nil {
		t.Fatal(err)
	}
	profiles, err := stageProfiles(stage.ExecutionConfig, h.scheduler.options.Inventory)
	if err != nil {
		t.Fatal(err)
	}
	claim, err := claimIDForRun(ctx, h.store.run.RunID)
	if err != nil {
		t.Fatal(err)
	}
	grant, ok := h.scheduler.capacity.reserve(execution.StageExecutionID, claim, profiles, capacityWait{})
	if !ok {
		t.Fatal("model admission failed")
	}
	defer h.scheduler.capacity.release(grant)
	prepared, err := h.scheduler.prepareStageWorkers(ctx, h.store.run, workflow, execution, h.scheduler.stageDeadline(execution, stage))
	if err != nil || prepared == nil || prepared.executor == nil {
		t.Fatalf("executor preparation failed: %v", err)
	}
	for _, r := range prepared.reservations {
		cfg := r.ResolvedRuntimeConfig
		cfg.PlannerTelemetry = &runtimeconfig.TelemetryConfig{Adapter: telemetry.PlannerAdapterOTLPHTTP, Credential: "headers"}
		cfg.Origins.PlannerTelemetry = &runtimeconfig.RuntimeFieldOrigin{Layer: runtimeconfig.LayerDefault}
		cfg.PlannerRuntimeCredential = &runtimesettings.RuntimeCredentialRef{CredentialID: "headers", Kind: runtimesettings.RuntimeCredentialOTLPHeaders}
	}
	h.scheduler.options.PlannerTelemetry = &recordingPlannerTelemetryRegistry{}
	lookup := false
	h.scheduler.options.RuntimeCredentials = runtimeCredentialResolverFunc(func(context.Context, string, []runtimesettings.RuntimeCredentialKind, func(runtimesettings.RuntimeCredentialKind, []byte) error) error {
		lookup = true
		cancel(cause)
		return context.Canceled
	})
	if !duringLookup {
		cancel(cause)
	}
	err = h.scheduler.invokeStagePlanner(ctx, h.store.run, workflow, execution, prepared.deadline, prepared)
	if !errors.Is(err, cause) || lookup != duringLookup || h.planners.createCalls != 0 || h.store.stages[0].Termination != nil {
		t.Fatalf("cancelled handoff: err=%v lookup=%t creates=%d termination=%v", err, lookup, h.planners.createCalls, h.store.stages[0].Termination)
	}
}

func TestPlannerTelemetryRequiresAllPreparedInputs(t *testing.T) {
	h := newSchedulerHarness(t)
	registry := &recordingPlannerTelemetryRegistry{}
	h.scheduler.options.PlannerTelemetry = registry
	h.scheduler.preparedSecrets = newPreparedSecretCache(1)
	cfg := &runtimeconfig.ResolvedRuntimeConfig{PlannerTelemetry: &runtimeconfig.TelemetryConfig{Adapter: telemetry.PlannerAdapterOTLPHTTP}}
	cfg.Origins.PlannerTelemetry = &runtimeconfig.RuntimeFieldOrigin{Layer: runtimeconfig.LayerDefault}
	res := []controlplane.Reservation{
		{Grant: controlplane.AllocationGrant{AllocationID: "old", LogicalAgentName: "worker"}, ResolvedRuntimeConfig: cfg},
		{Grant: controlplane.AllocationGrant{AllocationID: "executor", LogicalAgentName: "planner_executor"}, ResolvedRuntimeConfig: cfg},
	}
	settings := map[string]runtimesettings.WorkerExecutionSettings{"worker": {}, "planner_executor": {}}
	mustNotCapture := func() {
		t.Helper()
		if got := h.scheduler.newPlannerTelemetry(t.Context(), h.store.run, runstore.StageExecution{StageExecutionID: "stage"}, res, "streamline@1", nil); got != nil || registry.creates != 0 {
			t.Fatal("configured content capture without every prepared allocation")
		}
	}
	h.scheduler.preparedSecrets.store("stage", res, settings)
	res[1].Grant.AllocationID = "replacement"
	mustNotCapture()
	h.scheduler.preparedSecrets.store("stage", res, settings)
	h.scheduler.preparedSecrets.store("other", res, settings)
	mustNotCapture()
}

// A delayed exporter must retain the exact redaction set even after release.
func TestPlannerTelemetryAfterPreparedSecretsForgotten(t *testing.T) {
	h := newSchedulerHarness(t)
	registry, err := telemetry.NewBuiltinPlannerAdapterRegistry()
	if err != nil {
		t.Fatal(err)
	}
	h.scheduler.options.PlannerTelemetry = registry
	bodies := make(chan []byte, 1)
	collector := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(io.LimitReader(r.Body, 1<<20))
		if err != nil {
			t.Error(err)
		}
		bodies <- body
		w.WriteHeader(http.StatusOK)
	}))
	defer collector.Close()
	stage := plannerAccessStage(t, h)
	stage.ExecutionConfig.Planner.Credential = &llmgateway.LLMCredentialRef{CredentialID: "planner-pin"}
	reservations := schedulerTestReservations(t, stage)
	var executor *controlplane.Reservation
	settings := map[string]runtimesettings.WorkerExecutionSettings{}
	for i := range reservations {
		r := &reservations[i]
		name := r.Grant.LogicalAgentName
		r.Grant.AllocationID = "allocation-" + name
		r.ResolvedRuntimeConfig.PlannerTelemetry = &runtimeconfig.TelemetryConfig{
			Adapter: telemetry.PlannerAdapterOTLPHTTP, Endpoint: collector.URL, FlushTimeoutSeconds: 1,
		}
		r.ResolvedRuntimeConfig.Origins.PlannerTelemetry = &runtimeconfig.RuntimeFieldOrigin{Layer: runtimeconfig.LayerDefault}
		secret := contracts.NewSecretString("worker-sentinel")
		if r.AgentTemplate.Runtime.IsPlanner() {
			executor = r
			secret = contracts.NewSecretString("planner-sentinel")
		}
		settings[name] = runtimesettings.WorkerExecutionSettings{RuntimeSettings: runtimesettings.RuntimeSettings{LLMGatewayToken: &secret}}
	}
	access, err := plannerModelAccess(stage, executor)
	if err != nil {
		t.Fatal(err)
	}
	execution := runstore.StageExecution{StageExecutionID: "stage"}
	h.store.run.MetadataLabels = runstore.RunMetadataLabels{}
	h.scheduler.preparedSecrets.store("stage", reservations, settings)
	clearWorkerExecutionSettings(settings)
	adapter := h.scheduler.newPlannerTelemetry(t.Context(), h.store.run, execution, reservations, stage.Planner.Selector(), access)
	if adapter == nil {
		t.Fatal("no exporter")
	}
	defer adapter.Close()
	h.scheduler.preparedSecrets.forget("stage")
	span := adapter.Instrumentation().StartSpan(telemetry.PlannerSpanInvocation, telemetry.PlannerSpanAttributes{Operation: "planner.run"})
	telemetry.CapturePlannerInput(span, func() any { return "before planner-sentinel and worker-sentinel after" })
	span.End("succeeded", telemetry.PlannerSpanAttributes{})
	if result := adapter.Flush(t.Context()); !result.Succeeded {
		t.Fatalf("export failed: %+v", result)
	}
	body := <-bodies
	if bytes.Contains(body, []byte("sentinel")) || !bytes.Contains(body, []byte("before [REDACTED] and [REDACTED] after")) || !bytes.Contains(body, []byte("planner-pin")) {
		t.Fatal("export did not preserve the public credential ID and redact both prepared values")
	}
}
