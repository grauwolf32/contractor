package scheduler

import (
	"bytes"
	"context"
	"fmt"
	"log/slog"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/llmgateway"
	"github.com/grauwolf32/contractor/internal/contracts/runtimesettings"
	"github.com/grauwolf32/contractor/internal/controlplane"
	"github.com/grauwolf32/contractor/internal/credentials"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/grauwolf32/contractor/internal/runtimeconfig"
	"github.com/grauwolf32/contractor/internal/telemetry"
	"github.com/jackc/pgx/v5/pgconn"
)

// Model a change in availability after PrepareAll. The allocator and Planner
// use the same pinned ID, but the second boundary has its own failure outcome.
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
		{"storage", &pgconn.PgError{Code: "08006"}, true},
		{"cancelled", context.Canceled, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			h := newSchedulerHarness(t)
			configureSummaryWorkflow(t, &h.workflow)
			stage := h.workflow.Stages[h.workflow.EntryStage]
			stage.Planner = *stage.On.Summarized.Escalate.Planner
			stage.ExecutionConfig = stage.On.Summarized.Escalate.ExecutionConfig.Effective
			stage.On.Summarized = nil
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
					if tc.cause != nil {
						return contracts.SecretString{}, fmt.Errorf("private-sentinel: %w", tc.cause)
					}
					if tc.name == "empty" {
						return contracts.SecretString{}, nil
					}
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
			if before != want || after != want || workerReads != 1 || h.workers.prepareCalls != 1 {
				t.Fatalf("reads before=%d after=%d worker=%d prepares=%d", before, after, workerReads, h.workers.prepareCalls)
			}
			if strings.Contains(log.String(), "sentinel") {
				t.Fatal("private material in log")
			}
			if tc.cause == nil && tc.name != "empty" {
				if h.planners.runCalls != 1 {
					t.Fatal("missing invocation")
				}
				return
			}
			end := h.store.stages[0].Termination
			if h.planners.createCalls != 0 || end == nil || end.Code != "planner_execution_config_unavailable" || end.Retryable != tc.retry || len(h.workers.releasedBatches) != 1 || h.workers.releasedBatches[0] != 2 {
				t.Fatalf("post-prepare failure changed disposition: %+v", end)
			}
		})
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
