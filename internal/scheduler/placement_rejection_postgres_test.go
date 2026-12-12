package scheduler

import (
	"context"
	"strings"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/agentprincipal"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/control"
	"github.com/grauwolf32/contractor/internal/contracts/llmgateway"
	"github.com/grauwolf32/contractor/internal/contracts/runtimesettings"
	"github.com/grauwolf32/contractor/internal/controlplane"
	"github.com/grauwolf32/contractor/internal/credentials"
	"github.com/grauwolf32/contractor/internal/runcost"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/grauwolf32/contractor/internal/runtimeconfig/runtimeconfigtest"
	"github.com/jackc/pgx/v5"
)

type rejectionTestGateway struct {
	gateway llmgateway.ResolvedLLMGatewayConfig
}

func (g rejectionTestGateway) LLMGateway(string) (llmgateway.ResolvedLLMGatewayConfig, error) {
	return g.gateway, nil
}

type rejectionTestRuntimeCredentials struct{}

func (rejectionTestRuntimeCredentials) Get(context.Context, string) (credentials.RuntimeCredentialMetadata, error) {
	return credentials.RuntimeCredentialMetadata{}, credentials.ErrRuntimeCredentialNotFound
}

type rejectionTestCredentialGuard struct{}

func (rejectionTestCredentialGuard) WithAllocationReferences(_ context.Context, fn func() error) error {
	return fn()
}

// Reproduce a pending, never-admitted Run with a real live Registry, real
// RuntimeConfig resolution, real PostgreSQL allocation store and Scheduler.
// No fake allocator supplies the rejection; the real credential check does.
func TestPostgresRejectedPlacementEndsUnadmittedRun(t *testing.T) {
	ctx := t.Context()
	h := newDeferredPlacementHarness(t, ctx, nil)
	if _, err := h.pool.Exec(ctx, `UPDATE workflow_runs SET state='pending', started_at=NULL, state_reason_code='awaiting_admission' WHERE run_id='run-1'`); err != nil {
		t.Fatal(err)
	}
	stage := h.workflow.Stages[h.workflow.EntryStage]
	selection := stage.ExecutionConfig.Agents["builder"]
	deniedPolicy := selection.ModelPolicy.Ref
	deniedPolicy.PolicyID = "other-authorized-policy"
	provider, err := credentials.NewStaticProvider([]credentials.StaticEntry{{Metadata: resolved.CredentialMetadata{
		Ref: *selection.Credential, LLMGateway: selection.LLMGateway.Ref,
		ModelPolicies: []contracts.ModelPolicyRef{deniedPolicy}, Models: []string{selection.ModelPolicy.Model},
	}, Token: contracts.NewSecretString("rejected-placement-test-token")}})
	if err != nil {
		t.Fatal(err)
	}
	registry, err := controlplane.NewRegistry(controlplane.RegistryOptions{})
	if err != nil {
		t.Fatal(err)
	}
	now := time.Now().UTC()
	principal := agentprincipal.Principal{RuntimeAgentID: strings.Repeat("a", 64), Labels: []string{}, LabelRevision: 1,
		CreatedBy: "test", CreatedAt: now, UpdatedBy: "test", UpdatedAt: now}
	if _, err := agentprincipal.NewRepository(h.pool).Insert(ctx, principal); err != nil {
		t.Fatal(err)
	}
	tools := []control.ToolsetCapability{}
	for _, toolset := range stage.Agents["builder"].Template.Toolsets {
		tools = append(tools, control.ToolsetCapability{Ref: toolset.Ref.ToolsetID + "@" + toolset.Ref.Version, Tools: append([]string{}, toolset.Tools...)})
	}
	registration := control.AgentRegistration{APIVersion: contracts.APIVersion, InstanceID: "rejected-runtime", SoftwareVersion: "1.0.0", StartedAt: now,
		ControlURL: "https://rejected-runtime.test", A2AURL: "https://rejected-runtime.test", AllocationSlots: 1, Allocations: []control.ObservedAllocation{},
		SupportedRuntimes: []string{"adk@1"}, SupportedToolsets: tools, SupportedSandboxProfiles: []string{"local-workdir@1"},
		SupportedRuntimeAdapters: []runtimesettings.RuntimeAdapterRef{}, ObservedState: control.AgentIdle}
	if _, err := registry.RegisterAuthenticated(controlplane.AuthenticatedPrincipal{RuntimeAgentID: principal.RuntimeAgentID, Labels: []string{}, LabelRevision: 1}, registration); err != nil {
		t.Fatal(err)
	}
	for sequence := uint64(1); sequence <= 2; sequence++ {
		if _, err := registry.HeartbeatAuthenticated(principal.RuntimeAgentID, control.AgentHeartbeat{APIVersion: contracts.APIVersion, InstanceID: registration.InstanceID,
			HeartbeatSeq: sequence, EchoedAckSeq: sequence - 1, ObservedState: control.AgentIdle, Allocations: []control.ObservedAllocation{}}); err != nil {
			t.Fatal(err)
		}
	}
	allocator, err := controlplane.NewPlacementAllocator(controlplane.PlacementAllocatorOptions{
		Storage: artifactpgtest.NewStorage(), Allocations: runcost.NewParticipants(h.pool, artifactpgtest.NewStorage()), Pool: h.pool, Registry: registry,
		Gateways: rejectionTestGateway{gateway: *selection.LLMGateway}, LLMCredentials: provider, RuntimeCredentials: rejectionTestRuntimeCredentials{},
		TransactionLLMCredentials: runtimeconfigtest.TransactionLLMCredentialLookupFactoryFunc(func(pgx.Tx) (resolved.CredentialLookup, error) { return provider, nil }),
		CredentialGuard:           rejectionTestCredentialGuard{},
	})
	if err != nil {
		t.Fatal(err)
	}
	h.scheduler.allocator = allocator
	for range 3 {
		if _, err := h.scheduler.RunOnce(ctx); err != nil {
			t.Fatal(err)
		}
	}
	run, err := h.store.GetRun(ctx, "run-1")
	if err != nil || run.State != runstore.RunFailed {
		t.Fatalf("Run state=%s error=%v", run.State, err)
	}
	executions, err := h.store.ListStageExecutions(ctx, "run-1")
	if err != nil || len(executions) != 1 {
		t.Fatalf("Stage count=%d error=%v", len(executions), err)
	}
	execution := executions[0]
	if execution.AdmittedAt != nil || execution.Termination == nil || execution.Termination.Code != "worker_execution_config_unavailable" ||
		execution.Termination.Retryable || execution.Termination.Phase != runstore.TerminationPreparing {
		t.Fatalf("rejected Stage=%+v", execution)
	}
	rows, err := h.store.ListStageAllocations(ctx, execution.StageExecutionID)
	if err != nil || len(rows) != 0 || h.invoker.calls != 0 || len(registry.PlacementCandidates()) != 1 {
		t.Fatalf("rejected Run consumed work: allocations=%d Worker calls=%d err=%v", len(rows), h.invoker.calls, err)
	}
}
