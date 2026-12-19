package runstore

import (
	"context"
	"encoding/json"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/reporting"
	"github.com/grauwolf32/contractor/internal/contracts/runtimesettings"
	"github.com/grauwolf32/contractor/internal/runtimeconfig"
	"github.com/grauwolf32/contractor/internal/runtimeconfig/runtimeconfigtest"
	"github.com/jackc/pgx/v5/pgxpool"
)

func TestMCPPostgresRetainedRunAndAllocationPinsSurviveReopenUntilRelease(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 45*time.Second)
	defer cancel()
	pool := isolatedRunStorePool(t, ctx)
	storage := artifactpgtest.NewStorage()
	store := NewPostgresStore(pool, storage)
	snapshot := runtimeconfigtest.BuiltInRunSnapshot()
	snapshot.RuntimeCredentialIDs = []string{"mcp-retained-key"}
	run, err := createRun(ctx, store, CreateRunParams{LaneClass: resolved.LaneClassModel, RunID: "mcp-retained-run", OwnerID: "owner", WorkflowName: "fixture", WorkflowVersion: "1", WorkflowSchemaVersion: contracts.APIVersion, WorkflowSnapshot: json.RawMessage(`{}`), Parameters: map[string]string{}, RuntimeConfig: snapshot})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := admitTestRun(ctx, store, run.RunID); err != nil {
		t.Fatal(err)
	}
	stage, err := store.CreateStageExecution(ctx, CreateStageExecutionParams{LaneClass: resolved.LaneClassModel, StageExecutionID: "mcp-retained-stage", RunID: run.RunID, StageName: "fixture", Attempt: 1, StageSpecSchemaVersion: contracts.APIVersion, StageSpecSnapshot: json.RawMessage(`{}`), StageContextSchemaVersion: contracts.APIVersion, StageContext: StageContextSnapshot{}})
	if err != nil {
		t.Fatal(err)
	}
	config := testAllocationRuntimeConfiguration()
	config.Provenance.RuntimeCredentialRefs = []runtimesettings.RuntimeCredentialRef{{CredentialID: "mcp-retained-key", Kind: runtimesettings.RuntimeCredentialMCPGatewayKey}}
	ref := snapshot.Default.Config
	config.Origins.MCP = &runtimeconfig.RuntimeFieldOrigin{Layer: runtimeconfig.LayerDefault, Configs: []runtimeconfig.Ref{ref}}
	allocation := StageAllocation{AllocationID: "mcp-retained-allocation", StageExecutionID: stage.StageExecutionID, LogicalAgentName: "builder", Namespace: "builder", AgentTemplateRef: contracts.AgentTemplateRef{TemplateID: "builder", Version: "1", Digest: "sha256:" + strings.Repeat("a", 64)}, WorkerRuntimeRef: contracts.WorkerRuntimeRef{RuntimeID: "adk", Version: "1"}, RuntimeAgentID: strings.Repeat("2", 64), RuntimeAgentInstanceID: "mcp-runtime", RuntimeAgentLabelRevision: 1, RuntimeConfigurationSchemaVersion: AllocationRuntimeConfigurationSchemaVersion, RuntimeConfiguration: config, PerformanceCollectionPolicy: reporting.PerformanceCollectionDisabled}
	if err := store.RecordStageAllocation(ctx, allocation); err != nil {
		t.Fatal(err)
	}
	reopened, err := pgxpool.NewWithConfig(ctx, pool.Config().Copy())
	if err != nil {
		t.Fatal(err)
	}
	defer reopened.Close()
	recovered := NewPostgresStore(reopened, storage)
	loaded, err := recovered.GetRun(ctx, run.RunID)
	if err != nil || !reflect.DeepEqual(loaded.RuntimeConfig, snapshot) {
		t.Fatal("reopened store changed the immutable Run pins", err)
	}
	allocations, err := recovered.ListStageAllocations(ctx, stage.StageExecutionID)
	if err != nil || len(allocations) != 1 || !reflect.DeepEqual(allocations[0].RuntimeConfiguration, config) {
		t.Fatal("reopened store lost safe MCP allocation provenance", err)
	}
	raw, err := json.Marshal(allocations[0].RuntimeConfiguration)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(raw), "\"token\"") || strings.Contains(string(raw), "\"endpoint\"") {
		t.Fatal("stored allocation provenance has private material")
	}
	if err := recovered.EnterAborting(ctx, EnterAbortingParams{StageExecutionID: stage.StageExecutionID, ExpectedState: StagePreparing, TerminationSchemaVersion: contracts.APIVersion, Termination: StageTermination{Outcome: TerminationInterrupted, Code: "runtime_unavailable", Message: "Fixture interruption", Retryable: true, Phase: TerminationPreparing, OccurredAt: time.Now().UTC()}, AbortID: "mcp-retained-abort", Deadline: time.Now().Add(time.Minute), Reason: Reason{Code: "fixture_interrupted"}}); err != nil {
		t.Fatal(err)
	}
	if err := recovered.CompleteStageTermination(ctx, stage.StageExecutionID); err != nil {
		t.Fatal(err)
	}
	if _, err := recovered.RecordStageTransitionDecision(ctx, RecordStageTransitionDecisionParams{SourceExecutionID: stage.StageExecutionID, RunID: run.RunID, Action: StageTransitionFail}); err != nil {
		t.Fatal(err)
	}
	if _, err := recovered.TransitionRun(ctx, run.RunID, RunRunning, RunFailed, Reason{Code: "fixture_complete"}); err != nil {
		t.Fatal(err)
	}
	allocations, err = recovered.ListStageAllocations(ctx, stage.StageExecutionID)
	if err != nil || len(allocations) != 1 || allocations[0].ReleaseCompletedAt != nil {
		t.Fatal("terminal Run discarded an unreleased allocation hold", err)
	}
	if err := recovered.MarkStageAllocationReleased(ctx, allocation.AllocationID); err != nil {
		t.Fatal(err)
	}
	allocations, err = recovered.ListStageAllocations(ctx, stage.StageExecutionID)
	if err != nil || len(allocations) != 1 || allocations[0].ReleaseCompletedAt == nil {
		t.Fatal("allocation release was not retained", err)
	}
}
