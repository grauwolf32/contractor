package credentials

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/agentprincipal"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/reporting"
	"github.com/grauwolf32/contractor/internal/contracts/runtimesettings"
	"github.com/grauwolf32/contractor/internal/persistence/leasetest"
	"github.com/grauwolf32/contractor/internal/projectstore"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/grauwolf32/contractor/internal/runstore/runstoretest"
	"github.com/grauwolf32/contractor/internal/runtimeconfig"
	"github.com/grauwolf32/contractor/internal/runtimeconfig/runtimeconfigtest"
	"github.com/jackc/pgx/v5/pgxpool"
)

const mcpFixtureEndpoint = "https://gateway.example/docs/mcp/"

type mcpStoreFixture struct {
	ctx        context.Context
	pool       *pgxpool.Pool
	service    *RuntimeCredentialService
	publisher  *runtimeconfig.Publisher
	management *runtimeconfig.ManagementService
	now        time.Time
}

func newMCPStoreFixture(t *testing.T) mcpStoreFixture {
	t.Helper()
	url := os.Getenv("CONTRACTOR_TEST_DATABASE_URL")
	if url == "" {
		t.Skip("CONTRACTOR_TEST_DATABASE_URL is not set")
	}
	ctx, cancel := context.WithTimeout(t.Context(), 45*time.Second)
	t.Cleanup(cancel)
	pool := isolatedCredentialPool(t, ctx, url)
	// Publication, binding and pin validation must not borrow a second connection.
	config := pool.Config().Copy()
	config.MaxConns = 1
	single, err := pgxpool.NewWithConfig(ctx, config)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(single.Close)
	cipher, err := NewTokenCipher(bytes.Repeat([]byte{0x41}, 32))
	if err != nil {
		t.Fatal(err)
	}
	now := time.Date(2026, 12, 19, 12, 0, 0, 0, time.UTC)
	service, err := NewRuntimeCredentialService(RuntimeCredentialServiceOptions{
		Pool: single, Lease: leasetest.Hold(t, single).Lease, Cipher: cipher, Usage: NewRuntimeCredentialRepository(single),
		Projects: projectstore.NewPostgresStore(single), Audits: staticAuditDispatchHolds{}, Barrier: NewLifecycleBarrier(), Now: func() time.Time { return now },
	})
	if err != nil {
		t.Fatal(err)
	}
	publisher, err := runtimeconfig.NewPublisher(runtimeconfig.PublisherOptions{
		Pool: single, RuntimeCredentials: service, PlannerTelemetryAdapters: runtimeconfigtest.PlannerTelemetryAdapterCatalogFunc(func(ref string) bool { return ref == "otlp-http@1" }), Now: func() time.Time { return now },
	})
	if err != nil {
		t.Fatal(err)
	}
	bindings, err := runtimeconfig.NewBindingService(service)
	if err != nil {
		t.Fatal(err)
	}
	management, err := runtimeconfig.NewManagementService(single, publisher, bindings, agentprincipal.LabelHolders{})
	if err != nil {
		t.Fatal(err)
	}
	return mcpStoreFixture{ctx, single, service, publisher, management, now}
}

func (f mcpStoreFixture) create(t *testing.T, id string) RuntimeCredentialCreateRequest {
	t.Helper()
	material, err := NewMCPGatewayKeyCredential(mcpFixtureEndpoint, "sk-fixture-mcp-"+id)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(material.Destroy)
	request := RuntimeCredentialCreateRequest{CredentialID: id, Material: material, IdempotencyKey: "create-" + id, ActorID: "operator"}
	if _, err := f.service.Create(f.ctx, request); err != nil {
		t.Fatal(err)
	}
	return request
}

func mcpStoreDocument(name, id, endpoint string) []byte {
	return []byte(fmt.Sprintf(`{"apiVersion":"contractor/v1alpha1","kind":"RuntimeConfig","metadata":{"name":%q,"version":"1"},"spec":{"worker":{"mcp":{"endpoint":%q,"credential":%q}}}}`, name, endpoint, id))
}

func (f mcpStoreFixture) publish(t *testing.T, name, id string) runtimeconfig.Ref {
	t.Helper()
	result, err := f.publisher.Publish(f.ctx, mcpStoreDocument(name, id, mcpFixtureEndpoint), "publish-"+name, "operator")
	if err != nil {
		t.Fatal(err)
	}
	return result.Version.Ref
}

func TestMCPPostgresScopeReplayBindingRunHoldAndRotation(t *testing.T) {
	f := newMCPStoreFixture(t)
	request := f.create(t, "docs-key")
	if result, err := f.service.Create(f.ctx, request); err != nil || !result.Replayed {
		t.Fatalf("create replay: %v", err)
	}
	changed, err := NewMCPGatewayKeyCredential("https://other.example/mcp", "sk-fixture-changed")
	if err != nil {
		t.Fatal(err)
	}
	defer changed.Destroy()
	altered := request
	altered.Material = changed
	if _, err := f.service.Create(f.ctx, altered); !errors.Is(err, contracts.ErrIdempotencyConflict) {
		t.Fatalf("scope-changing replay accepted: %v", err)
	}
	if err := f.service.ValidateMCPGatewayCredential(f.ctx, "docs-key", mcpFixtureEndpoint); err != nil {
		t.Fatal(err)
	}
	for _, endpoint := range []string{"https://gateway.example/docs/mcp", "https://gateway.example/mcp/", "https://other.example/docs/mcp/"} {
		if err := f.service.ValidateMCPGatewayCredential(f.ctx, "docs-key", endpoint); !errors.Is(err, ErrRuntimeCredentialInvalid) {
			t.Fatalf("different endpoint accepted: %v", err)
		}
		if _, err := f.publisher.Publish(f.ctx, mcpStoreDocument("wrong-endpoint", "docs-key", endpoint), "wrong-endpoint", "operator"); !errors.Is(err, runtimeconfig.ErrInvalid) {
			t.Fatalf("scope mismatch publication: %v", err)
		}
	}
	if _, err := runtimeconfig.NewRepository(f.pool).GetVersion(f.ctx, "wrong-endpoint", "1"); !errors.Is(err, runtimeconfig.ErrNotFound) {
		t.Fatalf("rejected scope stored a version: %v", err)
	}
	ref := f.publish(t, "docs", "docs-key")
	if _, err := f.management.CreateBinding(f.ctx, "docs", ref, "bind-docs", "operator", f.now); err != nil {
		t.Fatal(err)
	}
	if _, err := f.service.Delete(f.ctx, "docs-key", "operator"); !errors.Is(err, ErrRuntimeCredentialInUse) {
		t.Fatalf("bound key deletion: %v", err)
	}
	if err := f.service.WithCredentialReferences(f.ctx, func() error {
		tx, err := f.pool.Begin(f.ctx)
		if err != nil {
			return err
		}
		defer tx.Rollback(f.ctx)
		validator, err := f.service.ForRuntimeTransaction(tx)
		if err != nil {
			return err
		}
		static, err := NewStaticProvider(nil)
		if err != nil {
			return err
		}
		factory, err := NewTransactionLookupFactory(static)
		if err != nil {
			return err
		}
		lookup, err := runtimeconfig.BindTransactionLLMCredentialLookup(tx, factory)
		if err != nil {
			return err
		}
		store := runstore.NewRunCreationPostgresStore(tx, lookup, validator, artifactpgtest.NewStorage())
		pins, err := store.PinRuntimeLabels(f.ctx, []string{"docs"}, resolved.RuntimeRequirements{MCP: true})
		if err != nil {
			return err
		}
		if len(pins.RuntimeCredentialIDs) != 1 || pins.RuntimeCredentialIDs[0] != "docs-key" {
			return errors.New("MCP Run pin omitted credential")
		}
		_, err = runstoretest.CreateRun(f.ctx, store.PostgresStore, runstore.CreateRunParams{
			LaneClass: resolved.LaneClassModel, RunID: "mcp-held-run", OwnerID: "owner", WorkflowName: "fixture", WorkflowVersion: "1",
			WorkflowSchemaVersion: contracts.APIVersion, WorkflowSnapshot: json.RawMessage(`{}`), Parameters: map[string]string{}, RuntimeConfig: pins,
		})
		if err != nil {
			return err
		}
		return tx.Commit(f.ctx)
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := f.management.DeleteBinding(f.ctx, "docs", 1, "unbind-docs", "operator", f.now); err != nil {
		t.Fatal(err)
	}
	if _, err := f.service.Delete(f.ctx, "docs-key", "operator"); !errors.Is(err, ErrRuntimeCredentialInUse) {
		t.Fatalf("Run-held key deletion: %v", err)
	}
	store := runstore.NewPostgresStore(f.pool, artifactpgtest.NewStorage())
	if _, err := store.TransitionRun(f.ctx, "mcp-held-run", runstore.RunInitializing, runstore.RunPending, runstore.Reason{Code: "fixture_ready"}); err != nil {
		t.Fatal(err)
	}
	if _, err := store.TransitionRun(f.ctx, "mcp-held-run", runstore.RunPending, runstore.RunRunning, runstore.Reason{Code: "fixture_admitted"}); err != nil {
		t.Fatal(err)
	}
	stage, err := store.CreateStageExecution(f.ctx, runstore.CreateStageExecutionParams{
		LaneClass: resolved.LaneClassModel, StageExecutionID: "mcp-stage", RunID: "mcp-held-run", StageName: "fixture", Attempt: 1,
		StageSpecSchemaVersion: contracts.APIVersion, StageSpecSnapshot: json.RawMessage(`{}`),
		StageContextSchemaVersion: contracts.APIVersion, StageContext: runstore.StageContextSnapshot{Parameters: map[string]string{}, Artifacts: map[string]runstore.PinnedContextArtifact{}},
	})
	if err != nil {
		t.Fatal(err)
	}
	gateway := testPinnedGatewayRef("1", strings.Repeat("b", 64))
	allocationConfig := &runstore.AllocationRuntimeConfiguration{
		ModelPolicy: contracts.ModelPolicyRef{PolicyID: "fixture", Version: "1", Digest: "sha256:" + strings.Repeat("a", 64)},
		Origins: runtimeconfig.ResolvedRuntimeConfigOrigins{
			LLMGateway: &runtimeconfig.RuntimeFieldOrigin{Layer: runtimeconfig.LayerWorkflow},
			MCP:        &runtimeconfig.RuntimeFieldOrigin{Layer: runtimeconfig.LayerRunLabels, Configs: []runtimeconfig.Ref{ref}},
		},
		Provenance: runtimesettings.ResolvedRuntimeConfigProvenance{
			Default:     runtimesettings.RuntimeLabelBindingProvenance{Label: "default", BindingRevision: 1, Config: runtimesettings.RuntimeConfigRef{Name: runtimeconfig.BuiltInName, Version: runtimeconfig.BuiltInVersion, Digest: runtimeconfig.BuiltInDigest}},
			RunLabels:   []runtimesettings.RuntimeLabelBindingProvenance{{Label: "docs", BindingRevision: 1, Config: runtimesettings.RuntimeConfigRef{Name: ref.Name, Version: ref.Version, Digest: ref.Digest}}},
			AgentLabels: []runtimesettings.RuntimeLabelBindingProvenance{}, RuntimeAdapters: []runtimesettings.RuntimeAdapterRef{}, LLMGatewayConfig: &gateway,
			RuntimeCredentialRefs: []runtimesettings.RuntimeCredentialRef{{CredentialID: "docs-key", Kind: runtimesettings.RuntimeCredentialMCPGatewayKey}},
		},
	}
	if err := store.RecordStageAllocation(f.ctx, runstore.StageAllocation{
		AllocationID: "mcp-allocation", StageExecutionID: stage.StageExecutionID, LogicalAgentName: "worker", Namespace: "worker",
		AgentTemplateRef: contracts.AgentTemplateRef{TemplateID: "fixture", Version: "1", Digest: "sha256:" + strings.Repeat("c", 64)},
		WorkerRuntimeRef: contracts.WorkerRuntimeRef{RuntimeID: "adk", Version: "1"}, RuntimeAgentID: strings.Repeat("d", 64), RuntimeAgentInstanceID: "mcp-fixture-runtime", RuntimeAgentLabelRevision: 1,
		RuntimeConfigurationSchemaVersion: runstore.AllocationRuntimeConfigurationSchemaVersion, RuntimeConfiguration: allocationConfig, PerformanceCollectionPolicy: reporting.PerformanceCollectionDisabled,
	}); err != nil {
		t.Fatal(err)
	}
	if err := store.EnterAborting(f.ctx, runstore.EnterAbortingParams{
		StageExecutionID: stage.StageExecutionID, ExpectedState: runstore.StagePreparing, TerminationSchemaVersion: contracts.APIVersion,
		Termination: runstore.StageTermination{Outcome: runstore.TerminationInterrupted, Code: "runtime_unavailable", Message: "Fixture interruption", Retryable: true, Phase: runstore.TerminationPreparing, OccurredAt: f.now},
		AbortID:     "mcp-abort", Deadline: f.now.Add(time.Minute), Reason: runstore.Reason{Code: "fixture_interrupted"},
	}); err != nil {
		t.Fatal(err)
	}
	if err := store.CompleteStageTermination(f.ctx, stage.StageExecutionID); err != nil {
		t.Fatal(err)
	}
	if _, err := store.RecordStageTransitionDecision(f.ctx, runstore.RecordStageTransitionDecisionParams{SourceExecutionID: stage.StageExecutionID, RunID: "mcp-held-run", Action: runstore.StageTransitionFail}); err != nil {
		t.Fatal(err)
	}
	if _, err := store.TransitionRun(f.ctx, "mcp-held-run", runstore.RunRunning, runstore.RunFailed, runstore.Reason{Code: "fixture_complete"}); err != nil {
		t.Fatal(err)
	}
	if _, err := f.service.Delete(f.ctx, "docs-key", "operator"); !errors.Is(err, ErrRuntimeCredentialInUse) {
		t.Fatalf("unreleased allocation did not retain the key: %v", err)
	} else {
		var held *RuntimeCredentialInUseError
		if !errors.As(err, &held) || len(held.Usage.AllocationIDs) != 1 || len(held.Usage.RunIDs) != 0 {
			t.Fatal("wrong retained MCP holder")
		}
	}
	if err := store.MarkStageAllocationReleased(f.ctx, "mcp-allocation"); err != nil {
		t.Fatal(err)
	}
	if _, err := f.service.Delete(f.ctx, "docs-key", "operator"); err != nil {
		t.Fatal(err)
	}
	if result, err := f.service.Delete(f.ctx, "docs-key", "operator"); err != nil || !result.Replayed {
		t.Fatalf("delete replay: %v", err)
	}
	if result, err := f.service.Create(f.ctx, request); err != nil || !result.Replayed {
		t.Fatalf("original create after deletion: %v", err)
	}
	if _, err := f.management.CreateBinding(f.ctx, "stale", ref, "stale-docs", "operator", f.now); !errors.Is(err, runtimeconfig.ErrInvalid) {
		t.Fatalf("binding a deleted key: %v", err)
	}
	f.create(t, "rotated-key")
	rotated := f.publish(t, "docs-rotated", "rotated-key")
	if rotated == ref {
		t.Fatal("rotation rewrote an existing identity")
	}
	metadata, err := f.service.Get(f.ctx, "rotated-key")
	if err != nil {
		t.Fatal(err)
	}
	encoded, _ := json.Marshal(metadata)
	if bytes.Contains(encoded, []byte("sk-fixture")) || bytes.Contains(encoded, []byte("endpoint")) {
		t.Fatal("credential read exposed scoped material")
	}
	if _, err := f.publisher.Publish(f.ctx, mcpStoreDocument("docs", "rotated-key", mcpFixtureEndpoint), "rewrite-docs", "operator"); !errors.Is(err, runtimeconfig.ErrConflict) {
		t.Fatalf("published identity was mutable: %v", err)
	}
}

func TestMCPPostgresRebindAndCredentialDeletionSerialize(t *testing.T) {
	f := newMCPStoreFixture(t)
	f.create(t, "original-key")
	original := f.publish(t, "original", "original-key")
	for i := 0; i < 8; i++ {
		id := fmt.Sprintf("rotation-%d", i)
		f.create(t, id)
		next := f.publish(t, id, id)
		label := fmt.Sprintf("docs-%d", i)
		if _, err := f.management.CreateBinding(f.ctx, label, original, "bind-"+label, "operator", f.now); err != nil {
			t.Fatal(err)
		}
		start := make(chan struct{})
		var wait sync.WaitGroup
		wait.Add(2)
		var rebindErr, deleteErr error
		go func() {
			defer wait.Done()
			<-start
			_, rebindErr = f.management.Rebind(f.ctx, label, 1, next, "rebind-"+label, "operator", f.now)
		}()
		go func() { defer wait.Done(); <-start; _, deleteErr = f.service.Delete(f.ctx, id, "operator") }()
		close(start)
		wait.Wait()
		binding, err := runtimeconfig.NewRepository(f.pool).GetBinding(f.ctx, label)
		if err != nil {
			t.Fatal(err)
		}
		switch {
		case rebindErr == nil:
			if !errors.Is(deleteErr, ErrRuntimeCredentialInUse) || binding.Ref != next || binding.Revision != 2 {
				t.Fatalf("rebind did not fence deletion: %v", deleteErr)
			}
		case deleteErr == nil:
			if !errors.Is(rebindErr, runtimeconfig.ErrInvalid) || binding.Ref != original || binding.Revision != 1 {
				t.Fatalf("deletion did not fence rebind: %v", rebindErr)
			}
		default:
			t.Fatalf("race had no valid winner: rebind=%v delete=%v", rebindErr, deleteErr)
		}
	}
}

func TestMCPPostgresMissingKeyAndWrongKindFailWithoutPublication(t *testing.T) {
	f := newMCPStoreFixture(t)
	f.create(t, "docs-key")
	wrong, _ := NewHTTPProxyBearerCredential("sk-native-fixture")
	defer wrong.Destroy()
	if _, err := f.service.Create(f.ctx, RuntimeCredentialCreateRequest{CredentialID: "wrong-kind", Material: wrong, IdempotencyKey: "wrong-kind", ActorID: "operator"}); err != nil {
		t.Fatal(err)
	}
	if _, err := f.publisher.Publish(f.ctx, mcpStoreDocument("bad", "wrong-kind", mcpFixtureEndpoint), "wrong-kind-publish", "operator"); !errors.Is(err, runtimeconfig.ErrInvalid) {
		t.Fatalf("wrong kind accepted: %v", err)
	}
	f.service.cipher = nil
	if _, err := f.publisher.Publish(f.ctx, mcpStoreDocument("missing-key", "docs-key", mcpFixtureEndpoint), "missing-key-publish", "operator"); !errors.Is(err, ErrCredentialKeyUnavailable) {
		t.Fatalf("missing key was not classified: %v", err)
	}
	for _, name := range []string{"bad", "missing-key"} {
		if _, err := runtimeconfig.NewRepository(f.pool).GetVersion(f.ctx, name, "1"); !errors.Is(err, runtimeconfig.ErrNotFound) {
			t.Fatalf("rejected %s was persisted: %v", name, err)
		}
	}
	if strings.Contains(fmt.Sprintf("%#v", runtimeCredentialValidator{f.service.repository, f.service.cipher}), "TokenCipher") {
		t.Fatal("validator formatting exposed private state")
	}
}
