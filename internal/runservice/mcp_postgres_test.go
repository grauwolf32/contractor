package runservice

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/agentprincipal"
	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/configload"
	"github.com/grauwolf32/contractor/internal/configtest"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/credentials"
	"github.com/grauwolf32/contractor/internal/credentials/credentialstest"
	pg "github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/grauwolf32/contractor/internal/persistence/postgrestest"
	"github.com/grauwolf32/contractor/internal/projectstore"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/grauwolf32/contractor/internal/runtimeconfig"
	"github.com/grauwolf32/contractor/internal/runtimeconfig/runtimeconfigtest"
	"github.com/grauwolf32/contractor/internal/settingsstore"
	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
)

type mcpRunCatalog struct {
	workflows   map[string]resolved.ResolvedWorkflow
	unavailable bool
	reads       int
}

func (c *mcpRunCatalog) ResolveProjectRunWorkflow(_ context.Context, ref string, _ resolved.CredentialLookup, _ *string) (resolved.ResolvedWorkflow, settingsstore.ModelSelectionPin, error) {
	c.reads++
	if c.unavailable {
		return resolved.ResolvedWorkflow{}, settingsstore.ModelSelectionPin{}, errors.New("fixture catalog unavailable")
	}
	w, ok := c.workflows[ref]
	if !ok {
		return w, settingsstore.ModelSelectionPin{}, errors.New("fixture Workflow unavailable")
	}
	return w.Clone(), settingsstore.ModelSelectionPin{}, nil
}
func (c *mcpRunCatalog) ResolvePinnedRunWorkflow(_ context.Context, w resolved.ResolvedWorkflow, _ resolved.CredentialLookup) (resolved.ResolvedWorkflow, error) {
	return w.Clone(), nil
}
func (c *mcpRunCatalog) Workflow(ref string) (resolved.ResolvedWorkflow, error) {
	w, ok := c.workflows[ref]
	if !ok {
		return w, errors.New("fixture Workflow unavailable")
	}
	return w.Clone(), nil
}

type mcpRunScopeValidator struct {
	runtimeconfig.RuntimeCredentialValidator
	calls *int
	deny  *bool
}

func (v mcpRunScopeValidator) ValidateMCPGatewayCredential(ctx context.Context, id, endpoint string) error {
	*v.calls++
	if *v.deny {
		return errors.New("unselected MCP material requested")
	}
	return v.RuntimeCredentialValidator.(interface {
		ValidateMCPGatewayCredential(context.Context, string, string) error
	}).ValidateMCPGatewayCredential(ctx, id, endpoint)
}

func TestMCPPostgresRunCreationPinsLaterStageReplayAndRepeat(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 60*time.Second)
	defer cancel()
	pool := postgrestest.NewPool(t, ctx, "", postgrestest.Options{Configure: func(c *pgxpool.Config) { c.MaxConns = 1 }})
	if _, err := pg.ApplyMigrations(ctx, pool, pg.MigrationBudgets{}); err != nil {
		t.Fatal(err)
	}
	runtimeService, barrier := credentialstest.NewRuntimeService(t, pool)
	root := configtest.CopyWithPolicies(t, "../../testdata/configs")
	template, err := os.ReadFile(filepath.Join(root, "agent-templates/artifact_builder.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	// The complete catalog resolves the later template and its digest, rather than
	// mutating a retained template after hashing it.
	text := strings.Replace(string(template), "name: artifact_builder", "name: mcp_worker", 1)
	text = strings.Replace(text, "  sandboxProfile:", "    - ref: mcp@1\n      tools: [docs-lookup]\n  sandboxProfile:", 1)
	if err := os.WriteFile(filepath.Join(root, "agent-templates/mcp_worker.yaml"), []byte(text), 0600); err != nil {
		t.Fatal(err)
	}
	workflow := `apiVersion: contractor/v1alpha1
kind: Workflow
metadata: {name: mcp-later, version: "1"}
spec:
  parameters: {}
  inputs:
    source: {required: true, mediaTypes: [text/plain]}
  outputs:
    result: {required: true, mediaTypes: [text/plain]}
  executionConfig:
    workers: {llmGateway: local-litellm@1, credential: development-worker, modelPolicy: test-worker@1}
  entryStage: native
  stages:
    native:
      objective: Exercise the native sibling
      instructions: {ref: instructions/copy-planner.md}
      planner: passthrough@1
      agents: {builder: {template: artifact_builder@1}}
      context: {artifacts: {source: {namespace: inputs, name: source, required: true}}}
      result: {artifacts: {}}
      on: {succeeded: {next: lookup}, failed: {fail: {}}, interrupted: {fail: {}}}
    lookup:
      objective: Use the pinned documentation connection later
      instructions: {ref: instructions/copy-planner.md}
      planner: passthrough@1
      agents: {builder: {template: mcp_worker@1}}
      context: {artifacts: {source: {namespace: inputs, name: source, required: true}}}
      result:
        artifacts:
          copied: {required: true, mediaTypes: [text/plain], from: {namespace: builder, name: copied}}
      workflowOutputs: {result: copied}
      on: {succeeded: {succeed: {}}, failed: {fail: {}}, interrupted: {fail: {}}}
`
	if err := os.WriteFile(filepath.Join(root, "workflows/mcp_later.yaml"), []byte(workflow), 0600); err != nil {
		t.Fatal(err)
	}
	configuration, _, err := configload.LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed"))
	if err != nil {
		t.Fatal(err)
	}
	selected, err := configuration.Workflow("mcp-later@1")
	if err != nil {
		t.Fatal(err)
	}
	native, err := configuration.Workflow("artifact-copy@1")
	if err != nil {
		t.Fatal(err)
	}
	catalog := &mcpRunCatalog{workflows: map[string]resolved.ResolvedWorkflow{"mcp-later@1": selected, "artifact-copy@1": native}}
	selection := selected.Stages["lookup"].ExecutionConfig.Agents["builder"]
	llm, err := credentials.NewStaticProvider([]credentials.StaticEntry{{Metadata: resolved.CredentialMetadata{Ref: *selection.Credential, LLMGateway: selection.LLMGateway.Ref, Unrestricted: true}, Token: contracts.NewSecretString("fixture-model-key-independent")}})
	if err != nil {
		t.Fatal(err)
	}
	storage := artifactpgtest.NewStorage()
	as := artifacts.NewService(storage.Repository(pool))
	source, err := as.User("mcp-owner")
	if err != nil {
		t.Fatal(err)
	}
	exact := writeExact(t, ctx, source, "materials", "source", "text/plain", []byte("documentation input"))
	calls := 0
	deny := false
	transaction := func(ctx context.Context, fn func(PublicRunWriter, *artifacts.Service, RuntimeCredentialValidator) error) error {
		return pg.InTx(ctx, pool, pgx.TxOptions{IsoLevel: pgx.RepeatableRead}, func(tx pgx.Tx) error {
			lookup, err := runtimeconfig.BindTransactionLLMCredentialLookup(tx, runtimeconfigtest.TransactionLLMCredentialLookupFactoryFunc(func(pgx.Tx) (resolved.CredentialLookup, error) { return llm, nil }))
			if err != nil {
				return err
			}
			validator, err := runtimeService.ForRuntimeTransaction(tx)
			if err != nil {
				return err
			}
			return fn(runstore.NewRunCreationPostgresStore(tx, lookup, mcpRunScopeValidator{validator, &calls, &deny}, storage), artifacts.NewService(storage.Repository(tx)), credentials.NewRuntimeCredentialRepository(tx))
		})
	}
	options := Options{Runs: runstore.NewPostgresStore(pool, storage), Workflows: catalog, LLMCredentials: llm, CredentialGuard: runEngagementGuard{barrier}, RuntimeCredentials: runtimeService, Projects: projectstore.NewPostgresStore(pool), PublicTransaction: transaction}
	service, err := New(options)
	if err != nil {
		t.Fatal(err)
	}
	request := func(id string, labels ...string) PublicCreateParams {
		return PublicCreateParams{OwnerID: "mcp-owner", Workflow: "mcp-later@1", Parameters: map[string]string{}, Inputs: map[string]contracts.ArtifactRef{"source": exact.Ref}, RuntimeLabels: labels, IdempotencyKey: id, NewRunID: func() (string, error) { return id, nil }}
	}
	assertAbsent := func(id string) {
		var count int
		if err := pool.QueryRow(ctx, "SELECT count(*) FROM workflow_runs WHERE run_id=$1", id).Scan(&count); err != nil || count != 0 {
			t.Fatal("partial Run stored", err)
		}
	}
	if _, err := service.CreatePublic(ctx, request("missing-later")); !errors.Is(err, runtimeconfig.ErrInvalid) {
		t.Fatal("later MCP Stage did not require a connection", err)
	}
	assertAbsent("missing-later")
	publisher, err := runtimeconfig.NewPublisher(runtimeconfig.PublisherOptions{Pool: pool, RuntimeCredentials: runtimeService, PlannerTelemetryAdapters: runtimeconfigtest.PlannerTelemetryAdapterCatalogFunc(func(string) bool { return true })})
	if err != nil {
		t.Fatal(err)
	}
	bindingService, err := runtimeconfig.NewBindingService(runtimeService)
	if err != nil {
		t.Fatal(err)
	}
	management, err := runtimeconfig.NewManagementService(pool, publisher, bindingService, agentprincipal.LabelHolders{})
	if err != nil {
		t.Fatal(err)
	}
	publish := func(id string) runtimeconfig.Ref {
		material, err := credentials.NewMCPGatewayKeyCredential("https://gateway.example/docs/mcp/", "fixture-restricted-"+id)
		if err != nil {
			t.Fatal(err)
		}
		defer material.Destroy()
		if _, err := runtimeService.Create(ctx, credentials.RuntimeCredentialCreateRequest{CredentialID: id, Material: material, ActorID: "operator", IdempotencyKey: "create-" + id}); err != nil {
			t.Fatal(err)
		}
		document := fmt.Sprintf(`{"apiVersion":"contractor/v1alpha1","kind":"RuntimeConfig","metadata":{"name":%q,"version":"1"},"spec":{"worker":{"mcp":{"endpoint":"https://gateway.example/docs/mcp/","credential":%q}}}}`, id, id)
		result, err := publisher.Publish(ctx, []byte(document), "publish-"+id, "operator")
		if err != nil {
			t.Fatal(err)
		}
		return result.Version.Ref
	}
	first := publish("docs-key-a")
	second := publish("docs-key-b")
	if _, err := management.CreateBinding(ctx, "docs", first, "bind-docs", "operator", time.Now().UTC()); err != nil {
		t.Fatal(err)
	}
	if _, err := management.CreateBinding(ctx, "other", second, "bind-other", "operator", time.Now().UTC()); err != nil {
		t.Fatal(err)
	}
	if _, err := service.CreatePublic(ctx, request("conflicting-later", "docs", "other")); !errors.Is(err, runtimeconfig.ErrConflict) {
		t.Fatal("MCP conflict did not reject Run", err)
	}
	assertAbsent("conflicting-later")
	original := request("accepted-mcp", "docs")
	created, err := service.CreatePublic(ctx, original)
	if err != nil {
		t.Fatal(err)
	}
	if len(created.Run.RuntimeConfig.Labels) != 1 || created.Run.RuntimeConfig.Labels[0].Config != first {
		t.Fatal("Run did not pin the accepted exact connection")
	}
	binding, err := runtimeconfig.NewRepository(pool).GetBinding(ctx, "docs")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := management.Rebind(ctx, "docs", binding.Revision, second, "rebind-docs", "operator", time.Now().UTC()); err != nil {
		t.Fatal(err)
	}
	reads, beforeCalls := catalog.reads, calls
	catalog.unavailable = true
	deny = true
	restarted, err := New(options)
	if err != nil {
		t.Fatal(err)
	}
	replay, err := restarted.CreatePublic(ctx, original)
	if err != nil || !replay.Replayed || catalog.reads != reads || calls != beforeCalls || replay.Run.RuntimeConfig.Labels[0].Config != first {
		t.Fatal("replay reread aliases or changed accepted pins", err)
	}
	catalog.unavailable = false
	deny = false
	retained := runstore.NewPostgresStore(pool, storage)
	if _, err := retained.TransitionRun(ctx, created.Run.RunID, runstore.RunPending, runstore.RunRunning, runstore.Reason{Code: "fixture_started"}); err != nil {
		t.Fatal(err)
	}
	if _, err := retained.TransitionRun(ctx, created.Run.RunID, runstore.RunRunning, runstore.RunFailed, runstore.Reason{Code: "fixture_complete"}); err != nil {
		t.Fatal(err)
	}
	repeat := NewRepeatReader(RepeatOptions{Runs: runstore.NewPostgresStore(pool, storage), Projects: projectstore.NewPostgresStore(pool), Config: catalog, Credentials: llm, Artifacts: as, RuntimeConfigs: runtimeconfig.NewRepository(pool)})
	draft, err := repeat.Read(ctx, "mcp-owner", created.Run.RunID)
	if err != nil {
		t.Fatal(err)
	}
	noticed := false
	for _, notice := range draft.Notices {
		noticed = noticed || notice.Code == "runtime_binding_changed"
	}
	if !noticed {
		t.Fatal("Repeat hid the changed Gateway binding")
	}
	repeated, err := restarted.CreatePublic(ctx, request("reviewed-repeat", "docs"))
	if err != nil || repeated.Run.RuntimeConfig.Labels[0].Config != second {
		t.Fatal("reviewed new Run did not pin the current connection", err)
	}
	deny = true
	beforeCalls = calls
	nativeRequest := request("native-sibling", "docs")
	nativeRequest.Workflow = "artifact-copy@1"
	sibling, err := restarted.CreatePublic(ctx, nativeRequest)
	if err != nil || calls != beforeCalls {
		t.Fatal("native Run requested MCP material", err)
	}
	for _, id := range sibling.Run.RuntimeConfig.RuntimeCredentialIDs {
		if strings.HasPrefix(id, "docs-key-") {
			t.Fatal("native Run retained an unselected MCP credential hold")
		}
	}
}
