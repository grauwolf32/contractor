package app

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/config"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/configload"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/credentials"
	"github.com/grauwolf32/contractor/internal/credentials/credentialstest"
	pg "github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/grauwolf32/contractor/internal/persistence/postgrestest"
	"github.com/grauwolf32/contractor/internal/runservice"
	"github.com/grauwolf32/contractor/internal/runtimeconfig"
	"github.com/grauwolf32/contractor/internal/runtimeconfig/runtimeconfigtest"
	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
)

type mcpCreationGuard struct {
	runtime *credentials.RuntimeCredentialService
}

func (g mcpCreationGuard) WithRunCreation(ctx context.Context, fn func() error) error {
	return g.runtime.WithCredentialReferences(ctx, fn)
}

func TestMCPPostgresComposedRunCreationScopesCredentials(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 30*time.Second)
	defer cancel()
	pool := postgrestest.NewPool(t, ctx, "", postgrestest.Options{Configure: func(c *pgxpool.Config) { c.MaxConns = 1 }})
	if _, err := pg.ApplyMigrations(ctx, pool, pg.MigrationBudgets{}); err != nil {
		t.Fatal(err)
	}
	runtimeService, _ := credentialstest.NewRuntimeService(t, pool)
	root := filepath.Join(t.TempDir(), "configs")
	if err := os.CopyFS(root, os.DirFS("../config/testdata/valid")); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(root, "agent-templates/artifact_builder.yaml")
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if err = os.WriteFile(path, []byte(strings.Replace(string(data), "  toolsets:\n", "  toolsets:\n    - ref: mcp@1\n      tools: [docs-lookup]\n", 1)), 0600); err != nil {
		t.Fatal(err)
	}
	manager, _, err := configload.NewManager(config.ManagerOptions{OperatorRoot: root, ManagedRoot: t.TempDir()})
	if err != nil {
		t.Fatal(err)
	}
	material, err := credentials.NewMCPGatewayKeyCredential("https://gateway.example/mcp/", "fixture-composition-key")
	if err != nil {
		t.Fatal(err)
	}
	defer material.Destroy()
	if _, err = runtimeService.Create(ctx, credentials.RuntimeCredentialCreateRequest{CredentialID: "mcp-composed", Material: material, ActorID: "operator", IdempotencyKey: "mcp-key"}); err != nil {
		t.Fatal(err)
	}
	publisher, err := runtimeconfig.NewPublisher(runtimeconfig.PublisherOptions{Pool: pool, RuntimeCredentials: runtimeService, PlannerTelemetryAdapters: runtimeconfigtest.PlannerTelemetryAdapterCatalogFunc(func(string) bool { return true })})
	if err != nil {
		t.Fatal(err)
	}
	published, err := publisher.Publish(ctx, []byte(`{"apiVersion":"contractor/v1alpha1","kind":"RuntimeConfig","metadata":{"name":"mcp-composed","version":"1"},"spec":{"worker":{"mcp":{"endpoint":"https://gateway.example/mcp/","credential":"mcp-composed"}}}}`), "mcp-config", "operator")
	if err != nil {
		t.Fatal(err)
	}
	if _, err = runtimeconfig.NewRepository(pool).CreateBinding(ctx, "docs", published.Version.Ref, "operator", time.Now()); err != nil {
		t.Fatal(err)
	}
	provider, err := credentials.NewStaticProvider(nil)
	if err != nil {
		t.Fatal(err)
	}
	storage := artifactpgtest.NewStorage()
	owner, err := artifacts.NewService(storage.Repository(pool)).User("mcp-owner")
	if err != nil {
		t.Fatal(err)
	}
	source, err := owner.Write(ctx, contracts.ArtifactRef{Namespace: "sources", Name: "source"}, artifacts.Payload{MediaType: "text/plain", Data: []byte("local documentation")}, nil)
	if err != nil {
		t.Fatal(err)
	}
	service, err := configureRunCreation(pool, manager, runCreationCredentials{
		provider: provider, guard: mcpCreationGuard{runtimeService}, runtime: runtimeService,
		transactionLookup: runtimeconfigtest.TransactionLLMCredentialLookupFactoryFunc(func(pgx.Tx) (resolved.CredentialLookup, error) { return provider, nil }),
	}, storage)
	if err != nil {
		t.Fatal(err)
	}
	params := runservice.PublicCreateParams{NewRunID: func() (string, error) { return "mcp-composed", nil }, OwnerID: "mcp-owner", Workflow: "artifact-copy@1", IdempotencyKey: "mcp-run", RuntimeLabels: []string{"docs"}, Inputs: map[string]contracts.ArtifactRef{"source": source.Ref}}
	first, err := service.CreatePublic(ctx, params)
	if err != nil {
		t.Fatal(err)
	}
	if !first.Created || len(first.Run.RuntimeConfig.RuntimeCredentialIDs) != 1 || first.Run.RuntimeConfig.RuntimeCredentialIDs[0] != "mcp-composed" {
		t.Fatal("missing composed MCP pin")
	}
	replay, err := service.CreatePublic(ctx, params)
	if err != nil || !replay.Replayed || replay.Run.RunID != first.Run.RunID {
		t.Fatal("composition replay", err)
	}
}
