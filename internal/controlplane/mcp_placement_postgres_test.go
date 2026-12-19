package controlplane

import (
	"context"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/credentials"
	"github.com/grauwolf32/contractor/internal/credentials/credentialstest"
	pg "github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/grauwolf32/contractor/internal/persistence/postgrestest"
	"github.com/grauwolf32/contractor/internal/runtimeconfig"
	"github.com/grauwolf32/contractor/internal/runtimeconfig/runtimeconfigtest"
	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
)

type mcpPlacementLookup struct {
	base PlacementRuntimeCredentialLookup
	ids  []string
	deny bool
}

func (v *mcpPlacementLookup) Get(ctx context.Context, id string) (credentials.RuntimeCredentialMetadata, error) {
	if strings.HasPrefix(id, "placement-mcp-") {
		v.ids = append(v.ids, id)
		if v.deny {
			return credentials.RuntimeCredentialMetadata{}, fmt.Errorf("unselected MCP lookup")
		}
	}
	return v.base.Get(ctx, id)
}

func TestMCPPostgresPlacementFiltersBeforeLookupAndKeepsPinnedConnection(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 45*time.Second)
	defer cancel()
	pool := postgrestest.NewPool(t, ctx, "", postgrestest.Options{Configure: func(c *pgxpool.Config) { c.MaxConns = 1 }})
	if _, err := pg.ApplyMigrations(ctx, pool, pg.MigrationBudgets{}); err != nil {
		t.Fatal(err)
	}
	fixture := newPlacementFixture(t, ctx, pool, nil)
	service, _ := credentialstest.NewRuntimeService(t, pool)
	publisher, err := runtimeconfig.NewPublisher(runtimeconfig.PublisherOptions{Pool: pool, RuntimeCredentials: service, PlannerTelemetryAdapters: runtimeconfigtest.PlannerTelemetryAdapterCatalogFunc(func(ref string) bool { return ref == "otlp-http@1" })})
	if err != nil {
		t.Fatal(err)
	}
	publish := func(id string) runtimeconfig.Ref {
		material, err := credentials.NewMCPGatewayKeyCredential("https://gateway.example/docs/mcp/", "fixture-private-"+id)
		if err != nil {
			t.Fatal(err)
		}
		defer material.Destroy()
		if _, err := service.Create(ctx, credentials.RuntimeCredentialCreateRequest{CredentialID: id, Material: material, ActorID: "operator", IdempotencyKey: "key-" + id}); err != nil {
			t.Fatal(err)
		}
		raw := fmt.Sprintf(`{"apiVersion":"contractor/v1alpha1","kind":"RuntimeConfig","metadata":{"name":%q,"version":"1"},"spec":{"worker":{"mcp":{"endpoint":"https://gateway.example/docs/mcp/","credential":%q}}}}`, id, id)
		value, err := publisher.Publish(ctx, []byte(raw), "publish-"+id, "operator")
		if err != nil {
			t.Fatal(err)
		}
		return value.Version.Ref
	}
	first, second := publish("placement-mcp-a"), publish("placement-mcp-b")
	repo := runtimeconfig.NewRepository(pool)
	if _, err := repo.CreateBinding(ctx, "docs", first, "operator", time.Now().UTC()); err != nil {
		t.Fatal(err)
	}
	tx, err := pool.Begin(ctx)
	if err != nil {
		t.Fatal(err)
	}
	validator, err := service.ForRuntimeTransaction(tx)
	if err != nil {
		t.Fatal(err)
	}
	lookup, err := runtimeconfig.BindTransactionLLMCredentialLookup(tx, runtimeconfigtest.TransactionLLMCredentialLookupFactoryFunc(func(pgx.Tx) (resolved.CredentialLookup, error) { return fixture.allocator.llmCredentials, nil }))
	if err != nil {
		t.Fatal(err)
	}
	pins, err := runtimeconfig.PinRunSnapshot(ctx, tx, []string{"docs"}, validator, lookup, resolved.RuntimeRequirements{MCP: true})
	if err != nil {
		t.Fatal(err)
	}
	if err := tx.Commit(ctx); err != nil {
		t.Fatal(err)
	}
	binding, err := repo.GetBinding(ctx, "docs")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := repo.Rebind(ctx, "docs", binding.Revision, second, "operator", time.Now().UTC()); err != nil {
		t.Fatal(err)
	}
	request := fixture.request()
	request.RuntimeConfig = &pins
	selected := request.Bindings[0]
	selected.AgentTemplate.Toolsets = []contracts.ToolsetSelection{{Ref: contracts.ToolsetRef{ToolsetID: "mcp", Version: "1"}, Tools: []string{"docs-lookup"}}}
	principal := testPrincipal("1")
	counted := &mcpPlacementLookup{base: service, deny: true}
	native, err := fixture.allocator.resolveCandidateWithCache(ctx, pool, request, request.Bindings[0], principal, placementCredentialLookups{llm: fixture.allocator.llmCredentials, runtime: counted}, nil)
	if err != nil || len(counted.ids) != 0 || native.MCP != nil || native.Origins.MCP != nil {
		t.Fatal("native candidate received an MCP lookup or connection", err)
	}
	for _, ref := range native.Provenance.RuntimeCredentialRefs {
		if ref.Kind == "mcp-gateway-key@1" {
			t.Fatal("native candidate retained MCP provenance")
		}
	}
	// The recheck holds the only pooled connection. Metadata and scope stay on it.
	tx, err = pool.Begin(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = tx.Rollback(ctx) }()
	validator, err = service.ForRuntimeTransaction(tx)
	if err != nil {
		t.Fatal(err)
	}
	bound, ok := validator.(PlacementRuntimeCredentialLookup)
	if !ok {
		t.Fatal("transaction validator lost metadata lookup")
	}
	counted = &mcpPlacementLookup{base: bound}
	value, err := fixture.allocator.resolveCandidateWithCache(ctx, tx, request, selected, principal, placementCredentialLookups{llm: fixture.allocator.llmCredentials, runtime: counted}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if value.MCP == nil || value.MCP.Credential != "placement-mcp-a" || len(counted.ids) != 1 || counted.ids[0] != "placement-mcp-a" {
		t.Fatal("placement reread a mutable binding instead of the accepted pins")
	}
	if len(value.Provenance.RuntimeCredentialRefs) != 1 || value.Provenance.RuntimeCredentialRefs[0].CredentialID != "placement-mcp-a" {
		t.Fatal("selected candidate lost its exact safe credential reference")
	}
}
