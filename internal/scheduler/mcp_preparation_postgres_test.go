package scheduler

import (
	"context"
	"strings"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/runtimesettings"
	"github.com/grauwolf32/contractor/internal/controlplane"
	"github.com/grauwolf32/contractor/internal/credentials"
	"github.com/grauwolf32/contractor/internal/credentials/credentialstest"
	pg "github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/grauwolf32/contractor/internal/persistence/postgrestest"
	"github.com/grauwolf32/contractor/internal/runtimeconfig"
	"github.com/jackc/pgx/v5/pgxpool"
)

func TestMCPPostgresPreparationScopesPrivateMaterialAndRejectsEndpointMismatch(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 45*time.Second)
	defer cancel()
	pool := postgrestest.NewPool(t, ctx, "", postgrestest.Options{Configure: func(c *pgxpool.Config) { c.MaxConns = 1 }})
	if _, err := pg.ApplyMigrations(ctx, pool, pg.MigrationBudgets{}); err != nil {
		t.Fatal(err)
	}
	service, _ := credentialstest.NewRuntimeService(t, pool)
	const endpoint = "https://gateway.example/docs/mcp/"
	const secret = "restricted-mcp-preparation-fixture-key"
	material, err := credentials.NewMCPGatewayKeyCredential(endpoint, secret)
	if err != nil {
		t.Fatal(err)
	}
	defer material.Destroy()
	if _, err := service.Create(ctx, credentials.RuntimeCredentialCreateRequest{CredentialID: "scheduler-mcp", Material: material, ActorID: "operator", IdempotencyKey: "scheduler-mcp"}); err != nil {
		t.Fatal(err)
	}
	h := newSchedulerHarness(t)
	lookups := 0
	h.scheduler.options.RuntimeCredentials = runtimeCredentialResolverFunc(func(ctx context.Context, id string, kinds []runtimesettings.RuntimeCredentialKind, consumer func(runtimesettings.RuntimeCredentialKind, []byte) error) error {
		lookups++
		return service.UsePlaintext(ctx, id, kinds, consumer)
	})
	selection := h.workflow.Stages[h.workflow.EntryStage].ExecutionConfig.Agents["builder"]
	config, err := schedulerTestResolvedWorkerConfig(selection, false)
	if err != nil {
		t.Fatal(err)
	}
	config.MCP = &runtimeconfig.MCPConfig{Endpoint: endpoint, Credential: "scheduler-mcp", ConnectTimeoutSeconds: 10, RPCTimeoutSeconds: 60}
	config.Provenance.RuntimeCredentialRefs = append(config.Provenance.RuntimeCredentialRefs, runtimesettings.RuntimeCredentialRef{CredentialID: "scheduler-mcp", Kind: runtimesettings.RuntimeCredentialMCPGatewayKey})
	source := config.Provenance.Default.Config
	config.Origins.MCP = &runtimeconfig.RuntimeFieldOrigin{Layer: runtimeconfig.LayerDefault, Configs: []runtimeconfig.Ref{{Name: source.Name, Version: source.Version, Digest: source.Digest}}}
	native := h.workflow.Stages[h.workflow.EntryStage].Agents["builder"].Template.Clone()
	selected := native.Clone()
	selected.Toolsets = []contracts.ToolsetSelection{{Ref: contracts.ToolsetRef{ToolsetID: "mcp", Version: "1"}, Tools: []string{"docs-lookup"}}}
	reservations := []controlplane.Reservation{
		{Grant: controlplane.AllocationGrant{LogicalAgentName: "first"}, AgentTemplate: selected, ResolvedRuntimeConfig: &config},
		{Grant: controlplane.AllocationGrant{LogicalAgentName: "second"}, AgentTemplate: selected, ResolvedRuntimeConfig: &config},
		{Grant: controlplane.AllocationGrant{LogicalAgentName: "native"}, AgentTemplate: native, ResolvedRuntimeConfig: &config},
	}
	settings, err := h.scheduler.workerExecutionSettingsForRun(ctx, h.store.run, reservations)
	if err != nil {
		t.Fatal(err)
	}
	if lookups != 2 {
		t.Fatal("MCP material was not limited to its two selected allocations")
	}
	for _, name := range []string{"first", "second"} {
		value := settings[name].RuntimeSettings
		if value.MCP == nil || value.MCP.Endpoint != endpoint || value.MCP.Token.Reveal() != secret {
			t.Fatalf("selected private allocation %s connection: present=%t endpointMatches=%t tokenMatches=%t", name, value.MCP != nil, value.MCP != nil && value.MCP.Endpoint == endpoint, value.MCP != nil && value.MCP.Token.Reveal() == secret)
		}
		if value.LLMGatewayToken == nil || value.LLMGatewayToken.Reveal() == secret {
			t.Fatal("MCP replaced or entered the model credential route")
		}
	}
	sibling := settings["native"]
	if sibling.RuntimeSettings.MCP != nil {
		t.Fatal("native sibling received MCP settings")
	}
	for _, ref := range sibling.ResolvedRuntimeConfigProvenance.RuntimeCredentialRefs {
		if ref.Kind == runtimesettings.RuntimeCredentialMCPGatewayKey {
			t.Fatal("native sibling received MCP credential provenance")
		}
	}
	revealed, err := sibling.RuntimeSettings.RevealJSON()
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(revealed), secret) || strings.Contains(string(revealed), endpoint) {
		t.Fatal("native private dispatch contains MCP material")
	}
	// The final boundary checks the encrypted material's endpoint even if a
	// damaged resolved snapshot got this far; the error reflects no material.
	altered := config.Clone()
	altered.MCP.Endpoint = "https://other.example/mcp"
	if _, err := h.scheduler.materializeRuntimeSettings(ctx, altered); err == nil || strings.Contains(err.Error(), secret) || strings.Contains(err.Error(), endpoint) {
		t.Fatal("endpoint mismatch was not rejected safely")
	}
	if config.MCP == nil || config.MCP.Credential != "scheduler-mcp" {
		t.Fatal("consumer filtering mutated a retained source snapshot")
	}
	retainedPrivate := settings["first"].RuntimeSettings.MCP
	clearWorkerExecutionSettings(settings)
	if retainedPrivate.Token.Reveal() != "" || settings["first"].RuntimeSettings.MCP != nil || settings["second"].RuntimeSettings.MCP != nil {
		t.Fatal("terminal cleanup retained private MCP material")
	}
}
