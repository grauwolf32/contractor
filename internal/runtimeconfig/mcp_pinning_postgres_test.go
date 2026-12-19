package runtimeconfig_test

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/agentprincipal"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/credentials"
	"github.com/grauwolf32/contractor/internal/credentials/credentialstest"
	pg "github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/grauwolf32/contractor/internal/persistence/postgrestest"
	"github.com/grauwolf32/contractor/internal/runtimeconfig"
	"github.com/grauwolf32/contractor/internal/runtimeconfig/runtimeconfigtest"
	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
)

type mcpPinNoMaterial struct {
	runtimeconfig.RuntimeCredentialValidator
	calls int
}

func (v *mcpPinNoMaterial) ValidateMCPGatewayCredential(context.Context, string, string) error {
	v.calls++
	return errors.New("unselected MCP scope lookup")
}

func TestMCPPostgresDefaultRunPinsAndConcurrentRebind(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 60*time.Second)
	defer cancel()
	pool := postgrestest.NewPool(t, ctx, "", postgrestest.Options{Configure: func(c *pgxpool.Config) { c.MaxConns = 2 }})
	if _, err := pg.ApplyMigrations(ctx, pool, pg.MigrationBudgets{}); err != nil {
		t.Fatal(err)
	}
	service, _ := credentialstest.NewRuntimeService(t, pool)
	publisher, err := runtimeconfig.NewPublisher(runtimeconfig.PublisherOptions{Pool: pool, RuntimeCredentials: service, PlannerTelemetryAdapters: runtimeconfigtest.PlannerTelemetryAdapterCatalogFunc(func(ref string) bool { return ref == "otlp-http@1" })})
	if err != nil {
		t.Fatal(err)
	}
	bindings, err := runtimeconfig.NewBindingService(service)
	if err != nil {
		t.Fatal(err)
	}
	management, err := runtimeconfig.NewManagementService(pool, publisher, bindings, agentprincipal.LabelHolders{})
	if err != nil {
		t.Fatal(err)
	}
	publish := func(id string) runtimeconfig.Ref {
		material, err := credentials.NewMCPGatewayKeyCredential("https://gateway.example/docs/mcp/", "fixture-mcp-pin-"+id)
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
	first, second := publish("pin-key-a"), publish("pin-key-b")
	repo := runtimeconfig.NewRepository(pool)
	rebind := func(ref runtimeconfig.Ref, key string) error {
		binding, err := repo.GetBinding(ctx, "default")
		if err != nil {
			return err
		}
		_, err = management.Rebind(ctx, "default", binding.Revision, ref, key, "operator", time.Now().UTC())
		return err
	}
	if err := rebind(first, "default-first"); err != nil {
		t.Fatal(err)
	}
	pin := func(labels []string, required bool) (runtimeconfig.RunSnapshot, error) {
		var result runtimeconfig.RunSnapshot
		err := service.WithCredentialReferences(ctx, func() error {
			return pg.InTxWithRetry(ctx, pool, pgx.TxOptions{IsoLevel: pgx.RepeatableRead}, func(tx pgx.Tx) error {
				validator, err := service.ForRuntimeTransaction(tx)
				if err != nil {
					return err
				}
				result, err = runtimeconfig.PinRunSnapshot(ctx, tx, labels, validator, runtimeconfig.TransactionLLMCredentialLookup{}, resolved.RuntimeRequirements{MCP: required})
				return err
			})
		})
		return result, err
	}
	accepted, err := pin(nil, true)
	if err != nil {
		t.Fatal(err)
	}
	if accepted.Default.Config != first || len(accepted.RuntimeCredentialIDs) != 1 || accepted.RuntimeCredentialIDs[0] != "pin-key-a" {
		t.Fatal("default connection was not pinned exactly")
	}
	if _, err := management.CreateBinding(ctx, "override", second, "bind-override", "operator", time.Now().UTC()); err != nil {
		t.Fatal(err)
	}
	overridden, err := pin([]string{"override"}, true)
	if err != nil || len(overridden.RuntimeCredentialIDs) != 2 {
		t.Fatal("source credential references were lost", err)
	}
	// Native consumers preserve ordinary merge validation, but cannot open MCP material.
	if err := pg.InTx(ctx, pool, pgx.TxOptions{}, func(tx pgx.Tx) error {
		base, err := service.ForRuntimeTransaction(tx)
		if err != nil {
			return err
		}
		deny := &mcpPinNoMaterial{RuntimeCredentialValidator: base}
		native, err := runtimeconfig.PinRunSnapshot(ctx, tx, nil, deny, runtimeconfig.TransactionLLMCredentialLookup{}, resolved.RuntimeRequirements{})
		if err != nil {
			return err
		}
		if deny.calls != 0 || len(native.RuntimeCredentialIDs) != 0 {
			return errors.New("native pin requested or retained MCP credentials")
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	for iteration := 0; iteration < 8; iteration++ {
		if err := rebind(first, fmt.Sprintf("reset-%d", iteration)); err != nil {
			t.Fatal(err)
		}
		var observed runtimeconfig.RunSnapshot
		var view runtimeconfig.BindingView
		var pinErr, rebindErr, viewErr error
		var joined sync.WaitGroup
		joined.Add(3)
		start := make(chan struct{})
		go func() { defer joined.Done(); <-start; observed, pinErr = pin(nil, true) }()
		go func() { defer joined.Done(); <-start; rebindErr = rebind(second, fmt.Sprintf("race-%d", iteration)) }()
		go func() { defer joined.Done(); <-start; view, viewErr = management.GetBindingView(ctx, "default") }()
		close(start)
		joined.Wait()
		if pinErr != nil || rebindErr != nil || viewErr != nil {
			t.Fatalf("pin/rebind/view race failed: %v / %v / %v", pinErr, rebindErr, viewErr)
		}
		version, err := repo.GetVersionByRef(ctx, view.Ref)
		if err != nil || view.Summary.MCP != runtimeconfig.Summarize(version.Spec).MCP || view.Summary.MCP.State != "configured" {
			t.Fatal("MCP view mixed a binding revision and another connection", err)
		}
		expected := "pin-key-a"
		if observed.Default.Config == second {
			expected = "pin-key-b"
		} else if observed.Default.Config != first {
			t.Fatal("race observed an unselected immutable version")
		}
		if len(observed.RuntimeCredentialIDs) != 1 || observed.RuntimeCredentialIDs[0] != expected {
			t.Fatal("race mixed a binding revision with another credential")
		}
	}
	if accepted.Default.Config != first || accepted.RuntimeCredentialIDs[0] != "pin-key-a" {
		t.Fatal("later rebind changed the accepted snapshot")
	}
}
