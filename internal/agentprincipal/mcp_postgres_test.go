package agentprincipal

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/runtimeconfig"
	"github.com/grauwolf32/contractor/internal/runtimeconfig/runtimeconfigtest"
	"github.com/jackc/pgx/v5"
)

// One fixture credential with the same exact kind/scope invariant as the real
// catalog. Principal tests exercise its real locks and rows, not encryption.
type mcpAgentCatalog struct{ allowRuntimeCredentialCatalog }

func (mcpAgentCatalog) ValidateMCPGatewayCredential(_ context.Context, id, endpoint string) error {
	if id != "docs-key" || endpoint != "https://gateway.example/docs/mcp" {
		return runtimeconfig.ErrInvalid
	}
	return nil
}
func (mcpAgentCatalog) ForRuntimeTransaction(pgx.Tx) (runtimeconfig.RuntimeCredentialValidator, error) {
	return mcpAgentCatalog{}, nil
}

func TestMCPPostgresAgentAssignmentAndReverseRebindExclusion(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 45*time.Second)
	defer cancel()
	f := newAgentLabelFixture(t, ctx, 1)
	principalService, err := NewService(ServiceOptions{Pool: f.pool, DeletionGuard: &recordingDeletionGuard{}})
	if err != nil {
		t.Fatal(err)
	}
	publisher, err := runtimeconfig.NewPublisher(runtimeconfig.PublisherOptions{Pool: f.pool, RuntimeCredentials: mcpAgentCatalog{}, PlannerTelemetryAdapters: runtimeconfigtest.PlannerTelemetryAdapterCatalogFunc(func(string) bool { return true })})
	if err != nil {
		t.Fatal(err)
	}
	bindings, err := runtimeconfig.NewBindingService(mcpAgentCatalog{})
	if err != nil {
		t.Fatal(err)
	}
	management, err := runtimeconfig.NewManagementService(f.pool, publisher, bindings, LabelHolders{})
	if err != nil {
		t.Fatal(err)
	}
	repository := runtimeconfig.NewRepository(f.pool)
	profiles := []string{`{"mcp":{"endpoint":"https://gateway.example/docs/mcp","credential":"docs-key"}}`, `{"mcp":null}`, `{"mcp":null,"telemetry":null}`}
	refs := []runtimeconfig.Ref{}
	for i, worker := range profiles {
		name := fmt.Sprintf("mcp-profile-%d", i)
		document := []byte(`{"apiVersion":"contractor/v1alpha1","kind":"RuntimeConfig","metadata":{"name":"` + name + `","version":"1"},"spec":{"worker":` + worker + `}}`)
		published, err := publisher.Publish(ctx, document, "publish-"+name, "operator")
		if err != nil {
			t.Fatal(err)
		}
		refs = append(refs, published.Version.Ref)
		if _, err := management.CreateBinding(ctx, name, published.Version.Ref, "bind-"+name, "operator", f.now); err != nil {
			t.Fatal(err)
		}
		id := fmt.Sprintf("%064x", i+0xc0)
		if _, err := principalService.Register(ctx, id); err != nil {
			t.Fatal(err)
		}
		if _, err := principalService.ReplaceLabelsIdempotent(ctx, id, 1, []string{name}, "assign-"+name, "operator", f.now); !errors.Is(err, runtimeconfig.ErrAgentLabelNotApplicable) {
			t.Fatalf("MCP assignment accepted: %v", err)
		}
	}
	id := strings.Repeat("d", 64)
	registerPrincipalWithLabels(t, ctx, principalService, id, f.labels)
	for i, ref := range refs {
		if _, err := management.Rebind(ctx, f.labels[0], 1, ref, fmt.Sprintf("reverse-%d", i), "operator", f.now); !errors.Is(err, runtimeconfig.ErrAgentLabelNotApplicable) {
			t.Fatalf("reverse MCP rebind accepted: %v", err)
		}
		binding, err := repository.GetBinding(ctx, f.labels[0])
		if err != nil || binding.Ref != f.refs[0] || binding.Revision != 1 {
			t.Fatal("rejected rebind changed the binding")
		}
	}
	for i := 0; i < 4; i++ {
		label := fmt.Sprintf("race-%d", i)
		id := fmt.Sprintf("%064x", i+0xe0)
		if _, err := management.CreateBinding(ctx, label, f.refs[0], "create-"+label, "operator", f.now); err != nil {
			t.Fatal(err)
		}
		if _, err := principalService.Register(ctx, id); err != nil {
			t.Fatal(err)
		}
		start := make(chan struct{})
		var wait sync.WaitGroup
		wait.Add(2)
		var assignErr, rebindErr error
		go func() {
			defer wait.Done()
			<-start
			_, assignErr = principalService.ReplaceLabelsIdempotent(ctx, id, 1, []string{label}, "assign-"+label, "operator", f.now)
		}()
		go func() {
			defer wait.Done()
			<-start
			_, rebindErr = management.Rebind(ctx, label, 1, refs[1], "rebind-"+label, "operator", f.now)
		}()
		close(start)
		wait.Wait()
		switch {
		case assignErr == nil:
			if !errors.Is(rebindErr, runtimeconfig.ErrAgentLabelNotApplicable) && !errors.Is(rebindErr, runtimeconfig.ErrPrecondition) {
				t.Fatalf("assignment failed to fence rebind: %v", rebindErr)
			}
		case rebindErr == nil:
			if !errors.Is(assignErr, runtimeconfig.ErrAgentLabelNotApplicable) && !errors.Is(assignErr, runtimeconfig.ErrPrecondition) {
				t.Fatalf("rebind failed to fence assignment: %v", assignErr)
			}
		default:
			t.Fatalf("race had no valid winner: assign=%v rebind=%v", assignErr, rebindErr)
		}
		current, err := repository.GetBinding(ctx, label)
		if err != nil {
			t.Fatal(err)
		}
		if assignErr == nil && (current.Ref != f.refs[0] || current.Revision != 1) {
			t.Fatal("assigned Agent acquired an MCP profile")
		}
		if rebindErr == nil && (current.Ref != refs[1] || current.Revision != 2) {
			t.Fatal("winning MCP rebind was not retained")
		}
	}
}
