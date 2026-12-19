package controlplane

import (
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/control"
	"testing"
)

func TestMCPMixedFleetMatching(t *testing.T) {
	template := testTemplate(t)
	template.Toolsets = []contracts.ToolsetSelection{{Ref: contracts.ToolsetRef{ToolsetID: "mcp", Version: "1"}, Tools: []string{"docs-lookup"}}}
	binding := testBinding(t, "worker", "worker", template)
	for _, c := range []struct {
		name string
		cap  *control.ToolsetCapability
		want bool
	}{
		{"unavailable", nil, false},
		{"static", &control.ToolsetCapability{Ref: "mcp@1", Tools: []string{"docs-lookup"}}, false},
		{"empty", &control.ToolsetCapability{Ref: "mcp@1", Tools: []string{}}, false},
		{"local-client", &control.ToolsetCapability{Ref: "mcp@1", Tools: []string{}, AllocationDiscovery: true}, true},
	} {
		t.Run(c.name, func(t *testing.T) {
			registration := testRegistration("runtime-" + c.name)
			if c.cap != nil {
				registration.SupportedToolsets = append(registration.SupportedToolsets, *c.cap)
			}
			if got := isBindingCompatible(registration, binding); got != c.want {
				t.Fatalf("compatible=%v want=%v", got, c.want)
			}
			native := testBinding(t, "native", "native", testTemplate(t))
			if !isBindingCompatible(registration, native) {
				t.Fatal("MCP availability changed native eligibility")
			}
		})
	}
}

func TestMCPOperationsProjectsOnlyLocalDiscovery(t *testing.T) {
	clock := newTestClock()
	registry := newTestRegistry(t, clock)
	registration := testRegistration("mcp-local-client")
	registration.SupportedToolsets = append(registration.SupportedToolsets, control.ToolsetCapability{Ref: "mcp@1", Tools: []string{}, AllocationDiscovery: true})
	registration = control.NormalizeAgentRegistration(registration)
	registerReadyWith(t, registry, registration)
	snapshot := registry.SnapshotOperations()
	if err := snapshot.Validate(); err != nil {
		t.Fatal(err)
	}
	found := false
	for _, agent := range snapshot.RuntimeAgents {
		for _, cap := range agent.SupportedToolsets {
			if cap.Ref == "mcp@1" {
				found = true
				if !cap.AllocationDiscovery || len(cap.Tools) != 0 || cap.Tools == nil {
					t.Fatal("lost explicit discovery projection")
				}
			}
		}
	}
	if !found {
		t.Fatal("missing MCP local capability")
	}
}
