package control

import (
	"encoding/json"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
	"testing"
)

func TestSharedMCPRegistrationKeepsExplicitDiscovery(t *testing.T) {
	registration, err := contracts.DecodePrivateStrict[AgentRegistration](contractstest.ReadFixture(t, "valid", "agent-registration.json"))
	if err != nil {
		t.Fatal(err)
	}
	registration.SupportedToolsets = append(registration.SupportedToolsets, ToolsetCapability{Ref: "mcp@1", Tools: []string{}, AllocationDiscovery: true})
	if err := registration.Validate(); err != nil {
		t.Fatal(err)
	}
	normalized := NormalizeAgentRegistration(registration)
	raw, err := json.Marshal(normalized)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := contracts.DecodePrivateStrict[AgentRegistration](raw); err != nil {
		t.Fatal(err)
	}
}
