package control

import (
	"encoding/json"
	"fmt"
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

func TestSharedMCPAllocationScopes(t *testing.T) {
	var cases struct {
		Allocations []struct {
			Name               string
			Selected, Settings bool
			CredentialRefs     int
			Valid              bool
		}
		Private json.RawMessage
	}
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "mcp-gateway", "private-settings-and-redaction-cases.json"), &cases); err != nil {
		t.Fatal(err)
	}
	base := contractstest.ReadFixture(t, "valid", "allocation-spec.json")
	for _, c := range cases.Allocations {
		t.Run(c.Name, func(t *testing.T) {
			var value map[string]any
			if err := json.Unmarshal(base, &value); err != nil {
				t.Fatal(err)
			}
			if c.Selected {
				value["agentTemplate"].(map[string]any)["toolsets"] = []any{map[string]any{"ref": map[string]any{"toolsetId": "mcp", "version": "1"}, "tools": []string{"docs-lookup"}}}
			}
			if c.Settings {
				var private any
				if err := json.Unmarshal(cases.Private, &private); err != nil {
					t.Fatal(err)
				}
				value["runtimeSettings"].(map[string]any)["mcp"] = private
			}
			refs := []any{}
			for i := 0; i < c.CredentialRefs; i++ {
				refs = append(refs, map[string]any{"credentialId": fmt.Sprintf("docs-key%d", i), "kind": "mcp-gateway-key@1"})
			}
			value["resolvedRuntimeConfigProvenance"].(map[string]any)["runtimeCredentialRefs"] = refs
			raw, err := json.Marshal(value)
			if err != nil {
				t.Fatal(err)
			}
			_, err = contracts.DecodePrivateStrict[AllocationSpec](raw)
			if (err == nil) != c.Valid {
				t.Fatalf("accepted=%v want=%v", err == nil, c.Valid)
			}
		})
	}
}
