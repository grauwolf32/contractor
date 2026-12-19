package contracts_test

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
	"github.com/grauwolf32/contractor/internal/contracts/control"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

func TestSharedMCPToolSelectionAndCapabilityCases(t *testing.T) {
	var cases struct {
		Selections []struct {
			Name, Ref string
			Tools     []string
			Valid     bool
		}
		Capabilities []struct {
			Name  string
			Value json.RawMessage
			Valid bool
		}
	}
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "mcp-gateway", "selection-and-capability-cases.json"), &cases); err != nil {
		t.Fatal(err)
	}
	for _, c := range cases.Selections {
		t.Run(c.Name, func(t *testing.T) {
			parts := strings.Split(c.Ref, "@")
			err := contracts.ValidateMCPToolSelection(contracts.ToolsetSelection{Ref: contracts.ToolsetRef{ToolsetID: parts[0], Version: parts[1]}, Tools: c.Tools})
			if (err == nil) != c.Valid {
				t.Fatalf("accepted=%v want=%v: %v", err == nil, c.Valid, err)
			}
		})
	}
	for _, c := range cases.Capabilities {
		t.Run(c.Name, func(t *testing.T) {
			var value control.ToolsetCapability
			err := strictjson.Decode(c.Value, &value)
			if err == nil {
				err = control.ValidateToolsetCapability(value.Ref, value.Tools, value.AllocationDiscovery)
			}
			if (err == nil) != c.Valid {
				t.Fatalf("accepted=%v want=%v: %v", err == nil, c.Valid, err)
			}
		})
	}
}

func TestSharedMCPTemplateRejectsNonADKConsumersAndNativeCollisions(t *testing.T) {
	var allocation struct {
		AgentTemplate contracts.ResolvedAgentTemplate `json:"agentTemplate"`
	}
	if err := json.Unmarshal(contractstest.ReadFixture(t, "valid", "allocation-spec.json"), &allocation); err != nil {
		t.Fatal(err)
	}
	template := allocation.AgentTemplate
	template.Toolsets = []contracts.ToolsetSelection{{Ref: contracts.ToolsetRef{ToolsetID: "mcp", Version: "1"}, Tools: []string{"docs-lookup"}}}
	if err := template.Validate(); err != nil {
		t.Fatal(err)
	}
	for _, runtime := range []string{"tool", "planner"} {
		changed := template.Clone()
		changed.Runtime.RuntimeID = runtime
		if err := changed.Validate(); err == nil {
			t.Fatalf("accepted MCP consumer %s", runtime)
		}
	}
	template.Toolsets[0].Tools = []string{"read_artifact"}
	template.Toolsets = append(template.Toolsets, contracts.ToolsetSelection{Ref: contracts.ToolsetRef{ToolsetID: "run-artifacts", Version: "1"}, Tools: []string{"read_artifact"}})
	if err := template.Validate(); err == nil {
		t.Fatal("accepted a native final-name collision")
	}
}
