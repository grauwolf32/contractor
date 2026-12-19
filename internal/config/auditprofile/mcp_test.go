package auditprofile_test

import (
	"encoding/json"
	"github.com/grauwolf32/contractor/internal/config/auditprofile"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
	"testing"
)

func TestSharedMCPPinnedAuditProgramRejectsEveryClosure(t *testing.T) {
	catalog := loadCatalog(t, copyCatalog(t, "audit-common-catalog"))
	var fixture struct{ Cases []struct{ Document string } }
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "audit-common", "programs.json"), &fixture); err != nil {
		t.Fatal(err)
	}
	selector := resolved.Selector{ID: "mcp-rejection", Version: "1"}
	if _, err := auditprofile.PinProgram(selector, []byte(fixture.Cases[0].Document), catalog.Workflow); err != nil {
		t.Fatal("native profile changed", err)
	}
	lookup := func(ref string) (resolved.ResolvedWorkflow, error) {
		workflow, err := catalog.Workflow(ref)
		if err != nil {
			return workflow, err
		}
		for name, stage := range workflow.Stages {
			for logical, agent := range stage.Agents {
				agent.Template.Toolsets = []contracts.ToolsetSelection{{Ref: contracts.ToolsetRef{ToolsetID: "mcp", Version: "1"}, Tools: []string{"docs-lookup"}}}
				stage.Agents[logical] = agent
				workflow.Stages[name] = stage
				return workflow, nil
			}
		}
		t.Fatal("fixture did not exercise an Agent binding")
		return workflow, nil
	}
	if _, err := auditprofile.PinProgram(selector, []byte(fixture.Cases[0].Document), lookup); err == nil {
		t.Fatal("profile pinned a generic MCP binding")
	}
}
