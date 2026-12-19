package auditservice

import (
	"github.com/grauwolf32/contractor/internal/config/auditprofile"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"testing"
)

func TestMCPAuditAdmissionRejectsEveryBinding(t *testing.T) {
	native := resolved.ResolvedWorkflow{Stages: map[string]resolved.ResolvedStage{"first": {Agents: map[string]resolved.ResolvedAgentBinding{"native": {Template: contracts.ResolvedAgentTemplate{}}}}}}
	profile := auditprofile.PinnedProgram{Workflows: map[string]resolved.ResolvedWorkflow{"check": native}}
	for _, policy := range []contracts.ActiveChecksPolicy{contracts.ActiveChecksAutomatic, contracts.ActiveChecksProhibited} {
		if _, err := commonActiveCheckPolicy(profile, policy); err != nil {
			t.Fatal("native policy changed", err)
		}
	}
	native.Stages["callee/second"] = resolved.ResolvedStage{Agents: map[string]resolved.ResolvedAgentBinding{"lookup": {Template: contracts.ResolvedAgentTemplate{Toolsets: []contracts.ToolsetSelection{{Ref: contracts.ToolsetRef{ToolsetID: "mcp", Version: "1"}, Tools: []string{"docs-lookup"}}}}}}}
	for _, policy := range []contracts.ActiveChecksPolicy{contracts.ActiveChecksAutomatic, contracts.ActiveChecksProhibited} {
		if err := auditprofile.ValidateWorkflowMCPPolicy(native); err == nil {
			t.Fatal("profile admitted nested MCP")
		}
		if _, err := commonActiveCheckPolicy(profile, policy); err == nil {
			t.Fatal("launch admitted generic MCP")
		}
	}
}
