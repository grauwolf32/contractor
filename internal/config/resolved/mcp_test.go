package resolved

import (
	"github.com/grauwolf32/contractor/internal/contracts"
	"testing"
)

func TestMCPDiscoveryDescriptorAndInfrastructureBoundary(t *testing.T) {
	d := registeredDescriptors().Toolsets[contracts.MCPToolsetSelector]
	if !d.AllocationDiscovery || len(d.Tools) != 0 || !ToolsetDiscoversAtAllocation("mcp@1") || ToolsetDiscoversAtAllocation("run-artifacts@1") || ToolsetDiscoversAtAllocation("mcp@2") {
		t.Fatal("invalid allocation discovery descriptor")
	}
	template := contracts.ResolvedAgentTemplate{Toolsets: []contracts.ToolsetSelection{{Ref: contracts.ToolsetRef{ToolsetID: "mcp", Version: "1"}, Tools: []string{"docs-lookup"}}}}
	if TemplateUsesControlledHTTP(template) || !TemplateRequiresNetwork(template) || !TemplateRequiresUncontrolledNetwork(template) {
		t.Fatal("MCP infrastructure was mistaken for target transport authority")
	}
	bad := builtInDescriptors()
	v := bad.Toolsets["run-artifacts@1"]
	v.AllocationDiscovery = true
	bad.Toolsets["run-artifacts@1"] = v
	if _, err := normalizeDescriptors(bad); err == nil {
		t.Fatal("allocation discovery escaped its exact descriptor")
	}
	bad = builtInDescriptors()
	v = bad.Toolsets["mcp@1"]
	v.Tools = []string{"docs-lookup"}
	bad.Toolsets["mcp@1"] = v
	if _, err := normalizeDescriptors(bad); err == nil {
		t.Fatal("remote inventory entered the startup descriptor")
	}
}
