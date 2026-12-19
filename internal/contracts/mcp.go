package contracts

import "regexp"

const (
	MCPToolsetSelector   = "mcp@1"
	maxMCPSelectedTools  = 64
	maxMCPToolNameLength = 64
)

var mcpToolName = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9_.-]*$`)

// ValidateMCPToolSelection applies the narrow portable function contract without
// consulting remote inventory. Exact case and Gateway prefixes are identities.
func ValidateMCPToolSelection(selection ToolsetSelection) error {
	if selection.Ref.ToolsetID != "mcp" {
		return nil
	}
	if selection.Ref.Version != "1" || len(selection.Tools) == 0 || len(selection.Tools) > maxMCPSelectedTools {
		return Invalidf("MCP selection requires mcp@1 and 1 to %d exact tool names", maxMCPSelectedTools)
	}
	seen := make(map[string]struct{}, len(selection.Tools))
	for _, name := range selection.Tools {
		if len(name) > maxMCPToolNameLength || !mcpToolName.MatchString(name) || IsNativeSkillToolName(name) || name == "read_context_history" {
			return Invalidf("MCP selection has an unsupported or reserved tool name")
		}
		if _, duplicate := seen[name]; duplicate {
			return Invalidf("MCP selection has duplicate tool names")
		}
		seen[name] = struct{}{}
	}
	return nil
}
