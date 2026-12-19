package runtimesettings

// MCP connection budgets (LIM-MCP-1 and LIM-MCP-2), applied before hashing a
// RuntimeConfig and shared with its private allocation projection.
const (
	DefaultMCPConnectTimeoutSeconds = 10
	MaxMCPConnectTimeoutSeconds     = 60
	DefaultMCPRPCTimeoutSeconds     = 60
	MaxMCPRPCTimeoutSeconds         = 600
)
