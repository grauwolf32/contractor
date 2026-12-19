package runtimesettings

import "github.com/grauwolf32/contractor/internal/contracts"

// MCP connection budgets (LIM-MCP-1 and LIM-MCP-2), applied before hashing a
// RuntimeConfig and shared with its private allocation projection.
const (
	DefaultMCPConnectTimeoutSeconds = 10
	MaxMCPConnectTimeoutSeconds     = 60
	DefaultMCPRPCTimeoutSeconds     = 60
	MaxMCPRPCTimeoutSeconds         = 600
)

// MCPSettings is private material for one eligible ADK allocation. The exact
// endpoint remains bound to its dedicated token; no adapter or model key is inferred.
type MCPSettings struct {
	Endpoint              string                 `json:"endpoint" strictjson:"required"`
	Token                 contracts.SecretString `json:"token" strictjson:"required"`
	CABundlePEM           *string                `json:"caBundlePem,omitempty"`
	ConnectTimeoutSeconds int                    `json:"connectTimeoutSeconds" strictjson:"required"`
	RPCTimeoutSeconds     int                    `json:"rpcTimeoutSeconds" strictjson:"required"`
}

func (s MCPSettings) Validate() error {
	if _, err := contracts.ParseMCPGatewayEndpoint(s.Endpoint); err != nil {
		return contracts.Invalidf("MCP endpoint is invalid")
	}
	if !validFieldValue(s.Token.Reveal(), maxBearerTokenBytes) {
		return contracts.Invalidf("MCP token is invalid")
	}
	if s.CABundlePEM != nil {
		if err := validateCABundle("MCP", *s.CABundlePEM); err != nil {
			return err
		}
	}
	if s.ConnectTimeoutSeconds < 1 || s.ConnectTimeoutSeconds > MaxMCPConnectTimeoutSeconds || s.RPCTimeoutSeconds < 1 || s.RPCTimeoutSeconds > MaxMCPRPCTimeoutSeconds {
		return contracts.Invalidf("MCP timeout is invalid")
	}
	return nil
}
