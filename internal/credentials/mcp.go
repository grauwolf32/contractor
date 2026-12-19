package credentials

import (
	"context"
	"errors"
	"fmt"
	"io"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

type mcpGatewayKeyMaterial struct {
	Endpoint string                 `json:"endpoint"`
	Token    contracts.SecretString `json:"token"`
}

// NewMCPGatewayKeyCredential binds a restricted virtual key to one exact MCP
// endpoint inside the existing encrypted material and create receipt.
func NewMCPGatewayKeyCredential(endpoint, token string) (RuntimeCredentialMaterial, error) {
	parsed, err := contracts.ParseMCPGatewayEndpoint(endpoint)
	if err != nil || !validFieldValue(token, MaximumRuntimeSecretBytes) {
		return RuntimeCredentialMaterial{}, runtimeInvalid("MCP Gateway credential is invalid")
	}
	// Canonical encrypted material requires the original bytes. SecretString's
	// default JSON encoder deliberately emits a redaction marker.
	return newRuntimeCredentialMaterial(RuntimeCredentialMCPGatewayKey, struct {
		Endpoint string `json:"endpoint"`
		Token    string `json:"token"`
	}{Endpoint: parsed.String(), Token: token})
}

// ValidateMCPGatewayCredential checks scope without disclosing or delivering the
// key. The caller holds WithCredentialReferences through its mutation.
func (s *RuntimeCredentialService) ValidateMCPGatewayCredential(ctx context.Context, id, endpoint string) error {
	if s == nil || s.repository == nil {
		return errors.New("Runtime credential service is not configured")
	}
	return (runtimeCredentialValidator{s.repository, s.cipher}).ValidateMCPGatewayCredential(ctx, id, endpoint)
}

// runtimeCredentialValidator uses the caller's connection for both the ordinary
// metadata check and the scoped kind. It never acquires another pool connection.
type runtimeCredentialValidator struct {
	*RuntimeCredentialRepository
	cipher *TokenCipher
}

func (runtimeCredentialValidator) Format(state fmt.State, _ rune) {
	_, _ = io.WriteString(state, "credentials.runtimeCredentialValidator([REDACTED])")
}

func (v runtimeCredentialValidator) ValidateMCPGatewayCredential(ctx context.Context, id, endpoint string) error {
	parsed, err := contracts.ParseMCPGatewayEndpoint(endpoint)
	if err != nil {
		return runtimeInvalid("MCP Gateway credential scope is invalid")
	}
	record, err := v.GetActiveRecord(ctx, id)
	if err != nil {
		return err
	}
	if record.Metadata.Kind != RuntimeCredentialMCPGatewayKey {
		return runtimeInvalid("MCP Gateway credential kind is incompatible")
	}
	if v.cipher == nil {
		return ErrCredentialKeyUnavailable
	}
	material, err := v.cipher.OpenRuntimeCredential(id, record.Metadata.Kind, record.Envelope)
	if err != nil {
		return err
	}
	defer material.Destroy()
	return material.WithPlaintext(func(_ RuntimeCredentialKind, plaintext []byte) error {
		var scope mcpGatewayKeyMaterial
		if err := strictjson.Decode(plaintext, &scope); err != nil {
			return ErrCrypto
		}
		if scope.Endpoint != parsed.String() {
			return runtimeInvalid("MCP Gateway credential is bound to another endpoint")
		}
		return nil
	})
}
