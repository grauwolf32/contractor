package credentials

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
)

func TestMCPGatewayMaterialStrictRoundTripAndRedaction(t *testing.T) {
	const endpoint = "https://gateway.example/docs/mcp/"
	const secret = "sk-mcp-exact-fixture-secret"
	material, err := DecodeRuntimeCredentialMaterial(RuntimeCredentialMCPGatewayKey,
		[]byte(`{"endpoint":"`+endpoint+`","token":"`+secret+`"}`))
	if err != nil {
		t.Fatal(err)
	}
	defer material.Destroy()
	cipher, err := NewTokenCipher(bytes.Repeat([]byte{0x31}, 32))
	if err != nil {
		t.Fatal(err)
	}
	validator := runtimeCredentialValidator{cipher: cipher}
	for _, value := range []any{validator, &validator} {
		for _, verb := range []string{"%v", "%+v", "%#v", "%s"} {
			if fmt.Sprintf(verb, value) != "credentials.runtimeCredentialValidator([REDACTED])" {
				t.Fatal("scoped validator formatting exposed its private state")
			}
		}
	}
	envelope, err := cipher.SealRuntimeCredential("docs-key", material)
	if err != nil {
		t.Fatal(err)
	}
	opened, err := cipher.OpenRuntimeCredential("docs-key", RuntimeCredentialMCPGatewayKey, envelope)
	if err != nil {
		t.Fatal(err)
	}
	defer opened.Destroy()
	if !bytes.Equal(material.canonical, opened.canonical) {
		t.Fatal("MCP material did not round-trip")
	}
	for _, value := range []*RuntimeCredentialMaterial{&material, &opened} {
		if err := value.WithPlaintext(func(_ RuntimeCredentialKind, raw []byte) error {
			var decoded mcpGatewayKeyMaterial
			if err := json.Unmarshal(raw, &decoded); err != nil {
				return err
			}
			if decoded.Endpoint != endpoint || decoded.Token.Reveal() != secret {
				t.Fatal("canonical MCP material changed the accepted endpoint or token")
			}
			return nil
		}); err != nil {
			t.Fatal(err)
		}
	}
	if bytes.Contains(envelope.Ciphertext, []byte(secret)) {
		t.Fatal("plaintext was stored")
	}
	for _, value := range []any{material, &material, opened, &opened} {
		for _, verb := range []string{"%v", "%+v", "%#v", "%s"} {
			if strings.Contains(fmt.Sprintf(verb, value), secret) {
				t.Fatal("MCP material formatted its token")
			}
		}
		if encoded, err := json.Marshal(value); err == nil && bytes.Contains(encoded, []byte(secret)) {
			t.Fatal("MCP material serialized its token")
		}
	}
	for _, token := range []string{"x", strings.Repeat("x", MaximumRuntimeSecretBytes), "visible internal\t space"} {
		value, err := NewMCPGatewayKeyCredential(endpoint, token)
		if err != nil {
			t.Fatalf("valid bounded token rejected: %v", err)
		}
		value.Destroy()
	}
}

func TestMCPGatewayMaterialRejectsUnknownKeysScopeAndInvalidTokens(t *testing.T) {
	for _, body := range []string{
		`{"token":"secret"}`, `{"endpoint":"https://gateway.example/mcp"}`,
		`{"endpoint":"https://gateway.example/mcp","token":"secret","headers":{}}`,
		`{"endpoint":"https://gateway.example/mcp","token":"secret","Token":"other"}`,
		`{"endpoint":"https://gateway.example/mcp","token":"secret","token":"other"}`,
		`{"endpoint":"http://gateway.example/mcp","token":"secret"}`,
		`{"endpoint":"https://gateway.example/mcp?token=forbidden","token":"secret"}`,
		`{"endpoint":"https://gateway.example/mcp","token":null}`,
	} {
		if value, err := DecodeRuntimeCredentialMaterial(RuntimeCredentialMCPGatewayKey, []byte(body)); err == nil {
			value.Destroy()
			t.Fatal("invalid MCP material accepted")
		}
	}
	for _, token := range []string{"", " leading", "trailing ", "line\nbreak", "\t", "nonascii-é", strings.Repeat("x", MaximumRuntimeSecretBytes+1)} {
		if value, err := NewMCPGatewayKeyCredential("https://gateway.example/mcp", token); err == nil {
			value.Destroy()
			t.Fatal("invalid MCP token accepted")
		}
	}
}

func TestSharedMCPGatewayCredentialCases(t *testing.T) {
	var fixture struct {
		Credentials []struct {
			Name     string          `json:"name"`
			Valid    bool            `json:"valid"`
			Material json.RawMessage `json:"material"`
		} `json:"credentials"`
	}
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "mcp-gateway", "connection-and-credential-cases.json"), &fixture); err != nil {
		t.Fatal(err)
	}
	for _, c := range fixture.Credentials {
		t.Run(c.Name, func(t *testing.T) {
			value, err := DecodeRuntimeCredentialMaterial(RuntimeCredentialMCPGatewayKey, c.Material)
			defer value.Destroy()
			if (err == nil) != c.Valid {
				t.Fatalf("MCP material validity = %v, want %v", err == nil, c.Valid)
			}
		})
	}
}
