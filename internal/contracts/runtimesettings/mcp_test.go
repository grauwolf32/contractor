package runtimesettings

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

func TestSharedMCPPrivateSettingsAndRedaction(t *testing.T) {
	var fixture struct {
		Settings []struct {
			Name  string
			Value json.RawMessage
			Valid bool
		}
		Private json.RawMessage
	}
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "mcp-gateway", "private-settings-and-redaction-cases.json"), &fixture); err != nil {
		t.Fatal(err)
	}
	for _, c := range fixture.Settings {
		t.Run(c.Name, func(t *testing.T) {
			var value MCPSettings
			err := strictjson.DecodeNonNull(c.Value, &value)
			if err == nil {
				err = value.Validate()
			}
			if (err == nil) != c.Valid {
				t.Fatalf("accepted=%v want=%v", err == nil, c.Valid)
			}
		})
	}
	var private MCPSettings
	if err := strictjson.Decode(fixture.Private, &private); err != nil {
		t.Fatal(err)
	}
	settings := RuntimeSettings{MCP: &private}
	redacted, err := json.Marshal(settings)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(redacted), private.Token.Reveal()) {
		t.Fatal("default encoding exposed MCP token")
	}
	revealed, err := settings.RevealJSON()
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(revealed), private.Token.Reveal()) {
		t.Fatal("allocation wire lost MCP token")
	}
	found := false
	for _, value := range settings.SecretValues() {
		found = found || value == private.Token.Reveal()
	}
	if !found {
		t.Fatal("MCP token missing from shared secret collection")
	}
}
