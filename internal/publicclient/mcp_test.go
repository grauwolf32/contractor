package publicclient

import (
	"encoding/json"
	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
	publicapi "github.com/grauwolf32/contractor/internal/publicclient/generated"
	"testing"
)

func TestSharedMCPGeneratedClientRetainsExactSelectionsAndDiscovery(t *testing.T) {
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
		if !c.Valid {
			continue
		}
		t.Run(c.Name, func(t *testing.T) {
			value := publicapi.ToolsetSelection{Ref: c.Ref, Tools: c.Tools}
			raw, err := json.Marshal(value)
			if err != nil {
				t.Fatal(err)
			}
			var decoded publicapi.ToolsetSelection
			if err := json.Unmarshal(raw, &decoded); err != nil {
				t.Fatal(err)
			}
			if decoded.Ref != c.Ref || len(decoded.Tools) != len(c.Tools) {
				t.Fatal("selection changed")
			}
			for i, name := range c.Tools {
				if name != decoded.Tools[i] {
					t.Fatal("tool identity changed")
				}
			}
		})
	}
	for _, c := range cases.Capabilities {
		if !c.Valid {
			continue
		}
		t.Run(c.Name, func(t *testing.T) {
			var value publicapi.RuntimeToolsetCapability
			if err := json.Unmarshal(c.Value, &value); err != nil {
				t.Fatal(err)
			}
			raw, err := json.Marshal(value)
			if err != nil {
				t.Fatal(err)
			}
			contractstest.AssertSemanticJSONEqual(t, c.Value, raw)
		})
	}
}
