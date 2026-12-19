package public

import (
	"encoding/json"
	"github.com/getkin/kin-openapi/openapi3"
	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
	"testing"
)

func TestSharedMCPPublicSelectionAndCapabilitySchemas(t *testing.T) {
	var cases struct {
		Selections []struct {
			Name, Ref string
			Tools     []string
			Valid     bool
		}
		Capabilities []struct {
			Name  string
			Value any
			Valid bool
		}
	}
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "mcp-gateway", "selection-and-capability-cases.json"), &cases); err != nil {
		t.Fatal(err)
	}
	document := loadPublicOpenAPI(t)
	for _, c := range cases.Selections {
		t.Run(c.Name, func(t *testing.T) {
			err := document.Components.Schemas["ToolsetSelection"].Value.VisitJSON(map[string]any{"ref": c.Ref, "tools": c.Tools}, openapi3.EnableJSONSchema2020())
			if (err == nil) != c.Valid {
				t.Fatalf("accepted=%v want=%v: %v", err == nil, c.Valid, err)
			}
		})
	}
	for _, c := range cases.Capabilities {
		t.Run(c.Name, func(t *testing.T) {
			err := document.Components.Schemas["RuntimeToolsetCapability"].Value.VisitJSON(c.Value, openapi3.EnableJSONSchema2020())
			if (err == nil) != c.Valid {
				t.Fatalf("accepted=%v want=%v: %v", err == nil, c.Valid, err)
			}
		})
	}
}
