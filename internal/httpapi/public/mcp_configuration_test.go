package public

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/getkin/kin-openapi/openapi3"
	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
)

func TestSharedMCPGatewayPublicSchemasAndCredentialCreation(t *testing.T) {
	var fixture struct {
		Connections []struct {
			Name  string
			Valid bool
			Block json.RawMessage
		} `json:"connections"`
		Credentials []struct {
			Name     string
			Valid    bool
			Material json.RawMessage
		} `json:"credentials"`
	}
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "mcp-gateway", "connection-and-credential-cases.json"), &fixture); err != nil {
		t.Fatal(err)
	}
	document := loadPublicOpenAPI(t)
	for _, c := range fixture.Connections {
		t.Run("connection-"+c.Name, func(t *testing.T) {
			var block any
			if err := json.Unmarshal(c.Block, &block); err != nil {
				t.Fatal(err)
			}
			err := document.Components.Schemas["RuntimeWorkerAuthorPatch"].Value.VisitJSON(map[string]any{"mcp": block}, openapi3.EnableJSONSchema2020(), openapi3.EnableFormatValidation())
			if (err == nil) != c.Valid {
				t.Fatalf("OpenAPI MCP connection accepted=%v, want %v: %v", err == nil, c.Valid, err)
			}
		})
	}
	handlers := newHandlerFixture(t)
	for i, c := range fixture.Credentials {
		t.Run("credential-"+c.Name, func(t *testing.T) {
			id := fmt.Sprintf("mcp-key-%d", i)
			var material any
			if err := json.Unmarshal(c.Material, &material); err != nil {
				t.Fatal(err)
			}
			request := map[string]any{"credentialId": id, "kind": "mcp-gateway-key@1", "material": material}
			err := document.Components.Schemas["CreateRuntimeCredentialRequest"].Value.VisitJSON(request, openapi3.EnableJSONSchema2020(), openapi3.EnableFormatValidation())
			if (err == nil) != c.Valid {
				t.Fatalf("OpenAPI MCP credential accepted=%v, want %v: %v", err == nil, c.Valid, err)
			}
			body, _ := json.Marshal(request)
			response := httptest.NewRecorder()
			handlers.handler.ServeHTTP(response, runtimeMutationRequest(t, http.MethodPost, "/v1/operations/runtime-credentials", string(body), id, "", ""))
			expected := http.StatusBadRequest
			if c.Valid {
				expected = http.StatusCreated
			}
			if response.Code != expected {
				t.Fatalf("MCP create status=%d, want %d", response.Code, expected)
			}
		})
	}
}
