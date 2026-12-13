package public

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/getkin/kin-openapi/routers/gorillamux"
	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
)

func TestSharedWorkflowDraftChecks(t *testing.T) {
	var fixture struct {
		Workflow string
		Cases    []struct{ Name, Before, After, Path, Local string }
	}
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "workflow-draft-checks.json"), &fixture); err != nil {
		t.Fatal(err)
	}
	f := newHandlerFixtureWithConfig(t, publicCatalogFixture)
	router, err := gorillamux.NewRouter(loadPublicOpenAPI(t))
	if err != nil {
		t.Fatal(err)
	}
	before := f.configs.Snapshot()
	post := func(t *testing.T, source, key string) *httptest.ResponseRecorder {
		t.Helper()
		path := "/v1/workflows"
		if key == "" {
			path += "/validate"
		}
		body, err := json.Marshal(map[string]string{"manifestYaml": source})
		if err != nil {
			t.Fatal(err)
		}
		req := newPublicContractRequest(http.MethodPost, path, body)
		req.Header.Set("Content-Type", "application/json")
		if key != "" {
			req.Header.Set(idempotencyKeyHeader, key)
		}
		return serveAndValidatePublicContract(t, router, f.handler, req, key == "")
	}
	if rsp := post(t, fixture.Workflow, ""); rsp.Code != 200 || rsp.Body.String() != "{\"valid\":true}\n" {
		t.Fatalf("invalid control: %d %s", rsp.Code, rsp.Body)
	}
	local := 0
	for i, tc := range fixture.Cases {
		if tc.Local != "" {
			local++
		}
		t.Run(tc.Name, func(t *testing.T) {
			if strings.Count(fixture.Workflow, tc.Before) != 1 {
				t.Fatal("edit does not identify a unique range")
			}
			source := strings.Replace(fixture.Workflow, tc.Before, tc.After, 1)
			// Publish first: a previous check cannot supply the failure.
			if rsp := post(t, source, fmt.Sprintf("draft-parity-%d", i)); rsp.Code != http.StatusBadRequest {
				t.Fatalf("direct publication: %d %s", rsp.Code, rsp.Body)
			}
			rsp := post(t, source, "")
			var verdict workflowDraftValidation
			if err := json.Unmarshal(rsp.Body.Bytes(), &verdict); err != nil || rsp.Code != 200 || verdict.Valid || verdict.Issue == nil || verdict.Issue.Path != tc.Path || verdict.Issue.Code != "invalid_workflow" || verdict.Issue.Message == "" {
				t.Fatalf("expected rejection at %q, got %d %s", tc.Path, rsp.Code, rsp.Body)
			}
			if f.configs.Snapshot() != before {
				t.Fatal("failed draft mutated the catalog")
			}
		})
	}
	if local < 4 || len(fixture.Cases)-local < 4 {
		t.Fatal("graph and execution cases are required")
	}
}
