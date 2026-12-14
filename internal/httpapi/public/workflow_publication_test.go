package public

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"

	"github.com/getkin/kin-openapi/routers/gorillamux"
	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
)

func TestPublicWorkflowPublication(t *testing.T) {
	fixture := newHandlerFixtureWithConfig(t, publicCatalogFixture)
	router, err := gorillamux.NewRouter(loadPublicOpenAPI(t))
	if err != nil {
		t.Fatal(err)
	}
	source, err := os.ReadFile("testdata/catalog/workflows/artifact_copy_v2_memory.yaml")
	if err != nil {
		t.Fatal(err)
	}
	before := fixture.configs.Snapshot()
	var capabilities capabilitiesReader
	first, err := capabilities.bindings(before, "workflow", "", 1, "")
	if err != nil {
		t.Fatal(err)
	}
	manifest := strings.Replace(string(source), "name: artifact-copy", "name: published-copy", 1)
	body, _ := json.Marshal(map[string]string{"manifestYaml": manifest})
	publish := func(body []byte, key string) *httptest.ResponseRecorder {
		request := newPublicContractRequest(http.MethodPost, "/v1/workflows", body)
		request.Header.Set("Content-Type", "application/json")
		request.Header.Set(idempotencyKeyHeader, key)
		return serveAndValidatePublicContract(t, router, fixture.handler, request, false)
	}
	created := publish(body, "workflow-create")
	if created.Code != http.StatusCreated {
		t.Fatalf("publish: %d %s", created.Code, created.Body)
	}
	page, err := capabilities.bindings(fixture.configs.Snapshot(), "workflow", "", 50, "")
	if err != nil {
		t.Fatal(err)
	}
	found := false
	for _, item := range page.Items {
		found = found || item.Selector == "published-copy@2"
	}
	if !found {
		t.Fatal("Eval capabilities omitted publication")
	}
	if _, err := capabilities.bindings(fixture.configs.Snapshot(), "workflow", first.LastKey, 1, first.Snapshot); err == nil {
		t.Fatal("stale Eval cursor accepted")
	}
	replay := publish(body, "workflow-create")
	if replay.Code != 201 || replay.Header().Get("Idempotency-Replayed") != "true" {
		t.Fatalf("replay: %d %s", replay.Code, replay.Body)
	}
	detail := serveAndValidatePublicContract(t, router, fixture.handler, newPublicContractRequest(http.MethodGet, "/v1/workflows/published-copy/versions/2", nil), true)
	if detail.Code != 200 || !bytes.Equal(detail.Body.Bytes(), created.Body.Bytes()) {
		t.Fatal("published detail differs")
	}
	invalid := publish([]byte(`{"manifestYaml":"kind: Workflow","Name":"no"}`), "invalid")
	if invalid.Code != 400 {
		t.Fatalf("strict JSON: %d", invalid.Code)
	}
}

func TestSharedPublicWorkflowProjectMaterial(t *testing.T) {
	fixture := newHandlerFixtureWithConfig(t, publicCatalogFixture)
	source, err := os.ReadFile("testdata/catalog/workflows/artifact_copy_v2_memory.yaml")
	if err != nil {
		t.Fatal(err)
	}
	for i, tc := range contractstest.ProjectMaterialCases(t) {
		t.Run(tc.Name, func(t *testing.T) {
			name := fmt.Sprintf("project-material-%d", i)
			manifest := tc.Manifest(t, strings.Replace(string(source), "name: artifact-copy", "name: "+name, 1))
			data, err := json.Marshal(map[string]string{"manifestYaml": manifest})
			if err != nil {
				t.Fatal(err)
			}
			req := newPublicContractRequest(http.MethodPost, "/v1/workflows", data)
			req.Header.Set("Content-Type", "application/json")
			req.Header.Set(idempotencyKeyHeader, name)
			response := httptest.NewRecorder()
			fixture.handler.ServeHTTP(response, req)
			if !tc.Valid {
				if response.Code != http.StatusBadRequest {
					t.Fatalf("invalid manifest: %d %s", response.Code, response.Body)
				}
				return
			}
			if response.Code != http.StatusCreated {
				t.Fatalf("publish: %d %s", response.Code, response.Body)
			}
			detail := serveQuery(t, fixture.handler, "/v1/workflows/"+name+"/versions/2")
			var workflow workflowResourceResponse
			if err := json.Unmarshal(detail.Body.Bytes(), &workflow); err != nil {
				t.Fatal(err)
			}
			if workflow.Outputs["result"].IsProjectMaterial() != tc.Eligible || !bytes.Equal(detail.Body.Bytes(), response.Body.Bytes()) {
				t.Fatalf("material mismatch: %v", workflow.Outputs)
			}
		})
	}
}
