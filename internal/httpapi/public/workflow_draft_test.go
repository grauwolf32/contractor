package public

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"

	"github.com/getkin/kin-openapi/routers/gorillamux"
	"github.com/grauwolf32/contractor/internal/auth"
	"github.com/grauwolf32/contractor/internal/config"
	publicapi "github.com/grauwolf32/contractor/internal/publicclient/generated"
)

func TestPublicWorkflowDraftValidation(t *testing.T) {
	f := newHandlerFixtureWithConfig(t, publicCatalogFixture)
	router, err := gorillamux.NewRouter(loadPublicOpenAPI(t))
	if err != nil {
		t.Fatal(err)
	}
	before := f.configs.Snapshot()
	raw, err := os.ReadFile("testdata/catalog/workflows/artifact_copy_v2_memory.yaml")
	if err != nil {
		t.Fatal(err)
	}
	manifest := strings.Replace(string(raw), "name: artifact-copy", "name: unpublished-copy", 1)
	const route = "/v1/workflows/validate"
	check := func(body []byte, status int) *httptest.ResponseRecorder {
		req := newPublicContractRequest(http.MethodPost, route, body)
		req.Header.Set("Content-Type", "application/json")
		rsp := serveAndValidatePublicContract(t, router, f.handler, req, status == 200)
		if rsp.Code != status || rsp.Body.Len() > maxWorkflowVerdictBytes || rsp.Header().Get("Idempotency-Replayed") != "" {
			t.Fatalf("status %d size %d, want %d", rsp.Code, rsp.Body.Len(), status)
		}
		return rsp
	}
	for _, raw := range []string{"{}", `{"manifestYaml":null}`, `{"manifestYaml":""}`, `{"ManifestYaml":"x"}`, `{"manifestYaml":"x","extra":false}`, `{"manifestYaml":"x","manifestYaml":"y"}`} {
		check([]byte(raw), 400)
	}
	marshal := func(s string) []byte {
		body, err := json.Marshal(publicapi.PublishWorkflowRequest{ManifestYaml: s})
		if err != nil {
			t.Fatal(err)
		}
		return body
	}
	for _, tc := range []struct{ source, path string }{
		{strings.Replace(manifest, "artifact_builder@2", "missing@1", 1), "spec.stages.copy.agents.builder.template"},
		{strings.Replace(manifest, "worker@2", "missing@1", 1), "spec.executionConfig.workers.modelPolicy"},
		{strings.Replace(manifest, "instructions/copy-planner.md", "instructions/missing.md", 1), "spec.stages.copy.instructions.ref"},
		{"kind: *unbound_private_marker", ""},
		{"private_marker: [", ""},
	} {
		rsp := check(marshal(tc.source), 200)
		var verdict workflowDraftValidation
		if err := json.Unmarshal(rsp.Body.Bytes(), &verdict); err != nil || verdict.Valid || verdict.Issue == nil || verdict.Issue.Code != "invalid_workflow" || verdict.Issue.Path != tc.path || strings.Contains(rsp.Body.String(), "private_marker") || strings.Contains(rsp.Body.String(), "instructions/") {
			t.Fatalf("unexpected verdict %s for %q", rsp.Body, tc.path)
		}
	}
	exact := manifest + "\n# é"
	exact += strings.Repeat("x", maxJSONRequestSize-len(marshal(exact)))
	if got := check(marshal(exact), 200); got.Body.String() != "{\"valid\":true}\n" {
		t.Fatalf("maximum: %s", got.Body)
	}
	check(marshal(exact+"a"), 413)
	server := httptest.NewServer(f.handler)
	defer server.Close()
	client, err := publicapi.NewClientWithResponses(server.URL)
	if err != nil {
		t.Fatal(err)
	}
	response, err := client.ValidateWorkflowDraftWithResponse(t.Context(), nil, publicapi.PublishWorkflowRequest{ManifestYaml: manifest}, func(_ context.Context, r *http.Request) error {
		r.Header.Set("Authorization", "Bearer "+testBearerToken)
		return nil
	})
	if err != nil || response.JSON200 == nil || !response.JSON200.Valid || response.JSON200.Issue != nil {
		t.Fatalf("generated client: %v, %#v", err, response)
	}
	if f.configs.Snapshot() != before {
		t.Fatal("draft check swapped snapshot")
	}
	if _, err := before.Workflow("unpublished-copy@2"); err == nil {
		t.Fatal("draft discovered")
	}
	for _, authz := range []int{401, 403} {
		r := httptest.NewRequest(http.MethodPost, route, nil)
		recorder := httptest.NewRecorder()
		if authz == 401 {
			f.handler.ServeHTTP(recorder, r)
		} else {
			mux := http.NewServeMux()
			register(mux, contextHandlers{catalog: &catalogHandlers{}}.routes())
			r = r.WithContext(auth.WithPrincipal(r.Context(), auth.Principal{UserID: "user", Username: "user", Capabilities: []string{auth.CapabilityUser}}))
			mux.ServeHTTP(recorder, r)
		}
		if recorder.Code != authz {
			t.Fatalf("access: %d want %d", recorder.Code, authz)
		}
	}
}

func TestWorkflowVerdictEncodedBounds(t *testing.T) {
	for _, extra := range []int{0, 1} {
		msg := strings.Repeat("é", maxWorkflowIssueBytes/2) + strings.Repeat("x", extra)
		issue := &config.WorkflowDraftIssue{Code: "invalid_workflow", Message: msg, Path: strings.Repeat("<", maxWorkflowVerdictBytes)}
		verdict := draftVerdict(issue)
		if (verdict.Issue.Message == msg) != (extra == 0) || verdict.Issue.Path != "" {
			t.Fatal("incorrect message or path bound")
		}
		var out bytes.Buffer
		if err := json.NewEncoder(&out).Encode(verdict); err != nil {
			t.Fatal(err)
		}
		issue.Path = strings.Repeat("a", maxWorkflowVerdictBytes-out.Len()-len(`,"path":""`)+extra)
		verdict = draftVerdict(issue)
		out.Reset()
		if err := json.NewEncoder(&out).Encode(verdict); err != nil {
			t.Fatal(err)
		}
		if out.Len() > maxWorkflowVerdictBytes || (extra == 0 && out.Len() != maxWorkflowVerdictBytes) || (extra == 1 && verdict.Issue.Path != "") {
			t.Fatalf("encoded size %d", out.Len())
		}
	}
}
