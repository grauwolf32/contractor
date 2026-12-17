package public

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"testing"

	"github.com/getkin/kin-openapi/routers/gorillamux"
	"github.com/grauwolf32/contractor/internal/config"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/settingsstore"
)

func TestModelSelectionReplaceAndConflictPreserveSavedModels(t *testing.T) {
	fixture := newHandlerFixture(t)
	get := func() (*httptest.ResponseRecorder, config.ModelSelectionInfo) {
		response := httptest.NewRecorder()
		fixture.handler.ServeHTTP(response, authenticatedRequest(http.MethodGet, "/v1/operations/settings/models", bytes.NewReader(nil)))
		var value config.ModelSelectionInfo
		if err := json.Unmarshal(response.Body.Bytes(), &value); err != nil || response.Code != 200 {
			t.Fatalf("GET models: %d %s %v", response.Code, response.Body.String(), err)
		}
		return response, value
	}
	original, initial := get()
	if initial.Selection.DefaultModel != "fixture-a" || original.Header().Get("ETag") == "" {
		t.Fatal("missing initial model selection")
	}
	put := func(body, etag string) *httptest.ResponseRecorder {
		request := authenticatedRequest(http.MethodPut, "/v1/operations/settings/models", bytes.NewReader([]byte(body)))
		request.Header.Set("Content-Type", "application/json")
		request.Header.Set("If-Match", etag)
		response := httptest.NewRecorder()
		fixture.handler.ServeHTTP(response, request)
		return response
	}
	body := `{"defaultModel":"fixture-b","roles":{"summarizer":"fixture-a","assistant":"fixture-a"}}`
	replaced := put(body, original.Header().Get("ETag"))
	if replaced.Code != 200 {
		t.Fatalf("PUT models: %d %s", replaced.Code, replaced.Body.String())
	}
	saved, current := get()
	if current.Selection.DefaultModel != "fixture-b" || current.Selection.Roles["summarizer"] != "fixture-a" || current.Selection.Roles["assistant"] != "fixture-a" || current.Revision != "2" {
		t.Fatalf("saved models: %+v", current)
	}
	noop := put(body, saved.Header().Get("ETag"))
	if noop.Code != 200 || noop.Body.String() != saved.Body.String() {
		t.Fatalf("no-op models changed: %d %s", noop.Code, noop.Body.String())
	}
	for _, test := range []struct {
		body, etag string
		status     int
	}{
		{`{"defaultModel":"fixture-a","roles":{}}`, original.Header().Get("ETag"), 412},
		{`{"defaultModel":"missing","roles":{}}`, saved.Header().Get("ETag"), 400},
		{`{"defaultModel":"fixture-a","roles":{"worker":null}}`, saved.Header().Get("ETag"), 400},
		{`{"defaultModel":"fixture-a","roles":{"other":"fixture-b"}}`, saved.Header().Get("ETag"), 400},
		{`{"defaultModel":"fixture-a","roles":{},"model":"other"}`, saved.Header().Get("ETag"), 400},
		{`{"defaultModel":"fixture-a","defaultModel":"fixture-b","roles":{}}`, saved.Header().Get("ETag"), 400},
		{body, `W/` + saved.Header().Get("ETag"), 400},
		{body, `"2"`, 400},
	} {
		response := put(test.body, test.etag)
		if response.Code != test.status {
			t.Fatalf("rejected models: %d want %d: %s", response.Code, test.status, response.Body.String())
		}
		latest, _ := get()
		if latest.Body.String() != saved.Body.String() {
			t.Fatal("rejected model replacement changed saved settings")
		}
	}
}

func TestProjectModelSettings(t *testing.T) {
	fixture := newHandlerFixture(t)
	router, err := gorillamux.NewRouter(loadPublicOpenAPI(t))
	if err != nil {
		t.Fatal(err)
	}
	fixture.settings.value.ModelLimits = map[string]int{"fixture-a": 1, "fixture-b": 4}
	fixture.settings.value.CatalogDigest = "sha256:" + strings.Repeat("b", 64)
	call := func(method, path, body, rev string, want int) []byte {
		t.Helper()
		req := authenticatedRequest(method, "/v1/projects"+path, bytes.NewReader([]byte(body)))
		if method != "GET" {
			req.Header.Set("Content-Type", "application/json")
		}
		if rev != "" {
			req.Header.Set("If-Match", strconv.Quote(rev))
		}
		if method == "POST" {
			req.Header.Set("Idempotency-Key", "preference")
		}
		var res *httptest.ResponseRecorder
		if method == http.MethodGet {
			res = serveAndValidatePublicContract(t, router, fixture.handler,
				newPublicContractRequest(method, "/v1/projects"+path, nil), true)
		} else {
			res = httptest.NewRecorder()
			fixture.handler.ServeHTTP(res, req)
		}
		if res.Code != want {
			t.Fatalf("%s %s: %d %s", method, path, res.Code, res.Body.String())
		}
		if method == "GET" && res.Header().Get("Cache-Control") != "no-store" {
			t.Fatal("cacheable model selection")
		}
		return res.Body.Bytes()
	}
	call("POST", "", `{"kind":"project","name":"Settings"}`, "", 201)
	const path = "/project_fixed"
	get := func(source, id string, limit int) {
		t.Helper()
		data := call("GET", path+"/model-selection", "", "", 200)
		var v projectModelSelection
		if err := json.Unmarshal(data, &v); err != nil || v.Source != source || !v.Available || v.Selection == nil || v.Selection.DefaultModel != id || len(v.ModelLimits) != 1 || v.ModelLimits[id] != limit || bytes.Contains(data, []byte("upstreamModel")) {
			t.Fatalf("projection: %s %v", data, err)
		}
	}
	get("server", "fixture-a", 1)
	call("PATCH", path, `{"name":"bad","modelId":"missing"}`, "1", 400)
	call("PATCH", path, `{"modelId":"fixture-b"}`, "1", 200)
	get("project", "fixture-b", 4)
	call("PATCH", path, `{"modelId":null}`, "1", 412)
	call("PATCH", path, `{"description":"same choice"}`, "2", 200)
	get("project", "fixture-b", 4)
	call("PATCH", path, `{"modelId":null}`, "3", 200)
	get("server", "fixture-a", 1)
}

func TestProjectModelPreview(t *testing.T) {
	f := newHandlerFixture(t)
	call := func(method, path, body string, want int) projectModelSelection {
		t.Helper()
		r := authenticatedRequest(method, "/v1/projects"+path, bytes.NewReader([]byte(body)))
		if method == "POST" {
			r.Header.Set("Content-Type", "application/json")
			r.Header.Set("Idempotency-Key", "preview")
		}
		w := httptest.NewRecorder()
		f.handler.ServeHTTP(w, r)
		if w.Code != want {
			t.Fatalf("%s: %d %s", path, w.Code, w.Body.String())
		}
		var v projectModelSelection
		if want == 200 {
			if err := json.Unmarshal(w.Body.Bytes(), &v); err != nil || v.Profiles == nil || v.Digest == "" {
				t.Fatalf("%s: %v", w.Body, err)
			}
		}
		return v
	}
	call("POST", "", "{\"kind\":\"project\",\"name\":\"preview\"}", 201)
	const path = "/project_fixed/model-selection?"
	for _, q := range []string{"workflow=", "workflow=bad", "workflow=x@1&auditProfile=y@1", "workflow=x@1&workflow=x@1"} {
		call("GET", path+q, "", 400)
	}
	call("GET", "/project_foreign/model-selection?workflow=artifact-copy@1", "", 404)
	v := call("GET", path+"workflow=artifact-copy@1", "", 200)
	f.settings.value.ModelLimits["*"] = 7
	changed := call("GET", path+"workflow=artifact-copy@1", "", 200)
	if v.Digest != changed.Digest || len(*v.Profiles) != 1 || changed.ModelLimits["*"] != 7 {
		t.Fatalf("capacity changed preview: %+v %+v", v, changed)
	}
	call("POST", "/project_fixed/runs", "{\"workflow\":\"artifact-copy@1\",\"expectedModelSelectionDigest\":\""+v.Digest+"\"}", 400)
}

func TestProjectModelPreviewOrigins(t *testing.T) {
	inv := settingsstore.ModelInventory{Aliases: map[string]string{}}
	usage := map[string]*modelUse{}
	cfg := resolved.ResolvedStageExecutionConfig{Agents: map[string]resolved.ResolvedConsumerExecutionConfig{"tool": {}}}
	for i := range 32 {
		id := "model-" + strconv.Itoa(i)
		inv.Aliases[id] = id
		cfg.Agents[id] = resolved.ResolvedConsumerExecutionConfig{ModelPolicy: contracts.ResolvedModelPolicy{Model: id}, Origins: resolved.ExecutionConfigOrigins{ModelPolicy: "project.modelSelection.worker"}, CompactorModelPolicy: &contracts.ResolvedModelPolicy{Model: "model-0"}}
	}
	var stage resolved.ResolvedStage
	stage.ExecutionConfig = cfg
	stage.On.Failed.Escalate = &resolved.EscalateTransition{ExecutionConfig: resolved.ResolvedEscalationExecutionConfig{Effective: resolved.ResolvedStageExecutionConfig{Planner: &resolved.ResolvedConsumerExecutionConfig{ModelPolicy: contracts.ResolvedModelPolicy{Model: "model-1"}}}}}
	groupModelUse(usage, inv, resolved.ResolvedWorkflow{Stages: map[string]resolved.ResolvedStage{"one": stage, "two": stage}})
	if len(usage) != 32 || len(usage["model-0"].Base) != 2 || strings.Join(usage["model-1"].Alternatives, ",") != "planner.workflow" || usage["model-1"].Base[0] != "worker.project" {
		t.Fatal(usage)
	}
}
