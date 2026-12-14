//go:build e2e

package e2e

import (
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/projectsitemap"
	"go.yaml.in/yaml/v4"
)

// No Runtime process is started and the fixture has no model gateway. The
// public Run creation, Scheduler, domain join and ArtifactStore are real.
func TestProjectSitemapServerOperationsAcrossProductionProcesses(t *testing.T) {
	if testing.Short() || os.Getenv("CONTRACTOR_TEST_DATABASE_URL") == "" {
		t.Fatal("sitemap operation process gate requires PostgreSQL and a full run")
	}
	root := repoRoot(t)
	h := startPlacementStackWithConfiguration(t, func(target string) {
		for _, name := range []string{"sitemap_openapi_reconcile_v2.yaml", "sitemap_openapi_apply.yaml"} {
			shipped, err := os.ReadFile(filepath.Join(root, "configs", "workflows", name))
			if err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(target, "workflows", name), shipped, 0600); err != nil {
				t.Fatal(err)
			}
		}
		data, err := os.ReadFile(filepath.Join(root, "internal/config/testdata/server-operations/workflows/join.yaml"))
		if err != nil {
			t.Fatal(err)
		}
		for _, name := range []string{"sitemap-join", "sitemap-apply", "sitemap-apply-only"} {
			var definition map[string]any
			if err := yaml.Unmarshal(data, &definition); err != nil {
				t.Fatal(err)
			}
			definition["metadata"].(map[string]any)["name"] = name
			spec := definition["spec"].(map[string]any)
			stage := spec["stages"].(map[string]any)["join-api"].(map[string]any)
			if name != "sitemap-join" {
				stage["operation"].(map[string]any)["ref"] = contracts.SitemapApplyOpenAPIOperation
			}
			if name == "sitemap-apply-only" {
				spec["outputs"] = map[string]any{}
				stage["workflowOutputs"] = map[string]any{}
				stage["result"] = map[string]any{"artifacts": map[string]any{}}
			} else {
				stage["result"].(map[string]any)["artifacts"].(map[string]any)["report"] = map[string]any{"required": false, "mediaTypes": []string{"application/json"}, "from": map[string]any{"namespace": "join-api", "name": "report"}}
			}
			text, err := yaml.Marshal(definition)
			if err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(target, "workflows", name+".yaml"), text, 0600); err != nil {
				t.Fatal(err)
			}
		}
	})
	for _, scenario := range []string{"pure", "apply", "apply-only", "invalid"} {
		t.Run(scenario, func(t *testing.T) {
			var project projectResourceResponse
			h.decode(t, h.operations.request(http.MethodPost, "/v1/projects", map[string]any{"kind": "project", "name": "Sitemap " + scenario, "description": "Server operation fixture"}, http.StatusCreated, map[string]string{"Idempotency-Key": "operation-project-" + scenario}), &project)
			var seeded projectsitemap.Result
			h.decode(t, h.operations.request(http.MethodPost, "/v1/projects/"+project.ProjectID+"/sitemap/mutations", map[string]any{"operation": "declare", "expectedRevision": "absent", "url": "https://example.test/users/me", "method": "GET"}, http.StatusOK, map[string]string{"Idempotency-Key": "seed"}), &seeded)
			source := []byte(`{"openapi":"3.1.0","paths":{"/users/{id}":{"get":{}},"/users/me":{"get":{}},"/declared":{"post":{}}}}`)
			want := "succeeded"
			workflow := "sitemap-join@1"
			if strings.HasPrefix(scenario, "apply") {
				workflow = "sitemap-" + scenario + "@1"
			}
			if scenario == "invalid" {
				source = []byte(`{"openapi":"3.1.0","paths":{"/users":{"$ref":"https://not-contacted.invalid/api"}}}`)
				want = "failed"
			}
			openapi := uploadProjectScopeArtifact(t, h.operations.client, h.operations.baseURL, project.ProjectID, "contracts", "api", "application/json", source)
			body, _ := json.Marshal(map[string]any{"workflow": workflow, "parameters": map[string]string{"api_origin": "https://example.test"}, "artifacts": map[string]any{"sitemap": seeded.Ref, "openapi": openapi}})
			run := postProjectRun(t, h.operations.client, h.operations.baseURL, project.ProjectID, scenario, body, false)
			status := h.terminal(t, run, want)
			if len(status.Attempts) != 1 || status.Attempts[0].PlannerStartedAt != nil || len(status.Attempts[0].Resources) != 0 {
				t.Fatalf("synthetic execution: %+v", status.Attempts)
			}
			stages, err := h.store.ListStageExecutions(h.ctx, run)
			if err != nil || len(stages) != 1 || stages[0].PlannerSessionID != nil || stages[0].PlannerInvocationID != nil {
				t.Fatalf("Planner session: %+v %v", stages, err)
			}
			allocations, err := h.store.ListStageAllocations(h.ctx, stages[0].StageExecutionID)
			if err != nil || len(allocations) != 0 {
				t.Fatalf("allocated Runtime: %+v %v", allocations, err)
			}
			if scenario == "apply-only" {
				h.operations.request(http.MethodGet, "/v1/runs/"+run+"/artifacts/join-api/sitemap", nil, http.StatusNotFound, nil)
				if stages[0].AcceptedResult == nil || !strings.Contains(stages[0].AcceptedResult.Summary, "Published Project sitemap/map@") {
					t.Fatal("bounded result lost publication ref")
				}
			}
			live := h.operations.request(http.MethodGet, "/v1/projects/"+project.ProjectID+"/artifacts/sitemap/map", nil, http.StatusOK, nil)
			document, err := projectsitemap.Decode(live)
			if err != nil {
				t.Fatal(err)
			}
			if (len(document.Rules) > 0) != strings.HasPrefix(scenario, "apply") {
				t.Fatalf("unexpected live publication: %+v", document.Rules)
			}
			if want == "succeeded" && scenario != "apply-only" {
				result := h.operations.request(http.MethodGet, "/v1/runs/"+run+"/artifacts/outputs/sitemap", nil, http.StatusOK, nil)
				joined, err := projectsitemap.Decode(result)
				if err != nil || len(joined.Rules) != 3 {
					t.Fatalf("output map: %s %v", result, err)
				}
				var report struct {
					Schema  string                  `json:"schema"`
					Sitemap contracts.ExactArtifact `json:"sitemap"`
					OpenAPI contracts.ExactArtifact `json:"openapi"`
				}
				h.decode(t, h.operations.request(http.MethodGet, "/v1/runs/"+run+"/artifacts/join-api/report", nil, http.StatusOK, nil), &report)
				if report.Schema != "sitemap-openapi-comparison@1" || report.Sitemap.Ref.Namespace != "inputs" || report.OpenAPI.Ref.Namespace != "inputs" || report.OpenAPI.Validate() != nil {
					t.Fatalf("report lost exact inputs: %+v", report)
				}
			}
		})
	}
	for _, scenario := range []struct {
		name, mediaType, deployment, source string
	}{
		{"json", "application/json", "", `{"openapi":"3.1.0","paths":{"/items":{"get":{}}}}`},
		{"yaml", "application/yaml", "staging", "openapi: 3.1.0\npaths:\n  /items:\n    get: {}\n"},
	} {
		t.Run("catalog-"+scenario.name, func(t *testing.T) {
			testSitemapCatalogWorkflows(t, h, scenario.name, scenario.mediaType, scenario.deployment, scenario.source)
		})
	}
}

func testSitemapCatalogWorkflows(t *testing.T, h *placementProcessHarness, name, mediaType, deployment, source string) {
	t.Helper()
	var project projectResourceResponse
	h.decode(t, h.operations.request(http.MethodPost, "/v1/projects", map[string]any{"kind": "project", "name": "Saved documents " + name, "description": "Catalog test"}, http.StatusCreated, map[string]string{"Idempotency-Key": "catalog-project-" + name}), &project)
	base := "/v1/projects/" + project.ProjectID
	var seed projectsitemap.Result
	h.decode(t, h.operations.request(http.MethodPost, base+"/sitemap/mutations", map[string]any{"operation": "declare", "expectedRevision": "absent", "url": "https://example.test/api/items", "method": "GET"}, http.StatusOK, map[string]string{"Idempotency-Key": "seed-" + name}), &seed)
	contract := uploadProjectScopeArtifact(t, h.operations.client, h.operations.baseURL, project.ProjectID, "contracts", "api", mediaType, []byte(source))
	params := map[string]string{"origin": "https://example.test/api", "contract": "inventory"}
	if deployment != "" {
		params["deployment"] = deployment
	}
	liveRef := func() contracts.ArtifactRef {
		t.Helper()
		var metadata struct {
			Artifact contracts.ArtifactRef `json:"artifact"`
		}
		h.decode(t, h.operations.request(http.MethodGet, base+"/artifacts/sitemap/map/metadata", nil, http.StatusOK, nil), &metadata)
		return metadata.Artifact
	}
	checkMap := func(path string) {
		t.Helper()
		doc, err := projectsitemap.Decode(h.operations.request(http.MethodGet, path, nil, http.StatusOK, nil))
		if err != nil || len(doc.Rules) != 1 || doc.Rules[0].Path != "/api/items" {
			t.Fatalf("contract path missing: %+v %v", doc.Rules, err)
		}
		for _, src := range doc.Sources {
			if src.Provenance.SourceID == doc.Rules[0].SourceID && src.Provenance.Kind == "openapi" && src.Provenance.Deployment == deployment {
				return
			}
		}
		t.Fatal("contract deployment was not retained")
	}
	// Same Project and revision, different kind of material. Even a selection
	// covering every group must not be accepted as the complete map.
	var selected projectsitemap.Document
	h.decode(t, h.operations.request(http.MethodGet, base+"/artifacts/sitemap/map", nil, http.StatusOK, nil), &selected)
	if len(selected.Groups) != 1 {
		t.Fatalf("expected one saved group, got %d", len(selected.Groups))
	}
	snapshot, err := json.Marshal(map[string]any{
		"schema": "project-sitemap-context@1", "source": seed.Ref, "inputs": []contracts.ExactArtifact{},
		"selection": projectsitemap.SnapshotSelection{Revision: *seed.Ref.Revision, Groups: []string{selected.Groups[0].ID}},
		"document":  selected,
	})
	if err != nil {
		t.Fatal(err)
	}
	contextRef := uploadProjectScopeArtifact(t, h.operations.client, h.operations.baseURL, project.ProjectID, "documents", "selection", projectsitemap.SnapshotMediaType, snapshot)
	current := seed.Ref
	for _, step := range []struct {
		key, workflow, report, state string
		outputs                      int
	}{
		{"preview", "sitemap-openapi-reconcile@2", "sitemap_comparison", "succeeded", 2},
		{"publish", "sitemap-openapi-apply@1", "sitemap_publication", "succeeded", 1},
		{"stale", "sitemap-openapi-apply@1", "sitemap_publication", "failed", 0},
	} {
		key := name + "-" + step.key
		request := func(ref contracts.ArtifactRef) map[string]any {
			return map[string]any{"workflow": step.workflow, "parameters": params, "artifacts": map[string]any{"sitemap": ref, "openapi": contract}}
		}
		if step.state == "succeeded" {
			// A rejected input must neither publish a revision nor claim the key.
			var rejected struct {
				Code string `json:"code"`
			}
			h.decode(t, h.operations.request(http.MethodPost, base+"/runs", request(contracts.ArtifactRef(contextRef)), http.StatusBadRequest, map[string]string{"Idempotency-Key": key}), &rejected)
			if rejected.Code != "invalid_request" || !current.SameExact(liveRef()) {
				t.Fatalf("%s rejected context incorrectly: %s", step.workflow, rejected.Code)
			}
		}
		body, err := json.Marshal(request(seed.Ref))
		if err != nil {
			t.Fatal(err)
		}
		run := postProjectRun(t, h.operations.client, h.operations.baseURL, project.ProjectID, key, body, false)
		status := h.terminal(t, run, step.state)
		if len(status.Outputs) != step.outputs || len(status.Attempts) != 1 || status.Attempts[0].PlannerStartedAt != nil {
			t.Fatalf("%s unexpected outputs or execution: %+v", step.key, status)
		}
		if step.key == "preview" {
			assertRunProjectAndPublications(t, status, project.ProjectID, map[string]string{"sitemap_comparison": "published", "sitemap": "published"})
		} else if len(status.OutputPublications) != 0 {
			t.Fatal("sitemap confirmation escaped its Run")
		}
		outputs := "/v1/runs/" + run + "/artifacts/outputs/"
		live := liveRef()
		if step.key == "stale" {
			if !current.SameExact(live) {
				t.Fatal("stale apply changed the published revision")
			}
			h.operations.request(http.MethodGet, outputs+step.report, nil, http.StatusNotFound, nil)
			continue
		}
		var report struct {
			Schema      string                     `json:"schema"`
			Summary     projectsitemap.JoinSummary `json:"summary"`
			Publication *contracts.ArtifactRef     `json:"publication"`
		}
		h.decode(t, h.operations.request(http.MethodGet, outputs+step.report, nil, http.StatusOK, nil), &report)
		if report.Schema != "sitemap-openapi-comparison@1" || report.Summary.DeclaredOnly != 1 || report.Summary.Observed != 0 {
			t.Fatalf("declaration was not reported accurately: %+v", report)
		}
		if step.key == "preview" {
			if report.Publication != nil || !current.SameExact(live) {
				t.Fatal("reconciliation published to the Project")
			}
			checkMap(outputs + "sitemap")
		} else {
			if report.Publication == nil || !report.Publication.SameExact(live) || current.SameExact(live) {
				t.Fatal("apply did not report the actual new Project revision")
			}
			checkMap(base + "/artifacts/sitemap/map")
			h.operations.request(http.MethodGet, outputs+"sitemap", nil, http.StatusNotFound, nil)
			current = live
		}
	}
}
