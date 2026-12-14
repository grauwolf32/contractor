//go:build e2e

package e2e

import (
	"encoding/json"
	"fmt"
	"net/http"
	"slices"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
)

// Common Artifact mechanics are independent of Planner selection. The catalog
// regression covers both exact Planner variants; this proof uses all four real
// modeling templates and their ordinary dedicated mutations/validators.
func testWorkspaceDocuments(t *testing.T) {
	t.Run("project-materials", testPublishedProjectDocuments)
	for _, c := range []struct{ domain, mode, version string }{
		{"openapi", "absent", "3"}, {"openapi", "single", "3"}, {"likec4", "set", "3"},
		{"openapi", "absent", "4"}, {"likec4", "set", "4"},
	} {
		name := c.domain + "-" + c.mode
		if c.version == "4" {
			name += "-4"
		}
		t.Run(name, func(t *testing.T) {
			const document = "Selected product terminology and architecture intent; implementation still requires source evidence."
			stages := domainGatewayStages()
			if c.domain == "openapi" {
				stages = stages[:4]
			} else {
				stages = stages[4:]
			}
			for _, index := range []int{2, 3} {
				var reads []domainGatewayStep
				if c.mode == "single" {
					reads = append(reads, toolGatewayStep("read_artifact", stageReadArguments("material", nil)))
				}
				if c.mode == "set" {
					reads = append(reads, toolGatewayStep("read_artifact", stageReadArguments("materials", nil)), toolGatewayStep("read_artifact", func(request map[string]any) (map[string]any, error) {
						responses := findingsToolResponses(request, "read_artifact")
						raw, err := artifactTextBytes(responses[0]["text"])
						if err != nil {
							return nil, err
						}
						set, err := contracts.DecodeMaterialSet(raw)
						if err != nil {
							return nil, err
						}
						if len(set.Materials) != 1 || set.Materials[0].Digest != contentdigest.Bytes([]byte(document)) || set.Materials[0].ScopeKind != "run" {
							return nil, fmt.Errorf("exact local material missing")
						}
						ref := set.Materials[0].Ref
						return map[string]any{"namespace": ref.Namespace, "name": ref.Name}, nil
					}))
				}
				original := stages[index].steps[0].arguments
				stages[index].steps[0].arguments = func(request map[string]any) (map[string]any, error) {
					if c.mode == "absent" {
						if _, ok := stageArtifact(request, "material"); ok {
							return nil, fmt.Errorf("source-only stage received material")
						}
						if _, ok := stageArtifact(request, "materials"); ok {
							return nil, fmt.Errorf("source-only stage received materials")
						}
					} else {
						responses := findingsToolResponses(request, "read_artifact")
						if len(responses) == 0 {
							return nil, fmt.Errorf("document was not read")
						}
						raw, err := artifactTextBytes(responses[len(responses)-1]["text"])
						if err != nil || string(raw) != document {
							return nil, fmt.Errorf("selected exact document changed: %v", err)
						}
					}
					return original(request)
				}
				stages[index].steps = append(reads, stages[index].steps...)
			}
			h := startConfiguredFindingsHarness(t, stages, nil)
			project := createProjectResource(t, h.client, h.baseURL)
			source := uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "fixture", "source", "application/zip", projectSourceArchive(t))
			seed, media, slot := openAPISeed, "application/yaml", "existing_openapi"
			if c.domain == "likec4" {
				seed, media, slot = likeC4Seed, "text/vnd.likec4", "existing_likec4"
			}
			seedRef := uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "fixture", "seed", media, []byte(seed))
			inputs := map[string]artifactRef{"source": source, slot: seedRef}
			var selected artifactRef
			if c.mode != "absent" {
				selected = uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "fixture", "policy", "text/plain", []byte(document))
				if c.mode == "single" {
					inputs["material"] = selected
				} else {
					raw, err := json.Marshal(contracts.MaterialSet{Schema: contracts.MaterialSetSchema, Materials: []contracts.MaterialDescriptor{{ScopeKind: "project", ScopeID: project.ProjectID, Ref: contracts.ArtifactRef{Namespace: selected.Namespace, Name: selected.Name, Revision: selected.Revision}, Digest: contentdigest.Bytes([]byte(document)), MediaType: "text/plain", SizeBytes: int64(len(document))}}})
					if err != nil {
						t.Fatal(err)
					}
					inputs["materials"] = uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "fixture", "selection", "application/json", raw)
				}
				h.gateway.blockNextRequest()
			}
			rid := postProjectRun(t, h.client, h.baseURL, project.ProjectID, "model-documents", projectRunRequest(c.domain+"-from-workspace@"+c.version, inputs), false)
			if c.mode != "absent" {
				select {
				case <-h.gateway.blockedRequest():
				case <-h.ctx.Done():
					t.Fatal("Run did not reach gateway", h.ctx.Err())
				}
				request, err := http.NewRequestWithContext(h.ctx, http.MethodPut, h.baseURL+"/v1/projects/"+project.ProjectID+"/artifacts/fixture/policy", strings.NewReader("A newer unselected document must not replace the exact old input."))
				if err != nil {
					t.Fatal(err)
				}
				request.Header.Set("Authorization", "Bearer "+publicToken)
				request.Header.Set("Content-Type", "text/plain")
				request.Header.Set("If-Match", fmt.Sprintf("%q", *selected.Revision))
				response := do(t, h.client, request, http.StatusOK)
				response.Body.Close()
				h.gateway.releaseBlockedRequest()
			}
			waitForFindingsRun(t, h, rid, "succeeded")
			if h.gateway.CompletedStages() != 4 || len(h.gateway.Failures()) != 0 {
				t.Fatal("modeling document handoff failed", h.gateway.Failures())
			}
			if c.version == "4" {
				get := func(slot string) []byte {
					data, _ := download(t, h.client, h.baseURL+"/v1/runs/"+rid+"/outputs/"+slot)
					return data
				}
				var manifest struct {
					RunID   string
					Entries map[string]contracts.ExactArtifact
				}
				if err := json.Unmarshal(get("analysis_manifest"), &manifest); err != nil || manifest.RunID != rid || len(manifest.Entries) != 3 {
					t.Fatal("missing analysis sources", err)
				}
				for _, slot := range []string{"dependency_report", "project_report"} {
					if manifest.Entries[slot].Digest != contentdigest.Bytes(get(slot)) {
						t.Fatal("unmatched report digest", slot)
					}
				}
				if c.domain == "openapi" {
					var diff struct {
						BaselineAvailable bool
						Added             []string
					}
					if json.Unmarshal(get("openapi_change_diff"), &diff) != nil || !diff.BaselineAvailable || len(diff.Added) != 1 || len(get("openapi_change_report")) == 0 {
						t.Fatal("missing OpenAPI change")
					}
				} else if !strings.Contains(string(get("likec4_change_patch")), "@@") {
					t.Fatal("missing LikeC4 changes")
				}
			}
		})
	}
}

// Run the current direct and combined builders. The ordinary readers must
// accept the exact Project revisions after their producing Run is gone.
func testPublishedProjectDocuments(t *testing.T) {
	stages := domainGatewayStages()[:2]
	for _, direct := range []bool{false, true} {
		script := domainGatewayStages()
		builder := script[2]
		builder.tools = slices.DeleteFunc(builder.tools, func(name string) bool { return name == "validate_openapi" })
		builder.tools = append(builder.tools, "check_openapi_coverage", "upsert_openapi_paths", "write_text_artifact", "list_skills", "load_skill", "load_skill_resource")
		builder.steps = slices.Insert(builder.steps, 4, toolGatewayStep("set_openapi_info", fixedArguments(map[string]any{
			"title": "Widget Service", "description": "Widget availability by ID.",
		})))
		if direct {
			builder.tools = append(builder.tools, "read_context_history")
			builder.steps = builder.steps[2:] // no discovery reports selected
		}
		validator := script[3].steps
		builder.steps = append(builder.steps[:len(builder.steps)-2], toolGatewayStep("check_openapi_coverage", fixedArguments(nil)))
		builder.steps = append(builder.steps, validator[len(validator)-2:]...)
		builder.steps[len(builder.steps)-2].validate = func(request map[string]any) error {
			results := findingsToolResponses(request, "check_openapi_coverage")
			if len(results) != 1 || results[0]["ready"] != true {
				return fmt.Errorf("document failed coverage and validation: %v", results)
			}
			return nil
		}
		stages = append(stages, builder)
	}
	h := startConfiguredFindingsHarness(t, stages, nil)
	for _, version := range []string{"8", "9"} {
		t.Run("openapi-from-workspace@"+version, func(t *testing.T) {
			project := createProjectResource(t, h.client, h.baseURL, "materials-project-"+version)
			upload := func(name, media string, data []byte) artifactRef {
				return uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "fixture", name, media, data)
			}
			run := func(key, selector string, inputs map[string]artifactRef) runStatus {
				t.Helper()
				body := mustBasicJSON(t, map[string]any{"workflow": selector, "artifacts": inputs})
				id := postProjectRun(t, h.client, h.baseURL, project.ProjectID, key+"-"+version, body, false)
				return waitForFindingsRun(t, h, id, "succeeded")
			}
			source := upload("source", "application/zip", projectSourceArchive(t))
			seed := upload("seed", "application/yaml", []byte(openAPISeed))
			producer := run("builder", "openapi-from-workspace@"+version, map[string]artifactRef{"source": source, "existing_openapi": seed})
			materials := map[string]artifactRef{}
			for _, pub := range producer.OutputPublications {
				if pub.Status != "published" || pub.Target == nil || pub.Target.Revision == nil || pub.Output == "document_manifest" {
					t.Fatalf("unexpected publication: %+v", pub)
				}
				materials[pub.Output] = *pub.Target
			}
			if version == "8" {
				if len(materials) != 7 || len(producer.Outputs) != 7 {
					t.Fatalf("combined builder outputs: %+v", producer.OutputPublications)
				}
			} else if len(materials) != 4 || len(producer.Outputs) != 5 || producer.Outputs["document_manifest"].Revision == nil {
				t.Fatalf("direct builder outputs: %+v", producer.OutputPublications)
			}
			diff, _ := download(t, h.client, h.baseURL+"/v1/runs/"+producer.RunID+"/outputs/openapi_change_diff")
			if !strings.Contains(string(diff), "widgets") {
				t.Fatal("missing document change")
			}
			inventory := []artifactRef{source, seed}
			for _, ref := range materials {
				inventory = append(inventory, ref)
			}
			if version == "9" {
				// A user upload can share the manifest's name, JSON and blob.
				// Its independent address grants no publication of the Run output.
				raw, _ := download(t, h.client, h.baseURL+"/v1/runs/"+producer.RunID+"/outputs/document_manifest")
				uploaded := upload("document_manifest", "application/json", raw)
				inventory = append(inventory, uploaded)
				assertProjectArtifactBytes(t, h.client, h.baseURL, project.ProjectID, uploaded, raw, "application/json")
				basicAuditRequest(t, h, http.MethodGet, "/v1/projects/"+project.ProjectID+"/artifacts/outputs/document_manifest/metadata", nil, "", 0, http.StatusNotFound)
			}
			assertProjectInventory(t, h, project.ProjectID, inventory...)
			deleteASVSBacktraceRun(t, h.ctx, h.client, h.baseURL, producer.RunID)
			assertProjectArtifactBytes(t, h.client, h.baseURL, project.ProjectID, materials["openapi_change_diff"], diff, "application/json")
			owner := upload("chosen", "application/json", []byte(`{"openapi":"3.0.3","info":{"title":"Before","version":"1"},"paths":{}}`))
			assertProjectInventory(t, h, project.ProjectID, append(inventory, owner)...)
			consumer := run("compare", "openapi-diff@2", map[string]artifactRef{"before": owner, "after": materials["openapi"]})
			assertRunProjectAndPublications(t, consumer, project.ProjectID, map[string]string{"diff": "published", "report": "published"})
			if version == "8" {
				inputs := map[string]artifactRef{
					"source":            source,
					"dependency_report": materials["dependency_report"],
					"project_report":    materials["project_report"],
					"manifest":          materials["analysis_manifest"],
				}
				check := run("verify", "analysis-provenance-check@1", inputs)
				raw, _ := download(t, h.client, h.baseURL+"/v1/runs/"+check.RunID+"/outputs/provenance")
				var result struct{ Status, ManifestRunID string }
				if json.Unmarshal(raw, &result) != nil || result.Status != "matched" || result.ManifestRunID != producer.RunID || len(check.OutputPublications) != 0 {
					t.Fatalf("invalid post-purge provenance: %+v", result)
				}
				inputs["project_report"] = upload("changed", "text/markdown", []byte("Unrelated overview"))
				body := mustBasicJSON(t, map[string]any{"workflow": "analysis-provenance-check@1", "artifacts": inputs})
				id := postProjectRun(t, h.client, h.baseURL, project.ProjectID, "reject-change", body, false)
				rejected := waitForFindingsRun(t, h, id, "failed")
				if len(rejected.OutputPublications) != 0 || len(rejected.Outputs) != 0 {
					t.Fatalf("mismatched reports produced results: %+v", rejected.Outputs)
				}
			}
		})
	}
}
