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
	"github.com/grauwolf32/contractor/internal/contracts/auditcontract"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
)

// Exercise the selected archive/filesystem readers and domain tools unchanged.
// The composite case also executes the ordinary deterministic Server operation.
func testAnalysisDocuments(t *testing.T) {
	for _, c := range []struct{ domain, mode, workflow string }{
		{"openapi", "absent", "openapi-from-analysis@2"},
		{"likec4", "set", "likec4-from-analysis@2"},
		{"openapi", "absent", "openapi-from-analysis@5"},
		{"likec4", "set", "likec4-from-analysis@5"},
		{"openapi", "single", "source-openapi-prepare-work@4"},
	} {
		t.Run(c.workflow+"-"+c.mode, func(t *testing.T) {
			const document = "Selected product terminology and architecture intent; implementation still requires source evidence."
			preparation := c.workflow == "source-openapi-prepare-work@4"
			stages := domainGatewayStages()
			firstModel := 0
			if preparation {
				stages = stages[:4]
				firstModel = 2
			} else if c.domain == "openapi" {
				stages = stages[2:4]
				for i := range stages {
					stages[i].tools = slices.DeleteFunc(stages[i].tools, func(name string) bool {
						return slices.Contains([]string{"changed_paths", "diff", "rollback_changes"}, name)
					})
				}
			} else {
				stages = stages[6:]
				for i := range stages {
					stages[i].tools = slices.DeleteFunc(stages[i].tools, func(name string) bool {
						return slices.Contains([]string{"changed_paths", "diff", "rollback_changes", "ls", "glob", "grep", "read_file"}, name)
					})
					stages[i].tools = append(stages[i].tools, "search_source", "read_source")
				}
				stages[0].tools = append(stages[0].tools, "list_source_files")
				stages = []domainGatewayStage{likeC4BuildGatewayStage(stages[0].tools), likeC4ValidateGatewayStage(stages[1].tools)}
			}
			for _, index := range []int{firstModel, firstModel + 1} {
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
			if !preparation {
				inputs["dependency_report"] = uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "fixture", "dependencies", "text/markdown", []byte(dependencyReport))
				inputs["project_report"] = uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "fixture", "project", "text/markdown", []byte(projectReport))
			}
			var manifestRun string
			if c.workflow == "openapi-from-analysis@5" {
				selection := map[string]artifactRef{
					"source": source, "dependency_report": inputs["dependency_report"], "project_report": inputs["project_report"],
				}
				body, err := json.Marshal(map[string]any{"workflow": "artifact-manifest@1", "artifacts": selection})
				if err != nil {
					t.Fatal(err)
				}
				manifestRun = postProjectRun(t, h.client, h.baseURL, project.ProjectID, "make-manifest", body, false)
				waitForFindingsRun(t, h, manifestRun, "succeeded")
				manifest, _ := download(t, h.client, h.baseURL+"/v1/runs/"+manifestRun+"/outputs/manifest")
				inputs["analysis_manifest"] = uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "fixture", "manifest", "application/json", manifest)

				// Substitute one report before reusing the original matching selection.
				selection["analysis_manifest"] = inputs["analysis_manifest"]
				selection["project_report"] = uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "fixture", "changed", "text/markdown", []byte("Changed project"))
				mismatch := postProjectRun(t, h.client, h.baseURL, project.ProjectID, "reject-change", projectRunRequest(c.workflow, selection), false)
				waitForFindingsRun(t, h, mismatch, "failed")
				if h.gateway.CompletedStages() != 0 || len(h.gateway.Failures()) != 0 {
					t.Fatal("mismatched analysis reached authoring")
				}
			}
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
			body := map[string]any{"workflow": c.workflow, "artifacts": inputs}
			if preparation {
				body["parameters"] = map[string]string{"checking_workflow": "trace", "selection": "operations", "max_items": "1"}
			}
			encoded, err := json.Marshal(body)
			if err != nil {
				t.Fatal(err)
			}
			rid := postProjectRun(t, h.client, h.baseURL, project.ProjectID, "analysis-documents", encoded, false)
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
			status := waitForFindingsRun(t, h, rid, "succeeded")
			if preparation || strings.HasSuffix(c.workflow, "-from-analysis@5") {
				if len(status.OutputPublications) != len(status.Outputs)-1 {
					t.Fatalf("expected one private result, got %+v", status.OutputPublications)
				}
				for _, publication := range status.OutputPublications {
					if publication.Status != "published" || publication.Output == "work" || publication.Output == "analysis_provenance" {
						t.Fatalf("unexpected publication: %+v", publication)
					}
				}
			} else if len(status.OutputPublications) != 0 {
				t.Fatal("historical version published Project output")
			}
			if h.gateway.CompletedStages() != len(stages) || len(h.gateway.Failures()) != 0 {
				t.Fatal("modeling document handoff failed", h.gateway.Failures())
			}
			model, _ := download(t, h.client, h.baseURL+"/v1/runs/"+rid+"/outputs/"+c.domain)
			if !strings.Contains(string(model), "Widget") {
				t.Fatal("Ordinary domain output missing")
			}
			if strings.HasSuffix(c.workflow, "-from-analysis@5") {
				raw, _ := download(t, h.client, h.baseURL+"/v1/runs/"+rid+"/outputs/analysis_provenance")
				var provenance struct{ Status, ManifestRunID string }
				want := "unverified"
				if manifestRun != "" {
					want = "matched"
				}
				if json.Unmarshal(raw, &provenance) != nil || provenance.Status != want || provenance.ManifestRunID != manifestRun {
					t.Fatal("unexpected analysis provenance", provenance)
				}
			}
			if preparation {
				raw, _ := download(t, h.client, h.baseURL+"/v1/runs/"+rid+"/outputs/work")
				var work auditcontract.PreparedWork
				if err := json.Unmarshal(raw, &work); err != nil {
					t.Fatal(err)
				}
				if work.Schema != auditcontract.PreparedWorkSchema || len(work.Work) != 1 || work.Work[0].Workflow != "trace" || len(work.Work[0].Inputs) != 2 {
					t.Fatal("Deterministic bounded preparation changed", string(raw))
				}
				for _, name := range []string{"openapi", "operation"} {
					member := work.Work[0].Inputs[name]
					if member.ScopeKind != "run" || member.ScopeID != rid || member.Ref.Revision == nil {
						t.Fatal("Prepared input lost exact Run provenance")
					}
				}
				if work.Work[0].Inputs["openapi"].Digest != contentdigest.Bytes(model) {
					t.Fatal("Prepared work selected different OpenAPI bytes")
				}
			}
		})
	}
}
