//go:build e2e

package e2e

import (
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
)

// Common Artifact mechanics are independent of Planner selection. The catalog
// regression covers both exact Planner variants; this proof uses all four real
// modeling templates and their ordinary dedicated mutations/validators.
func testWorkspaceDocuments(t *testing.T) {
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
