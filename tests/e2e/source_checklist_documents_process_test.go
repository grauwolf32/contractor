//go:build e2e

package e2e

import (
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/auditstandards"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/auditcontract"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
	"go.yaml.in/yaml/v4"
)

// Called by the existing material-set release root so its process inventory stays stable.
func testSourceChecklistDocuments(t *testing.T) {
	testSourceDocuments(t, "source-checklist", "5", "", true, false)
}

func testSourceStandardDocuments(t *testing.T) {
	for _, family := range []struct {
		name, file string
		textWriter bool
	}{
		{"owasp-wstg-4-2-fast-source-review", "owasp_wstg_4_2_fast_source_review_v5.yaml", true},
		{"owasp-top10-2025-source-risk", "owasp_top10_2025_source_risk_v5.yaml", false},
		{"owasp-asvs-5-0-l1-source-pilot", "owasp_asvs_5_0_l1_source_pilot_v5.yaml", false},
	} {
		t.Run(family.name, func(t *testing.T) { testSourceDocuments(t, family.name, "5", family.file, family.textWriter, false) })
	}
}

func testSourceEvidenceMethod(t *testing.T) {
	testSourceDocuments(t, "source-checklist", "7", "", true, true)
}

// A standard fixture selects one ordinary entry; catalog tests separately prove
// every shipped profile retains its complete fixed denominator and mappings.
func testSourceDocuments(t *testing.T, profileName, version, standardFile string, textWriter, evidenceMethod bool) {
	for _, mode := range []string{"absent", "single", "set"} {
		t.Run(mode, func(t *testing.T) {
			const document = "Pinned policy: only staff can delegate access."
			stage := domainGatewayStage{name: "source-checklist-documents", tools: []string{"fact", "list_memories", "read_memory", "write_memory", "append_memory", "search_memory", "list_memory_tags", "ls", "glob", "read_file", "grep", "write_text_artifact", "read_artifact", "finding", "read_audit_task", "submit_result", "submit_results", "evidence", "list_skills", "load_skill", "load_skill_resource"}}
			if !textWriter {
				stage.tools = slices.DeleteFunc(stage.tools, func(tool string) bool { return tool == "write_text_artifact" })
			}
			stage.steps = []domainGatewayStep{toolGatewayStep("read_audit_task", fixedArguments(map[string]any{})), toolGatewayStep("read_file", fixedArguments(map[string]any{"path": "app.py", "start_line": 1, "max_lines": 100}))}
			if evidenceMethod {
				read := stage.steps[1]
				read.validate = requireToolOutput("SOURCE-EVIDENCE-PSEUDO-SKILL")
				stage.steps = []domainGatewayStep{stage.steps[0], toolGatewayStep("load_skill", fixedArguments(map[string]any{"skill_name": "source-review-evidence"})), read}
			}
			if mode == "single" {
				stage.steps = append(stage.steps, toolGatewayStep("read_artifact", stageReadArguments("material", nil)))
			}
			if mode == "set" {
				stage.steps = append(stage.steps, toolGatewayStep("read_artifact", stageReadArguments("materials", nil)), toolGatewayStep("read_artifact", func(request map[string]any) (map[string]any, error) {
					reads := findingsToolResponses(request, "read_artifact")
					raw, err := artifactTextBytes(reads[0]["text"])
					if err != nil {
						return nil, err
					}
					set, err := contracts.DecodeMaterialSet(raw)
					if err != nil {
						return nil, err
					}
					if len(set.Materials) != 1 || set.Materials[0].Digest != contentdigest.Bytes([]byte(document)) || set.Materials[0].ScopeKind != "run" {
						return nil, fmt.Errorf("exact member was not prepared")
					}
					selected := set.Materials[0].Ref
					return map[string]any{"namespace": selected.Namespace, "name": selected.Name}, nil
				}))
			}
			stage.steps = append(stage.steps, toolGatewayStep("evidence", func(request map[string]any) (map[string]any, error) {
				keys, err := assignedAuditKeys(request)
				if err != nil {
					return nil, err
				}
				if len(keys) != 1 {
					return nil, fmt.Errorf("unexpected fixed denominator")
				}
				sources := []any{map[string]any{"kind": "code", "file": "app.py", "start_line": 1, "end_line": 2, "workspace": true}}
				if mode != "absent" {
					reads := findingsToolResponses(request, "read_artifact")
					raw, err := artifactTextBytes(reads[len(reads)-1]["text"])
					if err != nil {
						return nil, err
					}
					if string(raw) != document {
						return nil, fmt.Errorf("reader followed a newer document revision")
					}
					namespace, name := "inputs", "material"
					if mode == "set" {
						raw, err = artifactTextBytes(reads[0]["text"])
						if err != nil {
							return nil, err
						}
						set, err := contracts.DecodeMaterialSet(raw)
						if err != nil {
							return nil, err
						}
						namespace, name = set.Materials[0].Ref.Namespace, set.Materials[0].Ref.Name
					}
					sources = append(sources, map[string]any{"kind": "artifact", "namespace": namespace, "name": name})
				}
				return map[string]any{"item_key": keys[0], "sources": sources, "interpretation": "Inspected the selected source and available exact policy only.", "tested_conditions": []string{"Static fixture; no live request"}, "limitations": []string{"No deployment evidence"}}, nil
			}), toolGatewayStep("submit_result", auditResultArguments(map[string]any{"verdict": "inconclusive", "rationale": "The selected sources were inspected; this process fixture makes no semantic security judgment.", "limitations": []string{"Scripted model"}})), finalGatewayStep("Recorded exact sources", nil))
			h := startConfiguredFindingsHarness(t, []domainGatewayStage{stage}, func(root string) {
				if evidenceMethod {
					// Exercise native disclosure without testing shipped Skill content.
					pseudo := "---\nname: source-review-evidence\ndescription: Test-only disclosure fixture\n---\n# SOURCE-EVIDENCE-PSEUDO-SKILL\nNo domain method or authority is supplied by this fixture.\n"
					if err := os.WriteFile(filepath.Join(root, "skills/source-review-evidence/SKILL.md"), []byte(pseudo), 0600); err != nil {
						t.Fatal(err)
					}
				}
				if standardFile == "" {
					return
				}
				path := filepath.Join(root, "audit-profiles", standardFile)
				raw, err := os.ReadFile(path)
				if err != nil {
					t.Fatal(err)
				}
				var doc map[string]any
				if err = yaml.Unmarshal(raw, &doc); err != nil {
					t.Fatal(err)
				}
				seed := doc["spec"].(map[string]any)["seed_source"].(map[string]any)
				standard := seed["standard"].(map[string]any)
				_, pkg, err := auditstandards.PackageDirectory(filepath.Join(root, "audit-standards", standard["scheme"].(string)+"-"+standard["version"].(string)))
				if err != nil {
					t.Fatal(err)
				}
				if ids, ok := seed["entry_ids"].([]any); ok && len(ids) > 0 {
					seed["entry_ids"] = ids[:1]
				} else {
					seed["entry_ids"] = []string{pkg.Document.Entries[0].ID}
				}
				raw, err = yaml.Marshal(doc)
				if err != nil {
					t.Fatal(err)
				}
				if err = os.WriteFile(path, raw, 0600); err != nil {
					t.Fatal(err)
				}
			})
			project := createProjectResource(t, h.client, h.baseURL)
			source := uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "fixture", "source", "application/zip", auditProgramZip(t, map[string][]byte{"app.py": []byte("def delegate(actor):\n    return actor\n")}))
			checklist := uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "fixture", "checklist", "application/json", mustBasicJSON(t, map[string]any{"schema": "contractor.audit.assertions.v1", "items": []any{map[string]any{"key": "delegation", "version": "1", "statement": "Delegation enforces the declared authorization policy", "scope": map[string]string{"mode": "static"}, "grounds": "Verify selected implementation and any available policy", "applicability": "supplied source", "allowed_methods": []string{"static"}, "required_evidence": []string{"Exact source; available policy"}}}}))
			inputs := map[string]artifactRef{"source": source}
			if standardFile == "" {
				inputs["checklist"] = checklist
			}
			var selected contracts.MaterialDescriptor
			if mode != "absent" {
				ref := uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "fixture", "policy", "text/plain", []byte(document))
				selected = contracts.MaterialDescriptor{ScopeKind: "project", ScopeID: project.ProjectID, Ref: contracts.ArtifactRef{Namespace: ref.Namespace, Name: ref.Name, Revision: ref.Revision}, Digest: contentdigest.Bytes([]byte(document)), MediaType: "text/plain", SizeBytes: int64(len(document))}
				if mode == "single" {
					inputs["material"] = ref
				} else {
					raw, _ := json.Marshal(contracts.MaterialSet{Schema: contracts.MaterialSetSchema, Materials: []contracts.MaterialDescriptor{selected}})
					inputs["materials"] = uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "fixture", "selection", "application/json", raw)
				}
			}
			draft, _ := basicAuditRequest(t, h, http.MethodPost, "/v1/projects/"+project.ProjectID+"/audits", map[string]any{"profile": map[string]string{"name": profileName, "version": version}, "inputs": inputs}, "checklist-draft", 0, http.StatusCreated)
			if mode != "absent" {
				request, err := http.NewRequest(http.MethodPut, h.baseURL+"/v1/projects/"+project.ProjectID+"/artifacts/fixture/policy", strings.NewReader("Changed current policy must not replace the exact selection."))
				if err != nil {
					t.Fatal(err)
				}
				request.Header.Set("Authorization", "Bearer "+publicToken)
				request.Header.Set("Content-Type", "text/plain")
				request.Header.Set("If-Match", fmt.Sprintf("%q", *selected.Ref.Revision))
				response := do(t, h.client, request, http.StatusOK)
				response.Body.Close()
			}
			id := draft["auditId"].(string)
			basicAuditRequest(t, h, http.MethodPost, "/v1/audits/"+id+"/start", nil, "checklist-start", uint64(draft["revision"].(float64)), http.StatusOK)
			tasks := waitBasicTask(t, h, id, 1, "settled")
			if tasks[0].Result == nil || tasks[0].GapCode != nil || len(h.gateway.Failures()) != 0 || h.gateway.CompletedStages() != 1 {
				t.Fatalf("document check failed: %+v %v", tasks, h.gateway.Failures())
			}
			raw := basicTaskArtifact(t, h, id, tasks[0], "result")
			var result auditcontract.ResultDocument
			if err := json.Unmarshal(raw, &result); err != nil || len(result.Items) != 1 || result.Items[0].Origin.TaskID != tasks[0].Document.TaskID {
				t.Fatal("Runtime did not assemble the assigned result", err)
			}
			item := result.Items[0]
			if len(item.Evidence) == 0 || len(item.TestedConditions) == 0 {
				t.Fatal("Check-specific sources and tested conditions were not retained")
			}
			retainedDocument := false
			for _, source := range item.Evidence {
				if source.Digest == contentdigest.Bytes([]byte(document)) {
					if source.ScopeKind != "audit" || source.ScopeID != id || source.MediaType != "text/plain" || source.SizeBytes != int64(len(document)) || source.Ref.Revision == nil {
						t.Fatal("Document evidence lost its exact Audit-owned descriptor")
					}
					retainedDocument = true
				}
			}
			if retainedDocument != (mode != "absent") {
				t.Fatal("Retained document evidence differs from the exact selected input")
			}
		})
	}
}
