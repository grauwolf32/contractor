//go:build e2e

package e2e

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/auditdomain"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/findingintake"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
)

const skillSupportingDocument = "Selected policy context asserts intent, not an observed security property."

func testSkillDocuments(t *testing.T) {
	h := startConfiguredFindingsHarness(t, []domainGatewayStage{
		ordinaryFindingsProducerStage("skill-document-source"),
		skillDocumentReaderStage(false, "set"),
		skillDocumentReaderStage(true, "single"),
		skillDocumentReaderStage(true, "absent"),
	}, nil)
	project := createProjectResource(t, h.client, h.baseURL)
	payload := auditProgramZip(t, map[string][]byte{"app.py": []byte(findingsSource)})
	source := uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "fixture", "source", "application/zip", payload)
	producer := runOrdinaryFindingProducer(t, h, project.ProjectID, source, payload, artifactRef{}, nil)
	receipts := findingsReceipts(t, h, producer)
	if len(receipts) != 1 {
		t.Fatal("Source-backed fixture did not publish one receipt")
	}
	publication := publishFindingsCollection(t, h, "skill-document-collection", []findingintake.CollectionSelection{{Kind: "run", ID: producer, ReceiptIDs: []string{receipts[0].ReceiptID}, Findings: []findingintake.CollectionFindingSelection{}}}, false)
	raw, _ := download(t, h.client, h.baseURL+"/v1/artifacts/"+publication.Artifact.Ref.Namespace+"/"+publication.Artifact.Ref.Name+"?revision="+url.QueryEscape(*publication.Artifact.Ref.Revision))
	collection := uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "fixture", "collection", resolved.FindingCollectionMediaType, raw)
	current := func() string {
		var page map[string]any
		auditProgramGET(t, h.client, h.baseURL+"/v1/projects/"+project.ProjectID+"/findings?limit=100", &page)
		items := page["items"].([]any)
		if len(items) != 1 {
			t.Fatal("Expected one canonical Project finding", page)
		}
		item := items[0].(map[string]any)
		if item["findingId"] == nil || item["revision"] == nil {
			t.Fatal("Current Finding identity or revision is missing")
		}
		return fmt.Sprint(item["findingId"], "/", item["revision"])
	}
	before := current()
	for index, c := range []struct{ workflow, mode string }{{"findings-review@3", "set"}, {"project-findings-review@5", "single"}, {"project-findings-review@5", "absent"}} {
		if !t.Run(c.workflow+"-"+c.mode, func(t *testing.T) {
			inputs := map[string]artifactRef{}
			if c.workflow == "findings-review@3" {
				inputs["findings"] = collection
			}
			var selected artifactRef
			name := fmt.Sprintf("policy-%d", index)
			if c.mode != "absent" {
				selected = uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "fixture", name, "text/plain", []byte(skillSupportingDocument))
				if c.mode == "single" {
					inputs["material"] = selected
				} else {
					data, err := json.Marshal(contracts.MaterialSet{Schema: contracts.MaterialSetSchema, Materials: []contracts.MaterialDescriptor{{ScopeKind: "project", ScopeID: project.ProjectID, Ref: contracts.ArtifactRef{Namespace: selected.Namespace, Name: selected.Name, Revision: selected.Revision}, Digest: contentdigest.Bytes([]byte(skillSupportingDocument)), MediaType: "text/plain", SizeBytes: int64(len(skillSupportingDocument))}}})
					if err != nil {
						t.Fatal(err)
					}
					inputs["materials"] = uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "fixture", fmt.Sprintf("selection-%d", index), "application/json", data)
				}
				h.gateway.blockNextRequest()
			}
			body, err := json.Marshal(map[string]any{"workflow": c.workflow, "artifacts": inputs})
			if err != nil {
				t.Fatal(err)
			}
			rid := postProjectRun(t, h.client, h.baseURL, project.ProjectID, fmt.Sprintf("skill-document-%d", index), body, false)
			if c.mode != "absent" {
				select {
				case <-h.gateway.blockedRequest():
				case <-h.ctx.Done():
					t.Fatal("No first model request", h.ctx.Err())
				}
				request, err := http.NewRequestWithContext(h.ctx, http.MethodPut, h.baseURL+"/v1/projects/"+project.ProjectID+"/artifacts/fixture/"+name, strings.NewReader("A newer unselected document must not replace the exact old input."))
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
			report, _ := download(t, h.client, h.baseURL+"/v1/runs/"+rid+"/outputs/report")
			if !strings.Contains(string(report), receipts[0].ReceiptID) || !strings.Contains(string(report), receipts[0].Document.Description) || !strings.Contains(string(report), findingsEvidence) || c.mode != "absent" && !strings.Contains(string(report), skillSupportingDocument) {
				t.Fatal("Report lost exact proposal/evidence or supporting document")
			}
			if c.workflow == "project-findings-review@5" {
				selection, _ := download(t, h.client, h.baseURL+"/v1/runs/"+rid+"/outputs/selection")
				snapshot, _, err := auditdomain.DecodeFindingCollectionPackage(selection)
				if err != nil || len(snapshot.Entries) != 1 || snapshot.Entries[0].ReceiptID != receipts[0].ReceiptID || snapshot.Entries[0].Finding == nil {
					t.Fatal("Project selection lost exact retained finding", err)
				}
			}
			if len(findingsReceipts(t, h, rid)) != 0 || current() != before {
				t.Fatal("Reader created a proposal or changed a Finding revision")
			}
		}) {
			return
		}
	}
	if h.gateway.CompletedStages() != 4 || len(h.gateway.Failures()) != 0 {
		t.Fatal("Skill-enabled document reader proof failed", h.gateway.Failures())
	}
}

func skillDocumentReaderStage(project bool, mode string) domainGatewayStage {
	tools := []string{"list_findings", "read_artifact", "write_text_artifact"}
	pageTool := "list_findings"
	if project {
		tools = []string{"list_project_findings", "read_project_finding", "select_project_findings", "read_finding_selection", "read_artifact", "write_text_artifact"}
		pageTool = "read_finding_selection"
	}
	// These unchanged templates select Skills; Runtime exposes their native loaders.
	tools = append(withMemoryTools(tools), "list_skills", "load_skill", "load_skill_resource")
	stage := domainGatewayStage{name: "skill-document-reader/" + mode, tools: tools}
	reads := 0
	if mode == "single" {
		stage.steps = append(stage.steps, toolGatewayStep("read_artifact", stageReadArguments("material", nil)))
		reads = 1
	} else if mode == "set" {
		stage.steps = append(stage.steps, toolGatewayStep("read_artifact", stageReadArguments("materials", nil)), toolGatewayStep("read_artifact", func(request map[string]any) (map[string]any, error) {
			responses := findingsToolResponses(request, "read_artifact")
			if len(responses) != 1 {
				return nil, fmt.Errorf("missing exact set descriptor")
			}
			data, err := artifactTextBytes(responses[0]["text"])
			if err != nil {
				return nil, err
			}
			set, err := contracts.DecodeMaterialSet(data)
			if err != nil || len(set.Materials) != 1 || set.Materials[0].ScopeKind != "run" || set.Materials[0].Digest != contentdigest.Bytes([]byte(skillSupportingDocument)) {
				return nil, fmt.Errorf("wrong local exact member: %v", err)
			}
			return map[string]any{"namespace": set.Materials[0].Ref.Namespace, "name": set.Materials[0].Ref.Name}, nil
		}))
		reads = 2
	}
	if project {
		firstFinding := func(request map[string]any) (map[string]any, error) {
			pages := findingsToolResponses(request, "list_project_findings")
			if len(pages) != 1 || pages[0]["nextCursor"] != nil || len(pages[0]["items"].([]any)) != 1 {
				return nil, fmt.Errorf("incomplete current Project discovery")
			}
			return pages[0]["items"].([]any)[0].(map[string]any), nil
		}
		stage.steps = append(stage.steps, toolGatewayStep("list_project_findings", fixedArguments(map[string]any{"limit": 100})), toolGatewayStep("read_project_finding", func(request map[string]any) (map[string]any, error) {
			item, err := firstFinding(request)
			return map[string]any{"finding_id": item["findingId"]}, err
		}), toolGatewayStep("select_project_findings", func(request map[string]any) (map[string]any, error) {
			item, err := firstFinding(request)
			return map[string]any{"selection_key": "selected-findings", "findings": []any{map[string]any{"findingId": item["findingId"]}}}, err
		}), toolGatewayStep("read_finding_selection", func(request map[string]any) (map[string]any, error) {
			selected := findingsToolResponses(request, "select_project_findings")
			if len(selected) != 1 {
				return nil, fmt.Errorf("missing exact Project selection")
			}
			return map[string]any{"collection_ref": materialSelector(selected[0]["artifact"].(map[string]any)["ref"])}, nil
		}))
	} else {
		stage.steps = append(stage.steps, toolGatewayStep("list_findings", fixedArguments(map[string]any{"limit": 100})))
	}
	for _, evidence := range []bool{false, true} {
		stage.steps = append(stage.steps, toolGatewayStep("read_artifact", func(request map[string]any) (map[string]any, error) {
			pages := findingsToolResponses(request, pageTool)
			items := findingsPageItems(pages)
			if len(pages) != 1 || pages[0]["next_cursor"] != nil || len(items) != 1 {
				return nil, fmt.Errorf("incomplete exact receipt inventory")
			}
			item := items[0].(map[string]any)
			if !evidence {
				return materialSelector(item["proposal"].(map[string]any)["ref"]), nil
			}
			for _, raw := range item["evidence"].([]any) {
				value := raw.(map[string]any)
				if value["media_type"] == "text/plain" {
					return materialSelector(value["ref"]), nil
				}
			}
			return nil, fmt.Errorf("missing retained text evidence")
		}))
	}
	stage.steps = append(stage.steps, toolGatewayStep("write_text_artifact", func(request map[string]any) (map[string]any, error) {
		responses := findingsToolResponses(request, "read_artifact")
		if len(responses) != reads+2 {
			return nil, fmt.Errorf("full selected documents were not read")
		}
		report := "# Evidence-grounded fixture review\nNo model-quality conclusion is inferred.\n"
		if mode == "absent" {
			for _, slot := range []string{"material", "materials"} {
				if _, ok := stageArtifact(request, slot); ok {
					return nil, fmt.Errorf("unexpected optional document")
				}
			}
		} else {
			data, err := artifactTextBytes(responses[reads-1]["text"])
			if err != nil || string(data) != skillSupportingDocument {
				return nil, fmt.Errorf("selected old supporting document changed: %v", err)
			}
			report += string(data) + "\n"
		}
		proposal, err := artifactTextBytes(responses[reads]["text"])
		if err != nil {
			return nil, err
		}
		if _, err := auditdomain.DecodeFindingProposal(proposal); err != nil {
			return nil, err
		}
		proof, err := artifactTextBytes(responses[reads+1]["text"])
		if err != nil || string(proof) != findingsEvidence {
			return nil, fmt.Errorf("retained evidence changed: %v", err)
		}
		item := findingsPageItems(findingsToolResponses(request, pageTool))[0]
		inventory, _ := json.Marshal(item)
		report += string(inventory) + "\n" + string(proposal) + "\n" + string(proof)
		return map[string]any{"name": "report", "media_type": "text/markdown", "text": report}, nil
	}), finalGatewayStep("Retained review published", map[string]domainArtifactBinding{"report": {namespace: "findings-review", name: "report"}}))
	return stage
}
