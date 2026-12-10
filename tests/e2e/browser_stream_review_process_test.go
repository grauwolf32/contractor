//go:build e2e

package e2e

import (
	"encoding/json"
	"fmt"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/findingintake"
)

func testBrowserStreamReview(t *testing.T) {
	// Each group uses its own ordinary harness deadline. Neither the fixture
	// manifest nor private expectations are ever uploaded as Runtime inputs.
	for _, group := range []struct {
		name        string
		first, last int
	}{{"browser", 1, 3}, {"websocket", 4, 6}, {"sse", 7, 9}} {
		t.Run(group.name, func(t *testing.T) {
			stages := []domainGatewayStage{ordinaryFindingsProducerStage("browser-stream-source")}
			inputs := make([][]byte, group.last-group.first+1)
			for i := range inputs {
				var err error
				inputs[i], err = os.ReadFile(filepath.Join(repoRoot(t), "tests/eval/browser_stream_review/testdata/public", fmt.Sprintf("case-%02d.json", group.first+i)))
				if err != nil {
					t.Fatal(err)
				}
				stages = append(stages, browserStreamReviewStage(group.first+i, inputs[i]))
			}
			h := startConfiguredFindingsHarness(t, stages, nil)
			project := createProjectResource(t, h.client, h.baseURL)
			payload := auditProgramZip(t, map[string][]byte{"app.py": []byte(findingsSource)})
			source := uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "fixture", "source", "application/zip", payload)
			producer := runOrdinaryFindingProducer(t, h, project.ProjectID, source, payload, artifactRef{}, nil)
			receipts := findingsReceipts(t, h, producer)
			if len(receipts) != 1 {
				t.Fatal("fixture did not publish its one ordinary proposal")
			}
			publication := publishFindingsCollection(t, h, "browser-stream-collection", []findingintake.CollectionSelection{{Kind: "run", ID: producer, ReceiptIDs: []string{receipts[0].ReceiptID}, Findings: []findingintake.CollectionFindingSelection{}}}, false)
			raw, _ := download(t, h.client, h.baseURL+"/v1/artifacts/"+publication.Artifact.Ref.Namespace+"/"+publication.Artifact.Ref.Name+"?revision="+url.QueryEscape(*publication.Artifact.Ref.Revision))
			collection := uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "fixture", "collection", resolved.FindingCollectionMediaType, raw)
			current := func() string {
				var page map[string]any
				auditProgramGET(t, h.client, h.baseURL+"/v1/projects/"+project.ProjectID+"/findings?limit=100", &page)
				items := page["items"].([]any)
				if len(items) != 1 {
					t.Fatal("expected the original canonical Project Finding")
				}
				item := items[0].(map[string]any)
				if item["findingId"] == nil || item["revision"] == nil {
					t.Fatal("current Finding identity or revision is missing")
				}
				return fmt.Sprint(item["findingId"], "/", item["revision"])
			}
			before := current()
			for i, input := range inputs {
				material := uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "fixture", fmt.Sprintf("browser-observations-%d", i), "application/json", input)
				body := mustBasicJSON(t, map[string]any{"workflow": "findings-review@6", "artifacts": map[string]artifactRef{"findings": collection, "material": material}})
				rid := postProjectRun(t, h.client, h.baseURL, project.ProjectID, fmt.Sprintf("browser-stream-review-%d", i), body, false)
				waitForFindingsRun(t, h, rid, "succeeded")
				report, _ := download(t, h.client, h.baseURL+"/v1/runs/"+rid+"/outputs/report")
				if !strings.Contains(string(report), receipts[0].ReceiptID) || !strings.Contains(string(report), string(input)) || strings.Contains(string(report), "PRIVATE-BROWSER-STREAM-REVIEW-RUBRIC") {
					t.Fatal("report lost exact collection/material or disclosed private rubric")
				}
				if len(findingsReceipts(t, h, rid)) != 0 || current() != before {
					t.Fatal("passive review created a Finding proposal or changed its revision")
				}
			}
			if h.gateway.CompletedStages() != len(stages) || len(h.gateway.Failures()) != 0 {
				t.Fatal("native Skill disclosure/report process failed", h.gateway.Failures())
			}
		})
	}
}

func browserStreamReviewStage(number int, input []byte) domainGatewayStage {
	stage := skillDocumentReaderStage(false, "single")
	stage.name = fmt.Sprintf("browser-stream-review/%02d", number)
	skill, core, resource, heading := "browser-evidence-review", "# Review browser observations", "browser-context.md", "# Browser context and identity evidence"
	switch {
	case number == 2:
		resource, heading = "effects-and-captures.md", "# Client and server effect evidence"
	case number >= 4:
		skill, core = "websocket-sse-review", "# Review WebSocket and SSE observations"
		resource, heading = "websocket-messages.md", "# WebSocket connection and message evidence"
		if number >= 7 {
			resource, heading = "sse-delivery.md", "# SSE delivery and reconnect evidence"
		}
	}
	steps := []domainGatewayStep{
		toolGatewayStep("load_skill", fixedArguments(map[string]any{"skill_name": skill})),
		{tool: "load_skill_resource", validate: requireToolOutput(core), arguments: fixedArguments(map[string]any{"skill_name": skill, "file_path": "references/" + resource})},
	}
	stage.steps[0].validate = requireToolOutput(heading)
	stage.steps = append(steps, stage.steps...)
	stage.steps[len(stage.steps)-2] = toolGatewayStep("write_text_artifact", func(request map[string]any) (map[string]any, error) {
		reads := findingsToolResponses(request, "read_artifact")
		if len(reads) != 3 {
			return nil, fmt.Errorf("exact material/proposal/evidence reads missing")
		}
		actual, err := artifactTextBytes(reads[0]["text"])
		if err != nil || string(actual) != string(input) {
			return nil, fmt.Errorf("selected synthetic material changed: %v", err)
		}
		items := findingsPageItems(findingsToolResponses(request, "list_findings"))
		if len(items) != 1 {
			return nil, fmt.Errorf("receipt inventory missing")
		}
		inventory, err := json.Marshal(items[0])
		if err != nil {
			return nil, err
		}
		report := "# Passive browser and stream fixture review\nThe original selected proposal remains unchanged. These synthetic records prove native disclosure and report plumbing, not live verification or model reasoning.\n" + string(inventory) + "\n" + string(actual)
		for _, read := range reads[1:] {
			full, err := artifactTextBytes(read["text"])
			if err != nil {
				return nil, err
			}
			report += "\n" + string(full)
		}
		return map[string]any{"name": "report", "media_type": "text/markdown", "text": report}, nil
	})
	return stage
}
