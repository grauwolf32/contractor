//go:build e2e

package e2e

import (
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts/auditcontract"
)

// Exercise two ordinary, independently pinned document Workflows against
// the same text. Cross-view identity equality is checked on a single frozen
// context in the Runtime and scorer tests. These processes own separate IDs.
func testClosedTableOverview(t *testing.T) {
	for _, version := range []string{"1", "2"} {
		t.Run(version, func(t *testing.T) {
			check := basicConclusionStage(false)
			check.steps = []domainGatewayStep{
				toolGatewayStep("read_audit_task", fixedArguments(map[string]any{})),
				toolGatewayStep("evidence", auditResultArguments(map[string]any{
					"sources":        []any{map[string]any{"kind": "artifact", "namespace": "inputs", "name": "material"}},
					"interpretation": "Two sections appear in the report.", "tested_conditions": []string{"First section"}, "limitations": []string{},
				})),
				toolGatewayStep("submit_result", auditResultArguments(map[string]any{
					"verdict": "inconclusive", "rationale": "The first section is complete.",
					"limitations": []string{"The sheet has no date.", `There are two rows labelled "Итого".`},
				})),
				finalGatewayStep("Read the sheet", nil),
			}
			summary := domainGatewayStage{name: "table-summary", tools: []string{"read_artifact", "read_hypothesis_results", "submit_hypothesis_proposals"}}
			summary.steps = []domainGatewayStep{
				toolGatewayStep("read_hypothesis_results", fixedArguments(map[string]any{})),
				toolGatewayStep("submit_hypothesis_proposals", func(request map[string]any) (map[string]any, error) {
					reads := findingsToolResponses(request, "read_hypothesis_results")
					if len(reads) != 1 {
						return nil, fmt.Errorf("expected a single overview")
					}
					var view struct {
						Observations []struct {
							Task      string   `json:"task_id"`
							Handle    string   `json:"material_handle"`
							InputName string   `json:"inputName"`
							Grounds   []string `json:"grounds"`
							Result    struct {
								Limitations []string `json:"limitations"`
								Truncated   []string `json:"truncated_fields"`
							} `json:"result"`
						} `json:"observations"`
					}
					data, _ := json.Marshal(reads[0])
					if json.Unmarshal(data, &view) != nil || len(view.Observations) != 1 {
						return nil, fmt.Errorf("missing sheet overview")
					}
					row := view.Observations[0]
					if row.Task == "" || row.Handle == "" || row.InputName != "material/"+row.Handle || len(row.Grounds) != 1 || len(row.Result.Limitations) == 0 || row.Result.Limitations[0] != "The sheet has no date." {
						return nil, fmt.Errorf("missing observation or evidence in version %s", version)
					}
					if version == "1" && (len(row.Result.Limitations) != 1 || strings.Join(row.Result.Truncated, ",") != "limitations") ||
						version == "2" && (len(row.Result.Limitations) != 2 || !strings.Contains(row.Result.Limitations[1], "Итого") || len(row.Result.Truncated) != 0) {
						return nil, fmt.Errorf("wrong excerpt for version %s", version)
					}
					return map[string]any{"hypotheses_json": "{}", "work_json": "[]"}, nil
				}),
				finalGatewayStep("Document review complete", map[string]domainArtifactBinding{"proposals": {namespace: "generator", name: "proposals"}}),
			}
			h := startFindingsHarnessForBrowser(t, []domainGatewayStage{check, summary}, false, func(root string) { installTableReader(t, root, version) })
			project := createProjectResource(t, h.client, h.baseURL)
			text := []byte("January\nИтого 10\nFebruary\nИтого 20")
			inputs := map[string]artifactRef{
				"source": uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "fixture", "source", "application/zip", auditProgramZip(t, map[string][]byte{"sheet.txt": text})),
				"report": uploadProjectScopeArtifact(t, h.client, h.baseURL, project.ProjectID, "fixture", "report", "text/plain", text),
			}
			draft, _ := basicAuditRequest(t, h, http.MethodPost, "/v1/projects/"+project.ProjectID+"/audits", map[string]any{"profile": map[string]string{"name": "generation-process", "version": "1"}, "inputs": inputs}, "table-draft", 0, http.StatusCreated)
			id := draft["auditId"].(string)
			basicAuditRequest(t, h, http.MethodPost, "/v1/audits/"+id+"/start", nil, "table-start", uint64(draft["revision"].(float64)), http.StatusOK)
			for {
				if failures := h.gateway.Failures(); len(failures) > 0 {
					t.Fatal(failures)
				}
				current := basicAuditGet(t, h, id)
				if current["state"] == "completed" {
					if current["submittedRunCount"] != float64(2) || h.gateway.CompletedStages() != 2 {
						t.Fatal("unexpected work count", current["submittedRunCount"], h.gateway.CompletedStages())
					}
					break
				}
				basicPoll(t, h)
			}
			waitBasicTask(t, h, id, 2, "settled")
		})
	}
}

func installTableReader(t *testing.T, root, version string) {
	t.Helper()
	installGenerationAuditProgram(t, root, true)
	read := func(path string) string {
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		return string(data)
	}
	write := func(path string, raw string) {
		if err := os.WriteFile(filepath.Join(root, path), []byte(raw), 0600); err != nil {
			t.Fatal(err)
		}
	}
	reader := read("testdata/table-summary/reader.yaml")
	if version == "1" {
		reader = strings.NewReplacer("audit-proposals@2", "audit-proposals@1", `version: "2"`, `version: "1"`).Replace(reader)
	}
	write("agent-templates/table_reader.yaml", reader)
	write("instructions/table-reader.md", "Read the selected results once and submit the review decision.")
	var workflow map[string]any
	if err := json.Unmarshal([]byte(read(filepath.Join(root, "workflows/audit_hypothesis_generation.yaml"))), &workflow); err != nil {
		t.Fatal(err)
	}
	workflow["metadata"] = map[string]string{"name": "table-summary", "version": version}
	stage := workflow["spec"].(map[string]any)["stages"].(map[string]any)["generate"].(map[string]any)
	stage["objective"] = "Review the selected table."
	stage["instructions"] = map[string]string{"ref": "instructions/table-reader.md"}
	stage["agents"].(map[string]any)["generator"].(map[string]any)["template"] = "table_reader@" + version
	write("workflows/table_summary.yaml", string(mustBasicJSON(t, workflow)))
	const path = "audit-profiles/basic_process.yaml"
	var profile struct {
		APIVersion string                `json:"apiVersion"`
		Kind       string                `json:"kind"`
		Metadata   map[string]string     `json:"metadata"`
		Spec       auditcontract.Program `json:"spec"`
	}
	if err := json.Unmarshal([]byte(read(filepath.Join(root, path))), &profile); err != nil {
		t.Fatal(err)
	}
	p := &profile.Spec
	generation := p.Workflows["generate"]
	generation.Ref = "table-summary@" + version
	p.Workflows["generate"] = generation
	p.Hypotheses = map[string]auditcontract.HypothesisSeed{"sheet": {Statement: "One total covers the entire sheet", Scope: map[string]string{"sheet": "first"}, Grounds: "Report"}}
	p.InitialWork = []auditcontract.InitialWork{{Key: "review", Workflow: "check", Objective: "Read the totals.", Hypothesis: "sheet"}}
	write(path, string(mustBasicJSON(t, profile)))
}
