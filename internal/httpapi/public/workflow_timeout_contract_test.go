package public

import (
	"encoding/json"
	"path/filepath"
	"testing"

	"github.com/getkin/kin-openapi/openapi3"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/configload"
	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
)

func TestSharedPublicWorkflowStageTimeoutContract(t *testing.T) {
	var fixture struct {
		Limits []struct {
			Name      string
			Present   bool
			Value     any
			Valid     bool
			Effective int
		}
	}
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "workflow-stage-timeouts.json"), &fixture); err != nil {
		t.Fatal(err)
	}
	document := loadPublicOpenAPI(t)
	catalog, _, err := configload.LoadUnionReadOnly(publicCatalogFixture, filepath.Join(t.TempDir(), "managed"))
	if err != nil {
		t.Fatal(err)
	}
	baseline, err := catalog.Workflow("artifact-copy@2")
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range fixture.Limits {
		t.Run(tc.Name, func(t *testing.T) {
			for _, schemaName := range []string{"WorkflowSummary", "WorkflowResource", "WorkflowStageContract"} {
				var projection any = workflowSummaryReadModel(baseline)
				if schemaName == "WorkflowResource" {
					projection = workflowResourceReadModel(baseline)
				}
				if schemaName == "WorkflowStageContract" {
					projection = workflowResourceReadModel(baseline).Stages[baseline.EntryStage]
				}
				encoded, err := json.Marshal(projection)
				if err != nil {
					t.Fatal(err)
				}
				var value map[string]any
				if err := json.Unmarshal(encoded, &value); err != nil {
					t.Fatal(err)
				}
				if tc.Present {
					value["stageTimeoutSeconds"] = tc.Value
				}
				if err := document.Components.Schemas[schemaName].Value.VisitJSON(value, openapi3.EnableJSONSchema2020()); (err == nil) != tc.Valid {
					t.Fatalf("%s valid=%v: %v", schemaName, tc.Valid, err)
				}
			}
			if !tc.Valid {
				return
			}
			selected := baseline.Clone()
			if tc.Present {
				selected.StageTimeoutSeconds = resolved.StageTimeoutSeconds(tc.Effective)
			}
			for name, stage := range selected.Stages {
				stage.StageTimeoutSeconds = selected.StageTimeoutSeconds
				selected.Stages[name] = stage
			}
			resource := workflowResourceReadModel(selected)
			if resource.StageTimeoutSeconds != selected.StageTimeoutSeconds || resource.Stages[selected.EntryStage].StageTimeoutSeconds != selected.StageTimeoutSeconds {
				t.Fatal("public projection lost selected allowance")
			}
		})
	}
}
