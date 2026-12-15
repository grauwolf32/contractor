//go:build e2e

package e2e

import (
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"testing"

	"github.com/grauwolf32/contractor/internal/configload"
)

func installObservationWorkflow(t *testing.T, root, file string) {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(repoRoot(t), "tests/e2e/testdata/research-cycle", file))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "workflows", file), raw, 0600); err != nil {
		t.Fatal(err)
	}
}

func TestObservedPoolWorkerFixtures(t *testing.T) {
	root := stageE2EConfiguration(t, filepath.Join(repoRoot(t), "configs"), filepath.Join(t.TempDir(), "configs"), "http://127.0.0.1:1/v1")
	installResearchFixture(t, root)
	installObservationWorkflow(t, root, "repeat-workflow.yaml")
	catalog, _, err := configload.LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed"))
	if err != nil {
		t.Fatal(err)
	}
	for _, ref := range []string{"research-two-turn@1", "research-cycle@1"} {
		workflow, err := catalog.Workflow(ref)
		if err != nil {
			t.Fatal(err)
		}
		counts := map[string]int{}
		for _, stage := range workflow.Stages {
			if stage.Operation != nil {
				counts[stage.Operation.Ref]++
			}
		}
		if counts["select-check@1"] == 0 || counts["select-check@1"] != counts["record-observation@1"] {
			t.Fatalf("%s has unpaired operations %v", ref, counts)
		}
	}
}

// Isolate the operation handoff from the meter and model. The same choice
// and two possible measurements are covered by the sandboxed two-turn test.
func TestObservedPoolAcrossProductionProcesses(t *testing.T) {
	h := startPlacementStackWithConfiguration(t, func(root string) {
		installObservationWorkflow(t, root, "observed-workflow.yaml")
	})
	var project projectResourceResponse
	h.decode(t, h.operations.request(http.MethodPost, "/v1/projects", map[string]any{"kind": "project", "name": "Observed pool", "description": "Two frozen answers"}, http.StatusCreated, map[string]string{"Idempotency-Key": "observed-pool"}), &project)
	upload := func(key, value string) artifactRef {
		return uploadProjectScopeArtifact(t, h.operations.client, h.operations.baseURL, project.ProjectID, "pool", key, "application/json", []byte(value))
	}
	proposals := upload("proposals", researchForecast)
	for _, tc := range []struct {
		id       string
		observed int
		next     string
	}{
		{"ALN", 1, "ETL"}, {"ALN", 2, "ILL"}, {"ETL", 1, ""},
	} {
		key := fmt.Sprintf("reading-%s-%d", tc.id, tc.observed)
		t.Run(key, func(t *testing.T) {
			reading := upload(key, fmt.Sprintf(`{"schema":"contractor.research.measurement.v1","id":%q,"observed":%d}`, tc.id, tc.observed))
			body, err := json.Marshal(map[string]any{"workflow": "observed-pool@1", "parameters": map[string]string{}, "artifacts": map[string]artifactRef{"proposals": proposals, "measurement": reading}})
			if err != nil {
				t.Fatal(err)
			}
			id := postProjectRun(t, h.operations.client, h.operations.baseURL, project.ProjectID, key, body, false)
			base := "/v1/runs/" + id + "/artifacts/"
			if tc.next == "" {
				h.terminal(t, id, "failed")
				h.operations.request(http.MethodGet, base+"record/proposals", nil, http.StatusNotFound, nil)
				return
			}
			h.terminal(t, id, "succeeded")
			var decision struct{ Kind, Choice string }
			data := h.operations.request(http.MethodGet, base+"outputs/next", nil, http.StatusOK, nil)
			if json.Unmarshal(data, &decision) != nil || decision.Kind != "observe" || decision.Choice != tc.next {
				t.Fatalf("incorrect next choice %s", data)
			}
		})
	}
}
