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
	"time"

	"github.com/grauwolf32/contractor/internal/controlplane"
	"github.com/grauwolf32/contractor/internal/runstore"
)

func TestRuntimeAllocationSlotsAcrossProductionProcesses(t *testing.T) {
	if directory := os.Getenv("CONTRACTOR_RUNTIME_MULTISLOT_MEASUREMENT"); directory != "" {
		measureRuntimeAllocationSlots(t, directory)
		return
	}
	if os.Getenv("CONTRACTOR_TEST_DATABASE_URL") == "" {
		t.Skip("CONTRACTOR_TEST_DATABASE_URL is unset")
	}
	t.Run("handoff", testConcurrentWorkerHandoff)
	t.Run("replacement", testSlotReplacement)
}

func startSlotStack(t *testing.T, toolRuns int) *placementProcessHarness {
	t.Helper()
	h := startPlacementStackWithConfiguration(t, func(root string) {
		path := filepath.Join(root, "agent-templates", "probe.yaml")
		raw, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		body := strings.ReplaceAll(string(raw), "value: 10}", "value: 120}")
		body = strings.ReplaceAll(body, "timeoutSeconds: 20", "timeoutSeconds: 180")
		if err := os.WriteFile(path, []byte(body), 0600); err != nil {
			t.Fatal(err)
		}
	})
	savedSettings, etag := getSchedulerSettings(t, h.operations.client, h.operations.baseURL)
	h.operations.request(http.MethodPut, "/v1/operations/settings/scheduler", map[string]any{"modelLimits": savedSettings.ModelLimits, "maxConcurrentToolRuns": toolRuns}, http.StatusOK, map[string]string{"If-Match": etag})
	return h
}

func (h *placementProcessHarness) slotSnapshot(t *testing.T) ([]controlplane.RuntimeAgentObservation, []controlplane.AllocationObservation) {
	var result struct {
		RuntimeAgents []controlplane.RuntimeAgentObservation `json:"runtimeAgents"`
		Allocations   []controlplane.AllocationObservation   `json:"allocations"`
	}
	h.decode(t, h.operations.request(http.MethodGet, "/v1/operations/snapshot", nil, http.StatusOK, nil), &result)
	return result.RuntimeAgents, result.Allocations
}

func (h *placementProcessHarness) waitSlots(t *testing.T, ready func() bool) {
	t.Helper()
	for !ready() {
		select {
		case <-h.ctx.Done():
			t.Fatal("Runtime slots scenario timed out")
		case <-time.After(20 * time.Millisecond):
		}
	}
}

func testSlotReplacement(t *testing.T) {
	h := startSlotStack(t, 5)
	markers := filepath.Join(h.temporary, "scan-started")
	release := filepath.Join(h.temporary, "scan-release")
	if err := os.Mkdir(markers, 0700); err != nil {
		t.Fatal(err)
	}
	script := fmt.Sprintf(`import json,os,time
from pathlib import Path
Path(%q,str(os.getpid())).write_text("started")
while not Path(%q).exists(): time.sleep(0.02)
print(json.dumps({"template-id":"slots-fixture","info":{"severity":"info"}}))
`, markers, release)
	if err := os.WriteFile(filepath.Join(h.scannerBin, "nuclei.py"), []byte(script), 0600); err != nil {
		t.Fatal(err)
	}
	h.startRuntimeSlots("runtime-four", "local/slots", true, 4)
	runs := make([]string, 5)
	for index := range 4 {
		runs[index] = h.create(t, map[string]string{"local": "slots"}, "")
	}
	h.waitSlots(t, func() bool { rows, err := os.ReadDir(markers); return err == nil && len(rows) == 4 })
	agents, allocations := h.slotSnapshot(t)
	if len(agents) != 1 || agents[0].AllocationSlots != 4 || len(allocations) != 4 {
		t.Fatalf("four allocations did not share Runtime: %+v %+v", agents, allocations)
	}
	instance := agents[0].InstanceID
	for _, allocation := range allocations {
		if allocation.RuntimeAgentInstanceID != instance {
			t.Fatal("allocation escaped shared instance")
		}
	}
	runs[4] = h.create(t, map[string]string{"local": "slots"}, "")
	waitForUnallocatedPreparingExecution(t, h.ctx, h.store, runs[4])
	cancelWorkflowRun(t, h.operations.client, h.operations.baseURL, runs[0])
	h.terminal(t, runs[0], "cancelled")
	h.waitSlots(t, func() bool {
		_, items := h.slotSnapshot(t)
		if len(items) != 4 {
			return false
		}
		ids := make([]string, 0, 4)
		for _, item := range items {
			if item.RuntimeAgentInstanceID != instance {
				return false
			}
			ids = append(ids, item.RunID)
		}
		for _, id := range runs[1:] {
			if !slices.Contains(ids, id) {
				return false
			}
		}
		return true
	})
	if err := os.WriteFile(release, []byte("continue"), 0600); err != nil {
		t.Fatal(err)
	}
	for _, id := range runs[1:] {
		h.complete(t, id, "local/slots")
	}
	h.waitSlots(t, func() bool {
		agents, items := h.slotSnapshot(t)
		return len(items) == 0 && len(agents) == 1 && agents[0].AvailableSlots == 4
	})
	h.stopRuntime("runtime-four")
	h.startRuntimeSlots("runtime-four", "local/slots", true, 1)
	agents, _ = h.slotSnapshot(t)
	if len(agents) != 1 || agents[0].InstanceID == instance || agents[0].AllocationSlots != 1 {
		t.Fatalf("lower-capacity restart: %+v", agents)
	}
	h.complete(t, h.create(t, map[string]string{"local": "slots"}, ""), "local/slots")
}

// Keep each unique input at the barrier until every Worker has started. On
// the old per-invocation transport, lifecycle plus eight sends needed nine
// listener connections and one Run interrupted before reaching the barrier.
func testConcurrentWorkerHandoff(t *testing.T) {
	h := startSlotStack(t, 8)
	h.startRuntimeSlots("handoff-eight", "local/slots", true, 8)
	h.controlClient.CloseIdleConnections()
	agents, _ := h.slotSnapshot(t)
	if len(agents) != 1 || agents[0].AllocationSlots != 8 {
		t.Fatal("expected one eight-slot Runtime")
	}
	instance := agents[0].InstanceID
	for _, size := range []int{1, 4, 8} {
		markers := t.TempDir()
		release := filepath.Join(h.temporary, fmt.Sprintf("release-%d", size))
		script := fmt.Sprintf(`import json,sys,time,uuid
from pathlib import Path
branch = Path(sys.argv[sys.argv.index("-l")+1]).read_text().strip().rsplit("/",1)[1]
Path(%q,branch+"-"+uuid.uuid4().hex).touch()
while not Path(%q).exists(): time.sleep(0.02)
print(json.dumps({"template-id":branch,"info":{"severity":"info"}}))
`, markers, release)
		if err := os.WriteFile(filepath.Join(h.scannerBin, "nuclei.py"), []byte(script), 0600); err != nil {
			t.Fatal(err)
		}
		branch := func(i int) string { return fmt.Sprintf("batch-%d-input-%d", size, i) }
		runs := make([]string, size)
		for i := range runs {
			runs[i] = h.create(t, map[string]string{"local": "slots"}, "/"+branch(i))
		}
		h.waitSlots(t, func() bool {
			rows, err := os.ReadDir(markers)
			if err != nil {
				t.Fatal(err)
			}
			if len(rows) > size {
				t.Fatalf("batch %d has %d receipts before release", size, len(rows))
			}
			if len(rows) == size {
				return true
			}
			for _, id := range runs {
				state, err := h.store.GetRunState(h.ctx, id)
				if err != nil {
					t.Fatal(err)
				}
				if state == runstore.RunFailed || state == runstore.RunCancelled {
					t.Fatalf("batch %d lost Run %s before release with %d receipts: %s", size, id, len(rows), state)
				}
			}
			return false
		})
		_, active := h.slotSnapshot(t)
		if len(active) != size {
			t.Fatalf("batch %d has %d simultaneous allocations", size, len(active))
		}
		if err := os.WriteFile(release, nil, 0600); err != nil {
			t.Fatal(err)
		}
		for i, id := range runs {
			allocation := h.complete(t, id, "local/slots")
			if allocation.RuntimeAgentInstanceID != instance || allocation.ReleaseCompletedAt == nil {
				t.Fatalf("batch %d input %d changed instance or did not release", size, i)
			}
			body, _ := download(t, h.operations.client, h.operations.baseURL+"/v1/runs/"+id+"/outputs/report")
			var report struct {
				Observation struct {
					Results []struct {
						Branch string `json:"template-id"`
					} `json:"results"`
				} `json:"observation"`
			}
			if err := json.Unmarshal(body, &report); err != nil || len(report.Observation.Results) != 1 || report.Observation.Results[0].Branch != branch(i) {
				t.Fatalf("batch %d input %d has missing, duplicated or foreign result: %v", size, i, err)
			}
		}
		rows, err := os.ReadDir(markers)
		if err != nil || len(rows) != size {
			t.Fatalf("batch %d executed %d times: %v", size, len(rows), err)
		}
		h.waitSlots(t, func() bool {
			agents, active := h.slotSnapshot(t)
			return len(active) == 0 && len(agents) == 1 && agents[0].InstanceID == instance && agents[0].AvailableSlots == 8
		})
	}
}
