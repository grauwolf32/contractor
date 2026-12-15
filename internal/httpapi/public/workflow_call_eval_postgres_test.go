package public

import (
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/config"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/configload"
	"github.com/grauwolf32/contractor/internal/configtest"
	"github.com/grauwolf32/contractor/internal/evaldomain"
)

func TestSharedEvalWorkflowCallKeepsPreparedChoices(t *testing.T) {
	manager, _, err := configload.NewManager(config.ManagerOptions{OperatorRoot: publicCatalogFixture, ManagedRoot: filepath.Join(t.TempDir(), "managed"), PublicationKeys: &configtest.PublicationKeys{}})
	if err != nil {
		t.Fatal(err)
	}
	h := newEvalAPIWithCatalog(t, manager)
	publish := func(file string, newer bool) {
		t.Helper()
		src, err := os.ReadFile(filepath.Join("../../config/testdata/workflow-call", file+".yaml"))
		if err != nil {
			t.Fatal(err)
		}
		manifest := string(src)
		if newer {
			manifest = strings.Replace(manifest, `version: "1"`, `version: "2"`, 1)
			manifest = strings.ReplaceAll(manifest, "namespace: read", "namespace: changed")
			file += "-new"
		}
		h.request(t, "POST", "/v1/workflows", map[string]string{"manifestYaml": manifest}, file, "", 201)
	}
	for _, name := range []string{"order-copy", "order-read", "caller"} {
		publish(name, false)
	}
	get := func() workflowResourceResponse {
		return apiDecode[workflowResourceResponse](t, h.request(t, "GET", "/v1/workflows/bounded-call/versions/1", nil, "", "", 200))
	}
	before := get()
	if before.TokenBudget == nil || before.TokenBudget.MaxTotalTokens != 0 || before.Stages["r1_check"].ActionGate == nil {
		t.Fatal("missing public budget or choices")
	}
	draft, _ := h.datasetWithSource(t, "workflow", artifacts.Payload{MediaType: "application/json", Data: []byte(`{"action":"first","kind":"go"}`)})
	for i := range draft.Variants {
		draft.Variants[i].Selector = "bounded-call@1"
	}
	id := apiDecode[struct {
		ID string `json:"experimentId"`
	}](t, h.request(t, "POST", "/v1/projects/evaluation/eval-experiments", evaldomain.CreateExperiment{Name: "Exact calls", ControlMode: "server", Draft: &draft}, "create", "", 201)).ID
	h.command(t, id, "prepare")
	h.tick(t)
	ready := h.get(t, id)
	if ready.State != "ready" || ready.PlanSHA256 == nil {
		t.Fatalf("prepare %s: %s", ready.State, ready.Diagnostics)
	}
	publish("order-read", true)
	h.command(t, id, "start")
	h.tick(t)
	h.tick(t)
	var count int
	if err := h.pool.QueryRow(t.Context(), "SELECT count(*) FROM workflow_runs").Scan(&count); err != nil || count != 1 {
		t.Fatalf("runs=%d: %v", count, err)
	}
	var raw []byte
	var limit int64
	if err := h.pool.QueryRow(t.Context(), "SELECT workflow_snapshot,(token_budget->>'limit')::bigint FROM workflow_runs").Scan(&raw, &limit); err != nil {
		t.Fatal(err)
	}
	pinned, err := resolved.DecodeResolvedWorkflowSnapshot(raw)
	if err != nil {
		t.Fatal(err)
	}
	if limit != 0 || pinned.TokenBudget == nil || len(pinned.Stages) != 15 {
		t.Fatal("lost budget or expanded graph")
	}
	after := get()
	for _, name := range []string{"r1_check", "r2_check"} {
		gate := pinned.Stages[name].ActionGate
		if gate == nil || len(gate.Choices) != 2 {
			t.Fatal("missing aliases")
		}
		for alias, target := range gate.Choices {
			if !reflect.DeepEqual(target, before.Stages[name].ActionGate.Choices[alias]) || !reflect.DeepEqual(target, after.Stages[name].ActionGate.Choices[alias]) || !strings.HasSuffix(target.Workflow, "@1") {
				t.Fatalf("changed pin %q", alias)
			}
		}
	}
}
