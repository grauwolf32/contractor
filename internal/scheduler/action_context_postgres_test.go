package scheduler

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/postgres/artifactpgtest"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/configload"
	"github.com/grauwolf32/contractor/internal/configtest"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/runcost"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/grauwolf32/contractor/internal/stageresult"
)

func TestPostgresActionRecovery(t *testing.T) {
	for _, mode := range []string{"before", "after"} {
		t.Run(mode, func(t *testing.T) {
			ctx := t.Context()
			pool := isolatedSchedulerPool(t, ctx)
			root := configtest.CopyWithPolicies(t, "../config/testdata/valid")
			if err := os.CopyFS(root, os.DirFS("../config/testdata/workflow-actions")); err != nil {
				t.Fatal(err)
			}
			catalog, _, err := configload.LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed"))
			if err != nil {
				t.Fatal(err)
			}
			w, err := catalog.Workflow("action_caller@1")
			if err != nil {
				t.Fatal(err)
			}
			storage := artifactpgtest.NewStorage()
			h := &operationHarness{pool: pool, store: runstore.NewPostgresStore(pool, storage), artifacts: artifacts.NewService(storage.Repository(pool))}
			h.transactions, err = NewPostgresPersistence(pool, storage, runcost.ProjectParents)
			if err != nil {
				t.Fatal(err)
			}
			scope := createSchedulerRunWithParameters(t, ctx, h.store, h.artifacts, w, nil, map[string]string{"locale": "private-locale", "goal": "route"})
			ctx = fixtureClaim(t, ctx, pool, "run-1")
			run, err := h.store.GetRun(ctx, "run-1")
			if err != nil {
				t.Fatal(err)
			}
			workflow, err := decodeExecutableWorkflow(run)
			if err != nil {
				t.Fatal(err)
			}
			fault := &repeatProgressionFault{PostgresPersistence: h.transactions, mode: mode}
			first := h.scheduler(t, fault, nil)
			stage, err := first.createStageExecution(ctx, run, workflow)
			if err != nil {
				t.Fatal(err)
			}
			if len(stage.StageContext.Parameters) != 1 || stage.StageContext.Parameters["goal"] != "route" || len(stage.StageContext.Artifacts) != 0 {
				t.Fatal("router received hidden inputs")
			}
			startFixturePlanner(t, ctx, h.store, stage.StageExecutionID)
			raw, _ := json.Marshal(map[string]any{"schema": "contractor.call-decision.v1", "producer": stage.StageExecutionID, "kind": "execute", "action": "summarize", "arguments": map[string]string{"task": "first"}})
			binding := contracts.ArtifactRef{Namespace: "routing", Name: "decision"}
			receipt, err := scope.Write(ctx, binding, artifacts.Payload{MediaType: "application/json", Data: raw}, nil)
			if err != nil {
				t.Fatal(err)
			}
			candidate := stageresult.StageContentResult{APIVersion: contracts.APIVersion, Outcome: stageresult.StageSucceeded, Summary: "saved", Artifacts: map[string]contracts.ArtifactRef{"decision": receipt.Ref}}
			if err := first.enterFinalizing(ctx, run, workflow, stage, nil, candidate); !errors.Is(err, errStagePilotLostAcknowledgement) {
				t.Fatalf("expected lost acknowledgement: %v", err)
			}
			if _, err := scope.Write(ctx, binding, artifacts.Payload{MediaType: "application/json", Data: []byte(`{"kind":"stop"}`)}, receipt.Ref.Revision); err != nil {
				t.Fatal(err)
			}
			restarted := h.scheduler(t, h.transactions, nil)
			active, err := h.store.GetActiveStageExecution(ctx, run.RunID)
			if err != nil {
				t.Fatal(err)
			}
			if mode == "before" {
				if err := restarted.resumeFinalizing(ctx, run, workflow, active, nil, resolved.Selection{}); err != nil {
					t.Fatal(err)
				}
				active, err = h.store.GetActiveStageExecution(ctx, run.RunID)
				if err != nil {
					t.Fatal(err)
				}
			}
			if active.StageName != "execute_c2_invoke" || active.StageContext.Parameters["task"] != "first" || len(active.StageContext.Parameters) != 1 || active.Attempt != 1 {
				t.Fatal("lost original choice")
			}
			selected, err := workflow.selectExecution(active)
			if err != nil {
				t.Fatal(err)
			}
			if err := validatePersistedExecution(active, run, selected); err != nil {
				t.Fatal(err)
			}
			if err := restarted.verifyActionSource(ctx, run, selected, active); err != nil {
				t.Fatal(err)
			}
			active.StageContext.Parameters["task"] = "another valid task"
			if err := restarted.verifyActionSource(ctx, run, selected, active); !errors.Is(err, errInvalidRunState) {
				t.Fatalf("substituted task accepted: %v", err)
			}
		})
	}
}
