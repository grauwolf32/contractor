package transform

import (
	"context"
	"encoding/json"
	"fmt"
	"testing"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts"
	artifactpostgres "github.com/grauwolf32/contractor/internal/artifacts/postgres"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
	"github.com/grauwolf32/contractor/internal/operations"
	postgres "github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
)

func seedInputs(t *testing.T) map[string]artifacts.Payload {
	in := nextInputs(t)
	var doc struct{ Table json.RawMessage }
	if err := json.Unmarshal(in["state"].Data, &doc); err != nil {
		t.Fatal(err)
	}
	in["tree"] = payload("application/json", string(doc.Table))
	in["selection"] = payload("application/json", fmt.Sprintf(`{"schema":"contractor.research.selection.v1","treeDigest":%q,"facts":[]}`, contentdigest.Bytes(doc.Table)))
	return in
}

func startSeedStage(t *testing.T, registry *operations.Registry, store *runstore.PostgresStore, pool *pgxpool.Pool, storage *artifactpostgres.Storage, w resolved.ResolvedWorkflow, c operations.Call) operations.Call {
	t.Helper()
	ctx := t.Context()
	all := c.Inputs
	c.Inputs = map[string]contracts.ArtifactRef{"tree": all["tree"], "selection": all["selection"]}
	result, err := registry.Run(ctx, contracts.ComparePredictions, c)
	if err != nil {
		t.Fatal(err)
	}
	if err = store.EnterFinalizing(ctx, runstore.EnterFinalizingParams{StageExecutionID: c.StageExecutionID, ResultSchemaVersion: contracts.APIVersion, Candidate: result, FinalizationID: "complete", Deadline: time.Now().Add(time.Minute), Reason: runstore.Reason{Code: "accepted"}}); err != nil {
		t.Fatal(err)
	}
	if err = store.CompleteStageResult(ctx, c.StageExecutionID, contracts.APIVersion, result); err != nil {
		t.Fatal(err)
	}
	name, id := "seed", "seed-stage"
	all["comparison"] = result.Artifacts["comparison"]
	spec := w.Stages[name]
	raw, _ := json.Marshal(spec)
	pins := map[string]runstore.PinnedContextArtifact{}
	for k, r := range all {
		pins[k] = runstore.PinnedContextArtifact{Required: true, Artifact: &r}
	}
	stage, err := store.CreateStageExecution(ctx, runstore.CreateStageExecutionParams{PinOperationBalance: true, StageExecutionID: id, RunID: c.RunID, StageName: name, Attempt: 1, LaneClass: resolved.LaneClassTool, StageSpecSchemaVersion: contracts.APIVersion, StageSpecSnapshot: raw, StageContextSchemaVersion: contracts.APIVersion, StageContext: runstore.StageContextSnapshot{Parameters: map[string]string{}, Artifacts: pins}})
	if err != nil {
		t.Fatal(err)
	}
	if _, err = store.RecordStageTransitionDecision(ctx, runstore.RecordStageTransitionDecisionParams{RunID: c.RunID, SourceExecutionID: c.StageExecutionID, Action: runstore.StageTransitionNext, TargetStageName: &name, TargetExecutionID: &id}); err != nil {
		t.Fatal(err)
	}
	err = postgres.InTx(ctx, pool, pgx.TxOptions{}, func(tx pgx.Tx) error {
		s := runstore.NewPostgresTxStore(tx, storage)
		if _, e := s.LockRunState(ctx, c.RunID, runstore.RunRunning); e != nil {
			return e
		}
		if _, e := s.LockStageState(ctx, c.RunID, id, runstore.StagePreparing); e != nil {
			return e
		}
		if _, e := s.MarkStageAdmitted(ctx, id); e != nil {
			return e
		}
		_, e := s.StartStageOperation(ctx, c.RunID, id, c.ClaimID)
		return e
	})
	if err != nil {
		t.Fatal(err)
	}
	c.StageExecutionID = id
	c.Inputs = all
	c.TokenBudget = stage.StageContext.TokenBudget
	c.Outputs = map[string]contracts.ArtifactRef{"state": {Namespace: "seeded", Name: "state"}}
	return c
}

func TestSharedPostgresResearchUpdate(t *testing.T) {
	var docs map[string]string
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "server-operation-transforms.json"), &docs); err != nil {
		t.Fatal(err)
	}
	ctx := t.Context()
	const ref = contracts.ApplyActionResult
	t.Run("publication conflict", func(t *testing.T) {
		registry, call, _, store := owned(t, ref, docs[ref], seedInputs(t), true)
		head, err := store.Write(ctx, call.Outputs["state"], payload("application/json", "{}"), nil)
		if err != nil {
			t.Fatal(err)
		}
		if _, err = registry.Run(ctx, ref, call); err == nil {
			t.Fatal("overwrote unrelated output")
		}
		current, err := store.Metadata(ctx, call.Outputs["state"])
		if err != nil || !current.Ref.SameExact(head.Ref) {
			t.Fatal("changed existing revision", err)
		}
	})
	registry, call, runs, store := owned(t, ref, docs[ref], seedInputs(t), true)
	bad := call
	bad.TokenBudget = nil
	if _, err := registry.Run(ctx, ref, bad); err == nil {
		t.Fatal("missing accounting")
	}
	bad = call
	bad.ClaimID = "stale"
	if _, err := registry.Run(ctx, ref, bad); err == nil {
		t.Fatal("lost claim")
	}
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := registry.Run(cancelled, ref, call); err == nil {
		t.Fatal("cancelled")
	}
	if _, err := store.Metadata(ctx, call.Outputs["state"]); err == nil {
		t.Fatal("unexpected write")
	}
	first, err := registry.Run(ctx, ref, call)
	if err != nil {
		t.Fatal(err)
	}
	again, err := registry.Run(ctx, ref, call)
	if err != nil || !first.Artifacts["state"].SameExact(again.Artifacts["state"]) {
		t.Fatal("unstable receipt", err)
	}
	raw, err := store.Read(ctx, first.Artifacts["state"])
	var s struct {
		Turn int
		Seed map[string]contracts.ExactArtifact
	}
	if err != nil || json.Unmarshal(raw.Payload.Data, &s) != nil || s.Turn != 0 || len(s.Seed) != 3 {
		t.Fatal("lost retained selection", err)
	}
	for k, a := range s.Seed {
		if !a.Ref.SameExact(call.Inputs[k]) {
			t.Fatal("unbound selection")
		}
	}
	if err = runs.ReleaseRunClaim(ctx, call.RunID, call.ClaimID); err != nil {
		t.Fatal(err)
	}
	if _, err = registry.Run(ctx, ref, call); err == nil {
		t.Fatal("publication after claim loss")
	}
}
